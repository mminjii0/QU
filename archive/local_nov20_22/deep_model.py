"""논문(Lee et al., ICAIF'25) 구조 기반 모델: VSN(GRN) → 자산별 Informer-lite(예측) → Stock-Time Attention → LSTM 분류.

논문과 달라지는 점 / 논문 본문에 없어서 우리가 채운 부분 (NOTES '논문 모델 재구현 결정' 참조):
  - Informer 의 ProbSparse attention · 자기 attention 증류는 쓰지 않고 일반 multi-head attention 인코더 + 생성형 디코더
    (시작 토큰 + 0 으로 채운 예측 구간, 마스킹 attention)를 쓴다.
  - 종목 선택(상위 30개)은 쓰지 않는다. 논문은 VSN 가중치로 상위 k 를 고르는 방식이라 가중치에 기울기 경로가 없다
    (VSN 학습 방식이 본문에 없음). 여기서는 선택 대신 VSN 가중치를 자산 입력에 곱하는 soft 가중(TFT 방식)으로 end-to-end 학습한다.
  - 자산별 Informer 는 가중치를 공유하고 자산 임베딩을 더한다 (논문은 "자산별 독립 예측"이라고만 씀).
  - d_model·층 수·헤드 수·dropout·FFN 크기는 논문에 없음 (임의 값, CLI 로 지정).
"""
import math

import torch
import torch.nn as nn


class GRN(nn.Module):
    """Gated Residual Network (Lim et al. TFT): ELU 두 층 + GLU 게이트 + skip + LayerNorm."""

    def __init__(self, d_in, d_hidden, d_out, dropout=0.1):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d_in, d_hidden), nn.Linear(d_hidden, d_out)
        self.gate = nn.Linear(d_out, 2 * d_out)
        self.skip = nn.Identity() if d_in == d_out else nn.Linear(d_in, d_out)
        self.drop, self.norm = nn.Dropout(dropout), nn.LayerNorm(d_out)

    def forward(self, x):
        h = self.drop(self.fc2(torch.nn.functional.elu(self.fc1(x))))
        a, b = self.gate(h).chunk(2, dim=-1)
        return self.norm(self.skip(x) + a * torch.sigmoid(b))


class VSN(nn.Module):
    """자산별 1호가 OFI [B,T,N] → 시점별 자산 중요도 softmax [B,T,N]. 입력에 N 배 곱해 평균 가중이 1 이 되게 한다."""

    def __init__(self, n_assets, d_hidden, dropout):
        super().__init__()
        self.grn = GRN(n_assets, d_hidden, n_assets, dropout)

    def forward(self, level1):
        return torch.softmax(self.grn(level1), dim=-1)


class PosEnc(nn.Module):
    def __init__(self, d_model, max_len=2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div[: d_model // 2])
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.size(1)]


class AssetForecaster(nn.Module):
    """자산별 미래 OFI 시퀀스 예측 (Informer-lite). 입력 [B*N, T, C] → 출력 [B*N, P, C]. 자산 간 가중치 공유."""

    def __init__(self, c_in, n_assets, d_model, heads, e_layers, d_layers, d_ff, dropout):
        super().__init__()
        self.asset_emb = nn.Embedding(n_assets, d_model)
        self.enc_in, self.dec_in = nn.Linear(c_in, d_model), nn.Linear(c_in, d_model)
        self.pos = PosEnc(d_model)
        enc = nn.TransformerEncoderLayer(d_model, heads, d_ff, dropout, batch_first=True)
        dec = nn.TransformerDecoderLayer(d_model, heads, d_ff, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, e_layers)
        self.decoder = nn.TransformerDecoder(dec, d_layers)
        self.out = nn.Linear(d_model, c_in)

    def forward(self, x, asset_ids, horizon, label_len):
        emb = self.asset_emb(asset_ids).unsqueeze(1)
        mem = self.encoder(self.pos(self.enc_in(x) + emb))
        start = x[:, -label_len:, :]                                     # 예측 구간 직전의 알려진 구간 (시작 토큰)
        dec_x = torch.cat([start, torch.zeros_like(x[:, :horizon, :])], dim=1)   # 뒤쪽은 0 자리표시자
        mask = torch.triu(torch.ones(dec_x.size(1), dec_x.size(1), device=x.device, dtype=torch.bool), diagonal=1)
        y = self.decoder(self.pos(self.dec_in(dec_x) + emb), mem, tgt_mask=mask)
        return self.out(y[:, -horizon:, :])


class StockTimeBlock(nn.Module):
    """Stock-wise attention(자산 차원) → Time-wise attention(시간 차원), 각각 residual + LayerNorm + FFN."""

    def __init__(self, d, heads, d_ff, dropout):
        super().__init__()
        self.sa = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ta = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ffn_s = nn.Sequential(nn.Linear(d, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d))
        self.ffn_t = nn.Sequential(nn.Linear(d, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d))
        self.n1, self.n2, self.n3, self.n4 = (nn.LayerNorm(d) for _ in range(4))

    def forward(self, x):                                   # [B,N,P,D]
        b, n, p, d = x.shape
        s = x.permute(0, 2, 1, 3).reshape(b * p, n, d)
        s = self.n1(s + self.sa(s, s, s, need_weights=False)[0])
        s = self.n2(s + self.ffn_s(s))
        x = s.reshape(b, p, n, d).permute(0, 2, 1, 3)
        t = x.reshape(b * n, p, d)
        t = self.n3(t + self.ta(t, t, t, need_weights=False)[0])
        t = self.n4(t + self.ffn_t(t))
        return t.reshape(b, n, p, d)


class CrossAssetOFINet(nn.Module):
    def __init__(self, n_assets, c_in=5, n_classes=3, d_model=32, heads=4, e_layers=1, d_layers=1, blocks=2,
                 d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or 2 * d_model
        self.n_assets, self.c_in = n_assets, c_in
        self.vsn = VSN(n_assets, d_model, dropout)
        self.forecaster = AssetForecaster(c_in, n_assets, d_model, heads, e_layers, d_layers, d_ff, dropout)
        self.proj = nn.Linear(c_in, d_model)
        self.blocks = nn.ModuleList(StockTimeBlock(d_model, heads, d_ff, dropout) for _ in range(blocks))
        self.lstm = nn.LSTM(d_model, d_model, batch_first=True)
        self.drop, self.cls = nn.Dropout(dropout), nn.Linear(d_model, n_classes)

    def forward(self, x, horizon, label_len=None):
        """x [B,T,N,C] (C 의 0번 = 1호가 OFI). 반환: logits [B,n_classes], 예측 OFI [B,N,P,C], VSN 가중치 [B,T,N]."""
        b, t, n, c = x.shape
        w = self.vsn(x[..., 0])
        xw = x * (w.unsqueeze(-1) * n)
        seq = xw.permute(0, 2, 1, 3).reshape(b * n, t, c)
        ids = torch.arange(n, device=x.device).repeat(b)
        pred = self.forecaster(seq, ids, horizon, label_len or max(1, horizon)).reshape(b, n, horizon, c)
        h = self.proj(pred)
        for blk in self.blocks:
            h = blk(h)
        _, (hn, _) = self.lstm(h.reshape(b, n * horizon, -1))
        return self.cls(self.drop(hn[-1])), pred, w
