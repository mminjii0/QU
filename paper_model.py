"""논문 벤치마크 모델 재구현: Lee et al. (ICAIF'25) "From Constituents to Index" 3절.

구조 (논문 Figure 1)
  Stage 0  VSN: 매 시점 구성종목 1호가 OFI 벡터 Ξ_t → GRN → softmax 로 종목 중요도 v_t
  Stage 1  Informer: 종목별 과거 T초 OFI 1~5 → 미래 P초 OFI 1~5 예측 (ProbSparse attention, distilling, generative decoder)
  Stage 2  Stock-Time Attention L 블록 (종목 방향 → 시간 방향, 각 post-LN + FFN) → (종목, 시간) 펼침 → LSTM → dropout → 선형 3분류
  손실     λ·MSE(미래 OFI) + (1−λ)·CE(클래스 가중치, 논문 4.1)

논문과 다르게 하거나 논문에 없어 정한 것 (NOTES '논문 모델 재구현' 절에도 기록)
  - VSN 은 상위 30개 선택 대신 가중치로 쓴다 (2026-10-29 합의). 그날 PDF 밖 종목은 softmax 에서 제외하고,
    입력 OFI 에 v_t·(유효 종목 수) 를 곱한다 (평균 배율 1). ETF 자신(논문의 지수선물)은 VSN 밖에서 항상 배율 1.
    TFT 의 정적 문맥 c_s 는 쓸 정적 변수가 없어 생략.
  - Informer 가중치는 종목끼리 공유 (논문은 종목별 독립 예측이라고만 씀). 시간 임베딩(timestamp)과
    EncoderStack(절반 길이 복제본)은 생략. ProbSparse 의 M 은 Informer 공식 코드와 같은 max − mean 근사이며,
    창이 짧아(T ≤ 120) QKᵀ 를 한 번에 계산한 뒤 표본 열만 뽑는다 (결과는 같고 계산 절약만 없음).
    masked 쿼리의 기본 출력은 V 의 누적 평균 (공식 코드는 누적 합).
  - 크기·학습 설정은 논문에 없어 Informer 공개 코드 기본값을 그대로 쓴다 (Config, run_paper.py 인자 기본값).
    공식 기본값이 없는 λ 는 0.5 (두 손실 같은 비중), T 는 설계 문서대로 {30, 60, 120} 중 선택.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    n_assets: int            # ETF + 구성종목 (+ 선물)
    n_feat: int = 5          # OFI 1~5 호가
    T: int = 60              # 입력 창 (초)
    P: int = 30              # 예측 길이 = 과제 horizon
    d_model: int = 512       # 이하 Informer 공개 코드 기본값 (Zhou et al. 2021): d_model 512, head 8, FFN 4×d = 2048,
    n_heads: int = 8         #   인코더 2·디코더 1층, c = 5, dropout 0.05
    e_layers: int = 2
    d_layers: int = 1
    st_layers: int = 2       # Stock-Time Attention 블록 수 L (논문에 없음, 인코더 층 수와 맞춤)
    factor: int = 5          # ProbSparse 표본 계수 c
    dropout: float = 0.05
    n_classes: int = 3
    vsn_hidden: int = 512    # TFT 는 데이터셋마다 골라 공통 기본값이 없어 d_model 에 맞춤


# ---------------- Stage 0: GRN · VSN ----------------

class GRN(nn.Module):
    """TFT 의 Gated Residual Network: ELU 은닉 → GLU 게이트 → 잔차 + LayerNorm."""

    def __init__(self, d_in, d_hidden, d_out, dropout):
        super().__init__()
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.fc1, self.fc2 = nn.Linear(d_in, d_hidden), nn.Linear(d_hidden, d_hidden)
        self.glu = nn.Linear(d_hidden, 2 * d_out)
        self.drop, self.norm = nn.Dropout(dropout), nn.LayerNorm(d_out)

    def forward(self, x):
        h = self.fc2(F.elu(self.fc1(x)))
        return self.norm(self.skip(x) + F.glu(self.glu(self.drop(h)), dim=-1))


class VSN(nn.Module):
    """Ξ_t (구성종목 1호가 OFI, [.., S]) → 종목 중요도 v_t = softmax(GRN(Ξ_t)), 마스크 밖은 0."""

    def __init__(self, n_stocks, d_hidden, dropout):
        super().__init__()
        self.grn = GRN(n_stocks, d_hidden, n_stocks, dropout)

    def forward(self, xi, mask):
        logits = self.grn(xi).masked_fill(~mask, float("-inf"))
        return torch.softmax(logits, dim=-1).nan_to_num(0.0)


# ---------------- Stage 1: Informer ----------------

class ProbAttention(nn.Module):
    """ProbSparse self-attention (Informer 식 4~5). 상위 u = c·ln L_Q 개 쿼리만 실제 attention."""

    def __init__(self, factor, dropout, causal=False):
        super().__init__()
        self.factor, self.causal, self.drop = factor, causal, nn.Dropout(dropout)

    def forward(self, q, k, v):                      # [B, H, L, E]
        B, H, Lq, E = q.shape
        Lk = k.shape[2]
        scores = q @ k.transpose(-2, -1) / math.sqrt(E)          # [B, H, Lq, Lk]
        u = min(Lq, int(self.factor * math.ceil(math.log(Lq))))
        n_sample = min(Lk, int(self.factor * math.ceil(math.log(Lk))))
        idx = torch.randint(Lk, (Lq, n_sample), device=q.device)
        sampled = scores.gather(-1, idx.expand(B, H, Lq, n_sample))
        if self.causal:                                          # 표본 중 미래 key 는 측정에서 제외
            fut = idx.expand(B, H, Lq, n_sample) > torch.arange(Lq, device=q.device)[:, None]
            m = sampled.masked_fill(fut, float("-inf")).amax(-1) - sampled.masked_fill(fut, 0).sum(-1) / Lk
        else:
            m = sampled.amax(-1) - sampled.sum(-1) / Lk
        top = m.topk(u, dim=-1).indices                          # [B, H, u]

        if self.causal:                                          # 기본 출력: V 누적 평균
            ctx = v.cumsum(-2) / torch.arange(1, Lk + 1, device=v.device)[:, None]
        else:                                                    # 기본 출력: V 평균
            ctx = v.mean(-2, keepdim=True).expand(B, H, Lq, E).clone()
        sel = scores.gather(-2, top[..., None].expand(B, H, u, Lk))
        if self.causal:
            sel = sel.masked_fill(torch.arange(Lk, device=q.device) > top[..., None], float("-inf"))
        attn = self.drop(torch.softmax(sel, dim=-1))
        ctx.scatter_(-2, top[..., None].expand(B, H, u, E), attn @ v)
        return ctx


class FullAttention(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.drop = nn.Dropout(dropout)

    def forward(self, q, k, v):
        attn = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1]), dim=-1)
        return self.drop(attn) @ v


class AttentionLayer(nn.Module):
    def __init__(self, inner, d_model, n_heads):
        super().__init__()
        self.inner, self.h = inner, n_heads
        self.q, self.k, self.v, self.o = (nn.Linear(d_model, d_model) for _ in range(4))

    def forward(self, x_q, x_kv):
        B, Lq, D = x_q.shape
        split = lambda t: t.view(B, -1, self.h, D // self.h).transpose(1, 2)
        out = self.inner(split(self.q(x_q)), split(self.k(x_kv)), split(self.v(x_kv)))
        return self.o(out.transpose(1, 2).reshape(B, Lq, D))


class DataEmbedding(nn.Module):
    """값 임베딩 (Conv1d, k=3) + 사인 위치 임베딩."""

    def __init__(self, c_in, d_model, dropout, max_len=1024):
        super().__init__()
        self.conv = nn.Conv1d(c_in, d_model, 3, padding=1, padding_mode="circular")
        pos = torch.arange(max_len)[:, None]
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                            # [B, L, C]
        return self.drop(self.conv(x.transpose(1, 2)).transpose(1, 2) + self.pe[: x.shape[1]])


class EncoderLayer(nn.Module):
    def __init__(self, attn, d_model, dropout):
        super().__init__()
        self.attn = attn
        self.ff = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(4 * d_model, d_model))
        self.n1, self.n2, self.drop = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.Dropout(dropout)

    def forward(self, x):
        x = self.n1(x + self.drop(self.attn(x, x)))
        return self.n2(x + self.drop(self.ff(x)))


class DistilLayer(nn.Module):
    """식 6: MaxPool(ELU(Conv1d(·))), stride 2 로 길이 절반."""

    def __init__(self, d_model):
        super().__init__()
        self.conv = nn.Conv1d(d_model, d_model, 3, padding=1, padding_mode="circular")
        self.norm = nn.BatchNorm1d(d_model)
        self.pool = nn.MaxPool1d(3, stride=2, padding=1)

    def forward(self, x):
        return self.pool(F.elu(self.norm(self.conv(x.transpose(1, 2))))).transpose(1, 2)


class DecoderLayer(nn.Module):
    def __init__(self, self_attn, cross_attn, d_model, dropout):
        super().__init__()
        self.self_attn, self.cross_attn = self_attn, cross_attn
        self.ff = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(4 * d_model, d_model))
        self.n1, self.n2, self.n3 = (nn.LayerNorm(d_model) for _ in range(3))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mem):
        x = self.n1(x + self.drop(self.self_attn(x, x)))
        x = self.n2(x + self.drop(self.cross_attn(x, mem)))
        return self.n3(x + self.drop(self.ff(x)))


class Informer(nn.Module):
    """[B', T, C] 과거 OFI → [B', P, C] 미래 OFI. 디코더 입력 = 마지막 T/2 초 + P 개 0 (generative decoder)."""

    def __init__(self, cfg: Config):
        super().__init__()
        d, h, c, p = cfg.d_model, cfg.n_heads, cfg.n_feat, cfg.dropout
        self.P, self.label_len = cfg.P, cfg.T // 2
        self.enc_emb, self.dec_emb = DataEmbedding(c, d, p), DataEmbedding(c, d, p)
        self.enc = nn.ModuleList(EncoderLayer(AttentionLayer(ProbAttention(cfg.factor, p), d, h), d, p)
                                 for _ in range(cfg.e_layers))
        self.distil = nn.ModuleList(DistilLayer(d) for _ in range(cfg.e_layers - 1))
        self.enc_norm = nn.LayerNorm(d)
        self.dec = nn.ModuleList(
            DecoderLayer(AttentionLayer(ProbAttention(cfg.factor, p, causal=True), d, h),
                         AttentionLayer(FullAttention(p), d, h), d, p) for _ in range(cfg.d_layers))
        self.dec_norm = nn.LayerNorm(d)
        self.proj = nn.Linear(d, c)

    def forward(self, x):
        e = self.enc_emb(x)
        for i, layer in enumerate(self.enc):
            e = layer(e)
            if i < len(self.distil):
                e = self.distil[i](e)
        e = self.enc_norm(e)
        dec_in = torch.cat([x[:, -self.label_len:], x.new_zeros(x.shape[0], self.P, x.shape[2])], dim=1)
        y = self.dec_emb(dec_in)
        for layer in self.dec:
            y = layer(y, e)
        return self.proj(self.dec_norm(y))[:, -self.P:]


# ---------------- Stage 2: Stock-Time Attention ----------------

class StockTimeBlock(nn.Module):
    """식 7~10: 종목 방향 MHA + FFN, 이어서 시간 방향 MHA + FFN (모두 잔차 + post-LN)."""

    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.stock = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.time = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        ff = lambda: nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Dropout(dropout),
                                   nn.Linear(4 * d_model, d_model))
        self.ff_stock, self.ff_time = ff(), ff()
        self.norms = nn.ModuleList(nn.LayerNorm(d_model) for _ in range(4))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):                      # x [B, N, P, D], mask [B, N]
        B, N, P, D = x.shape
        s = x.transpose(1, 2).reshape(B * P, N, D)
        pad = (~mask)[:, None, :].expand(B, P, N).reshape(B * P, N)
        s = self.norms[0](s + self.drop(self.stock(s, s, s, key_padding_mask=pad, need_weights=False)[0]))
        s = self.norms[1](s + self.drop(self.ff_stock(s)))
        t = s.view(B, P, N, D).transpose(1, 2).reshape(B * N, P, D)
        t = self.norms[2](t + self.drop(self.time(t, t, t, need_weights=False)[0]))
        t = self.norms[3](t + self.drop(self.ff_time(t)))
        return t.view(B, N, P, D)


class PaperModel(nn.Module):
    """입력 x [B, T, N, C] (자산 0 = ETF), mask [B, T, N] (그 시점 PDF 안 종목). 출력 (logits, OFI 예측 [B, N, P, C], v)."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.vsn = VSN(cfg.n_assets - 1, cfg.vsn_hidden, cfg.dropout)
        self.informer = Informer(cfg)
        self.inp = nn.Linear(cfg.n_feat, cfg.d_model)
        self.blocks = nn.ModuleList(StockTimeBlock(cfg.d_model, cfg.n_heads, cfg.dropout)
                                    for _ in range(cfg.st_layers))
        self.lstm = nn.LSTM(cfg.d_model, cfg.d_model, batch_first=True)
        self.drop = nn.Dropout(cfg.dropout)
        self.head = nn.Linear(cfg.d_model, cfg.n_classes)

    def forward(self, x, mask):
        B, T, N, C = x.shape
        x = x * mask[..., None]                                              # PDF 밖 자산 값은 어디에도 쓰지 않음
        smask = mask[..., 1:]
        v = self.vsn(x[..., 1:, 0], smask)                                   # [B, T, N-1]
        scale = v * smask.sum(-1, keepdim=True).clamp(min=1)
        x = x * torch.cat([scale.new_ones(B, T, 1), scale], dim=-1)[..., None]
        ofi_pred = self.informer(x.permute(0, 2, 1, 3).reshape(B * N, T, C)).view(B, N, -1, C)
        now = mask[:, -1]                                                    # 현재 시점 PDF 안 자산
        h = self.inp(ofi_pred) * now[:, :, None, None]
        for blk in self.blocks:
            h = blk(h, now) * now[:, :, None, None]
        _, (h_final, _) = self.lstm(h.reshape(B, -1, self.cfg.d_model))
        return self.head(self.drop(h_final[-1])), ofi_pred, v


def loss_fn(logits, ofi_pred, y, ofi_true, mask_now, class_w, lam):
    """식 12: λ·MSE + (1−λ)·CE. MSE 는 현재 시점 PDF 안 자산만."""
    ce = F.cross_entropy(logits, y, weight=class_w)
    se = ((ofi_pred - ofi_true) ** 2).mean(dim=(2, 3))                       # [B, N]
    mse = (se * mask_now).sum() / mask_now.sum().clamp(min=1)
    return lam * mse + (1 - lam) * ce, mse.detach(), ce.detach()
