"""방향 1 딥러닝 모델: 구성종목 호가 입력(QI 등) → (a) h초 뒤 ETF 가격 위치, 연속 해소량 / (b) 부분 해소 분류.

Lee et al.(ICAIF'25)의 시공간 분류망(종목 간 어텐션 → 시간 어텐션)을 단순화했다: Informer 예측 단계, LSTM 은 쓰지 않는다.
입력 x [B,T,N,C] (N = ETF + 구성종목, C = 종목당 채널), 전역 g [B,G] (괴리 상태).
출력: reg [B,R] (a 와 연속 해소량), cls [B,K] (부분 해소 로짓), 종목 어텐션 가중치 [B,N] (해석용).
d_model·헤드·층 수·dropout 등은 논문에 없어 임의 범위에서 탐색한다 (NOTES 참조).
"""
import torch
import torch.nn as nn


class StockTimeBlock(nn.Module):
    """Stock-wise attention(종목 축) → Time-wise attention(시간 축), 각각 residual + LayerNorm + FFN (archive/local_nov20_22/deep_model.py 와 같은 구조)."""

    def __init__(self, d, heads, d_ff, dropout):
        super().__init__()
        self.sa = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ta = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ffn_s = nn.Sequential(nn.Linear(d, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d))
        self.ffn_t = nn.Sequential(nn.Linear(d, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d))
        self.n1, self.n2, self.n3, self.n4 = (nn.LayerNorm(d) for _ in range(4))

    def forward(self, x):                                   # [B,N,T,D]
        b, n, t, d = x.shape
        s = x.permute(0, 2, 1, 3).reshape(b * t, n, d)
        s = self.n1(s + self.sa(s, s, s, need_weights=False)[0])
        s = self.n2(s + self.ffn_s(s))
        x = s.reshape(b, t, n, d).permute(0, 2, 1, 3)
        u = x.reshape(b * n, t, d)
        u = self.n3(u + self.ta(u, u, u, need_weights=False)[0])
        u = self.n4(u + self.ffn_t(u))
        return u.reshape(b, n, t, d)


class CrossAssetNet(nn.Module):
    def __init__(self, n_assets, c_in, g_in, n_reg, n_cls, d_model=32, heads=4, blocks=1, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(c_in, d_model)
        self.asset_emb = nn.Embedding(n_assets, d_model)
        self.blocks = nn.ModuleList(StockTimeBlock(d_model, heads, 2 * d_model, dropout) for _ in range(blocks))
        self.g_mlp = nn.Sequential(nn.Linear(g_in, d_model), nn.GELU())
        self.q = nn.Linear(d_model, 1)                       # 종목 어텐션 풀링: 종목별 점수
        self.trunk = nn.Sequential(nn.Linear(2 * d_model, 2 * d_model), nn.GELU(), nn.Dropout(dropout))
        self.reg, self.cls = nn.Linear(2 * d_model, n_reg), nn.Linear(2 * d_model, n_cls)

    def forward(self, x, g):
        b, t, n, c = x.shape
        h = self.proj(x).permute(0, 2, 1, 3) + self.asset_emb.weight[None, :, None, :]   # [B,N,T,D]
        for blk in self.blocks:
            h = blk(h)
        h = h.mean(2)                                                                   # 시간 평균 [B,N,D]
        w = torch.softmax(self.q(h).squeeze(-1), dim=-1)                                # [B,N]
        pooled = (w.unsqueeze(-1) * h).sum(1)
        z = self.trunk(torch.cat([pooled, self.g_mlp(g)], dim=-1))
        return self.reg(z), self.cls(z), w
