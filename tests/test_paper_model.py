import numpy as np
import torch

from paper_model import Config, FullAttention, PaperModel, ProbAttention, VSN, loss_fn
from run_paper import Windows


def _tiny(**kw):
    return Config(**({"n_assets": 4, "T": 12, "P": 5, "d_model": 16, "n_heads": 2, "vsn_hidden": 8} | kw))


def test_forward_shapes_and_backward():
    torch.manual_seed(0)
    cfg = _tiny()
    model = PaperModel(cfg)
    x, mask = torch.randn(3, cfg.T, cfg.n_assets, 5), torch.ones(3, cfg.T, cfg.n_assets, dtype=torch.bool)
    logits, ofi_pred, v = model(x, mask)
    assert logits.shape == (3, 3) and ofi_pred.shape == (3, cfg.n_assets, cfg.P, 5) and v.shape == (3, cfg.T, 3)
    loss, _, _ = loss_fn(logits, ofi_pred, torch.tensor([0, 1, 2]), torch.randn_like(ofi_pred),
                         mask[:, -1].float(), torch.ones(3), 0.5)
    loss.backward()
    assert torch.isfinite(loss)


def test_probsparse_equals_full_when_all_queries_kept():
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 2, 7, 4) for _ in range(3))
    full = FullAttention(0.0)(q, k, v)
    assert torch.allclose(ProbAttention(factor=100, dropout=0.0)(q, k, v), full, atol=1e-5)
    causal = torch.softmax((q @ k.transpose(-2, -1) / 2).masked_fill(torch.ones(7, 7).triu(1).bool(), -1e9), -1) @ v
    assert torch.allclose(ProbAttention(factor=100, dropout=0.0, causal=True)(q, k, v), causal, atol=1e-5)


def test_vsn_masked_stocks_get_zero_weight():
    vsn = VSN(4, 8, 0.0)
    mask = torch.tensor([[True, False, True, False]])
    w = vsn(torch.randn(1, 4), mask)
    assert torch.all(w[~mask] == 0) and torch.isclose(w.sum(), torch.tensor(1.0))


def test_masked_asset_values_do_not_change_output():
    torch.manual_seed(0)
    cfg = _tiny()
    model = PaperModel(cfg).eval()
    x = torch.randn(2, cfg.T, cfg.n_assets, 5)
    mask = torch.ones(2, cfg.T, cfg.n_assets, dtype=torch.bool)
    mask[:, :, 2] = False
    x[:, :, 2] = 0.0
    x2 = x.clone()
    x2[:, :, 2] = 99.0
    torch.manual_seed(1)
    a = model(x, mask)[0]
    torch.manual_seed(1)                       # ProbSparse 표본 추출을 같게
    b = model(x2, mask)[0]
    assert torch.allclose(a, b, atol=1e-5)


def test_windows_use_only_past_and_true_future():
    S, N, T, P = 20, 3, 4, 2
    ofi = np.arange(S * N * 5, dtype=np.float32).reshape(S, N, 5)
    y = np.zeros(S, np.float32)
    y[-P:] = np.nan
    ds = Windows({"d": (ofi, np.ones((S, N), bool), y)}, ["d"], np.ones((N, 5), np.float32), T, P)
    assert len(ds) == S - P
    x, m, fut, _ = ds[0]                       # t = 0: 앞쪽은 0 으로 채움
    assert torch.all(x[:-1] == 0) and torch.equal(x[-1], torch.from_numpy(ofi[0])) and not m[0].any()
    x, _, fut, _ = ds[10]                      # t = 10
    assert torch.equal(x, torch.from_numpy(ofi[7:11])) and torch.equal(fut, torch.from_numpy(ofi[11:13]))
