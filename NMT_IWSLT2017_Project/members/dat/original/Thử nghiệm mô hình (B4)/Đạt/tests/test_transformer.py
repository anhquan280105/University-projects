"""
Kiểm tra tính đúng đắn của src/models/transformer.py.

Chạy từ thư mục gốc dự án:
    python tests/test_transformer.py
(hoặc: pytest -q tests/test_transformer.py)

Các kiểm tra dùng mô hình rất nhỏ và dữ liệu ngẫu nhiên nên chạy được
trên CPU trong ~1 phút.
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.transformer import (  # noqa: E402
    BOS_ID, EOS_ID, PAD_ID, MultiHeadAttention, PositionalEncoding,
    TransformerNMT, count_parameters, make_tgt_mask,
)

torch.manual_seed(0)

TINY = dict(
    d_model=32, n_heads=4, num_encoder_layers=2, num_decoder_layers=2,
    d_ff=64, dropout=0.0, attn_dropout=0.0, max_len=64,
)


def _tiny_model(norm_first=True, vocab=50):
    model = TransformerNMT(vocab, vocab, norm_first=norm_first, **TINY)
    return model.eval()


def _random_ids(b, length, vocab=50):
    # ID thật bắt đầu từ 4 (bỏ qua token đặc biệt)
    return torch.randint(4, vocab, (b, length))


# ----------------------------------------------------------------------
def test_positional_encoding():
    pe = PositionalEncoding(d_model=8, max_len=10)
    x = torch.zeros(2, 5, 8)
    out = pe(x)
    assert out.shape == (2, 5, 8)
    # pos = 0: sin(0)=0 ở chỉ số chẵn, cos(0)=1 ở chỉ số lẻ
    assert torch.allclose(out[0, 0, 0::2], torch.zeros(4))
    assert torch.allclose(out[0, 0, 1::2], torch.ones(4))
    try:
        pe(torch.zeros(1, 11, 8))
        raise AssertionError("Phải báo lỗi khi vượt max_len")
    except ValueError:
        pass


def test_mha_matches_pytorch():
    """MHA tự cài phải cho kết quả giống nn.MultiheadAttention."""
    d, h, b, lq, lk = 32, 4, 3, 5, 7
    ours = MultiHeadAttention(d, h).eval()
    ref = nn.MultiheadAttention(d, h, batch_first=True).eval()

    # Chép trọng số sang mô hình tham chiếu
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat(
            [ours.w_q.weight, ours.w_k.weight, ours.w_v.weight]
        ))
        ref.in_proj_bias.copy_(torch.cat(
            [ours.w_q.bias, ours.w_k.bias, ours.w_v.bias]
        ))
        ref.out_proj.weight.copy_(ours.w_o.weight)
        ref.out_proj.bias.copy_(ours.w_o.bias)

    q = torch.randn(b, lq, d)
    kv = torch.randn(b, lk, d)
    keep = torch.ones(b, lk, dtype=torch.bool)
    keep[0, 5:] = False          # câu 0 có 2 vị trí padding
    keep[2, 3:] = False          # câu 2 có 4 vị trí padding

    out_ours, w_ours = ours(
        q, kv, kv, mask=keep[:, None, None, :], return_weights=True
    )
    # PyTorch dùng quy ước ngược: True = PAD -> phải đảo mask
    out_ref, w_ref = ref(
        q, kv, kv, key_padding_mask=~keep, average_attn_weights=False
    )
    assert torch.allclose(out_ours, out_ref, atol=1e-5)
    assert torch.allclose(w_ours, w_ref, atol=1e-5)
    # Trọng số attention tại vị trí padding phải = 0
    assert w_ours[0, :, :, 5:].abs().max() < 1e-6


def test_tgt_mask_shape_and_values():
    tgt = torch.tensor([[BOS_ID, 5, 6, PAD_ID]])
    m = make_tgt_mask(tgt)
    assert m.shape == (1, 1, 4, 4)
    expected = torch.tensor([
        [1, 0, 0, 0],
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [1, 1, 1, 0],            # cột cuối là PAD -> luôn bị chặn
    ], dtype=torch.bool)
    assert torch.equal(m[0, 0], expected)


def test_no_future_leakage():
    """Đổi token tương lai không được làm thay đổi logits ở quá khứ."""
    for norm_first in (True, False):
        model = _tiny_model(norm_first)
        src = _random_ids(2, 6)
        tgt = _random_ids(2, 8)
        tgt[:, 0] = BOS_ID
        logits_a = model(src, tgt)

        tgt_b = tgt.clone()
        tgt_b[:, 5:] = _random_ids(2, 3)          # sửa vị trí 5..7
        logits_b = model(src, tgt_b)

        assert torch.allclose(logits_a[:, :5], logits_b[:, :5], atol=1e-5)
        assert not torch.allclose(logits_a[:, 5:], logits_b[:, 5:])


def test_padding_invariance():
    """Thêm PAD vào nguồn/đích không được làm đổi kết quả token thật."""
    model = _tiny_model()
    src = _random_ids(1, 6)
    tgt = _random_ids(1, 5)
    tgt[:, 0] = BOS_ID
    base = model(src, tgt)

    src_pad = F.pad(src, (0, 4), value=PAD_ID)
    tgt_pad = F.pad(tgt, (0, 3), value=PAD_ID)
    padded = model(src_pad, tgt_pad)

    assert torch.allclose(base, padded[:, :5], atol=1e-5)


def test_shapes_and_weight_tying():
    model = TransformerNMT(60, 70, **TINY)
    src = _random_ids(3, 9, vocab=60)
    tgt = _random_ids(3, 7, vocab=70)
    logits = model(src, tgt)
    assert logits.shape == (3, 7, 70)
    assert model.output_proj.weight is model.tgt_embed.weight

    untied = TransformerNMT(60, 70, tie_output_embedding=False, **TINY)
    assert count_parameters(untied) - count_parameters(model) == 70 * 32


def test_overfit_copy_task():
    """
    Kiểm tra end-to-end: học bài toán đảo ngược chuỗi rồi giải mã greedy.
    Nếu mask, shift hoặc greedy_decode sai thì sẽ không đạt.
    """
    torch.manual_seed(0)
    vocab, b = 20, 64
    model = TransformerNMT(vocab, vocab, **TINY)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    lengths = torch.randint(3, 8, (b,))
    src = torch.full((b, 8), PAD_ID)
    tgt = torch.full((b, 9), PAD_ID)
    for i, n in enumerate(lengths.tolist()):
        seq = torch.randint(4, vocab, (n,))
        src[i, :n] = seq
        src[i, n] = EOS_ID
        tgt[i, 0] = BOS_ID
        tgt[i, 1:n + 1] = seq.flip(0)
        tgt[i, n + 1] = EOS_ID

    tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
    model.train()
    for _ in range(400):
        logits = model(src, tgt_in)
        loss = F.cross_entropy(
            logits.reshape(-1, vocab), tgt_out.reshape(-1),
            ignore_index=PAD_ID,
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    pred = model.greedy_decode(src, max_len_a=1.0, max_len_b=2)
    correct = 0
    for i in range(b):
        p = pred[i].tolist()
        p = p[:p.index(EOS_ID)] if EOS_ID in p else p
        correct += p == tgt_out[i, :lengths[i]].tolist()
    acc = correct / b
    print(f"    loss cuối = {loss.item():.4f}, "
          f"độ chính xác greedy = {acc:.0%}")
    assert loss.item() < 0.1, loss.item()
    assert acc >= 0.9, acc


def test_masked_logits_and_loss():
    """
    Chỉ tính logits tại token thật phải cho đúng logits và loss như khi
    tính trên toàn bộ [B, T, V] rồi bỏ PAD (kể cả label smoothing).
    """
    from src.train_transformer import token_losses

    model = _tiny_model()
    src = _random_ids(3, 6)
    tgt = _random_ids(3, 7)
    tgt[:, 0] = BOS_ID
    tgt[1, 4:] = PAD_ID
    tgt[2, 2:] = PAD_ID
    tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
    mask = tgt_out.ne(PAD_ID)

    full = model(src, tgt_in)                               # [B, T, V]
    part = model(src, tgt_in, target_mask=mask)             # [N, V]
    assert part.shape == (int(mask.sum()), full.size(-1))
    assert torch.allclose(full[mask], part, atol=1e-6)

    for eps in (0.0, 0.1):
        nll_sum, ls_sum, n = token_losses(part, tgt_out[mask], eps)
        ref_ls = F.cross_entropy(
            full.reshape(-1, full.size(-1)), tgt_out.reshape(-1),
            ignore_index=PAD_ID, label_smoothing=eps,
        )
        ref_nll = F.cross_entropy(
            full.reshape(-1, full.size(-1)), tgt_out.reshape(-1),
            ignore_index=PAD_ID,
        )
        assert n == int(mask.sum())
        assert torch.allclose(ls_sum / n, ref_ls, atol=1e-5)
        assert torch.allclose(nll_sum / n, ref_nll, atol=1e-5)


# ----------------------------------------------------------------------
if __name__ == "__main__":
    tests = [
        test_positional_encoding,
        test_mha_matches_pytorch,
        test_tgt_mask_shape_and_values,
        test_no_future_leakage,
        test_padding_invariance,
        test_shapes_and_weight_tying,
        test_overfit_copy_task,
        test_masked_logits_and_loss,
    ]
    for t in tests:
        t()
        print(f"[PASS] {t.__name__}")
    print(f"\nTất cả {len(tests)} kiểm tra đều đạt.")
