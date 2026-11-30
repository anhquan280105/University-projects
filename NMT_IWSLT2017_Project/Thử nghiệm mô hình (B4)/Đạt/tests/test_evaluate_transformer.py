"""
Kiểm tra src/evaluate_transformer.py.

Chạy từ thư mục gốc dự án:
    python tests/test_evaluate_transformer.py
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluate_transformer import (  # noqa: E402
    UNK_TOKEN, corpus_scores, detokenize_all, greedy_decode_batch,
    has_repetition, ids_to_tokens,
)
from src.models.transformer import (  # noqa: E402
    BOS_ID, EOS_ID, PAD_ID, TransformerNMT,
)

TINY = dict(d_model=32, n_heads=4, num_encoder_layers=2,
            num_decoder_layers=2, d_ff=64, dropout=0.0, attn_dropout=0.0,
            max_len=64)


def _reverse_task_model():
    """Mô hình nhỏ đã học bài toán đảo chuỗi (giống test của Bước 4)."""
    torch.manual_seed(0)
    vocab, b = 20, 64
    model = TransformerNMT(vocab, vocab, **TINY)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    lengths = torch.randint(3, 8, (b,))
    src = torch.full((b, 8), PAD_ID)
    tgt = torch.full((b, 9), PAD_ID)
    for i, n in enumerate(lengths.tolist()):
        seq = torch.randint(4, vocab, (n,))
        src[i, :n], src[i, n] = seq, EOS_ID
        tgt[i, 0], tgt[i, 1:n + 1], tgt[i, n + 1] = BOS_ID, seq.flip(0), EOS_ID
    model.train()
    for _ in range(400):
        logits = model(src, tgt[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, vocab),
                               tgt[:, 1:].reshape(-1), ignore_index=PAD_ID)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval(), src, tgt, lengths


def test_matches_model_greedy_decode():
    model, src, _, _ = _reverse_task_model()
    ref = model.greedy_decode(src, max_len_a=1.0, max_len_b=2)
    ours, _ = greedy_decode_batch(model, src, 1.0, 2)
    for i, row in enumerate(ref.tolist()):
        row = row[:row.index(EOS_ID)] if EOS_ID in row else \
            [t for t in row if t != PAD_ID]
        assert row == ours[i], (i, row, ours[i])


def test_batch_invariance_and_accuracy():
    model, src, tgt, lengths = _reverse_task_model()
    batch, _ = greedy_decode_batch(model, src, 1.0, 2)
    for i in range(0, 64, 9):
        alone, _ = greedy_decode_batch(model, src[i:i + 1], 1.0, 2)
        assert alone[0] == batch[i]
    correct = sum(batch[i] == tgt[i, 1:lengths[i] + 1].tolist()
                  for i in range(64))
    assert correct >= 58, correct


def test_length_limit_flag():
    torch.manual_seed(1)
    model = TransformerNMT(30, 30, **TINY).eval()      # chưa huấn luyện
    src = torch.tensor([[5, 6, 7, EOS_ID], [8, 9, EOS_ID, PAD_ID]])
    outs, hit = greedy_decode_batch(model, src, 1.0, 1)
    for o, h, n in zip(outs, hit, [4, 3]):
        assert len(o) <= n + 1
        assert h == (len(o) == n + 1 and EOS_ID not in o)


def test_unk_kept_and_detok():
    id2tok = {0: "<pad>", 1: "<unk>", 2: "<bos>", 3: "<eos>", 4: "Das",
              5: "ist", 6: "&apos;", 7: "."}
    toks = ids_to_tokens([4, 5, 1, 7], id2tok)
    assert toks == ["Das", "ist", UNK_TOKEN, "."]
    text = detokenize_all([toks, []])
    assert text == ["Das ist <unk>.", ""]


def test_bleu_and_repetition():
    s = corpus_scores(["Das ist ein Test ."], ["Das ist ein Test ."])
    assert s["bleu"] == 100.0 and "nrefs:1" in s["sacrebleu_signature"]
    assert has_repetition(["a", "a", "a"])
    assert has_repetition(["x", "y", "z", "q", "x", "y", "z"])
    assert not has_repetition(["Das", "ist", "gut", "."])


if __name__ == "__main__":
    tests = [test_matches_model_greedy_decode,
             test_batch_invariance_and_accuracy, test_length_limit_flag,
             test_unk_kept_and_detok, test_bleu_and_repetition]
    for t in tests:
        t()
        print(f"[PASS] {t.__name__}")
    print(f"\nTất cả {len(tests)} kiểm tra đều đạt.")
