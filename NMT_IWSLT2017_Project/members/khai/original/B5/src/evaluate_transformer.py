"""
Bước 6 — Đánh giá độc lập Transformer Main trên tập Test IWSLT 2017 (EN -> DE).

Nguyên tắc:
  - chỉ ĐỌC best.pt, config, vocab, dữ liệu (không ghi đè, không fine-tune);
  - đầu vào = data/features/test_encoded.jsonl (đã qua đúng tiền xử lý Bước 2-3);
  - tham chiếu = data/processed/test.jsonl (văn bản gốc sau làm sạch, chưa
    tokenize) -> đúng chuẩn của SacreBLEU;
  - giữ nguyên token <unk> trong bản dịch khi lưu và khi tính BLEU;
  - BLEU ở mức corpus (không lấy trung bình BLEU từng câu).
"""

import hashlib
import html
import json
import math
import platform
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch
import yaml

from src.data_loader import (
    BOS_ID, EOS_ID, PAD_ID, UNK_ID, load_encoded, load_vocab,
)
from src.models.transformer import build_transformer, count_parameters

UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = {"<pad>", "<unk>", "<bos>", "<eos>"}
LENGTH_BINS = [(1, 10), (11, 20), (21, 30), (31, None)]
RARE_MAX_FREQ = 10           # "từ hiếm": có trong vocab, xuất hiện <= 10 lần ở train
PUNCT_RE = re.compile(r"^[\W_]+$", re.UNICODE)


# ----------------------------------------------------------------------
# 1. Nạp dữ liệu và mô hình (chỉ đọc)
# ----------------------------------------------------------------------
def md5_file(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_test_set(project_dir):
    """
    Trả về list dict: id, en_ids, de_ids, source_en, reference_de, en_tokens,
    de_tokens. Kiểm tra căn hàng processed <-> tokenized <-> encoded.
    """
    project_dir = Path(project_dir)
    feat = project_dir / "data" / "features"
    encoded = load_encoded(feat / "test_encoded.jsonl")
    with open(feat / "test_tokenized.jsonl", encoding="utf-8") as f:
        tokenized = [json.loads(line) for line in f]
    with open(project_dir / "data" / "processed" / "test.jsonl",
              encoding="utf-8") as f:
        processed = [json.loads(line)["translation"] for line in f]

    n = len(encoded)
    if not (n == len(tokenized) == len(processed)):
        raise ValueError(f"Số dòng lệch: encoded={n}, "
                         f"tokenized={len(tokenized)}, processed={len(processed)}")

    def squash_tokens(tokens):        # bỏ khoảng trắng + bỏ escape của Moses
        return html.unescape("".join(tokens).replace("@-@", "-"))

    def squash_text(text):
        return re.sub(r"\s+", "", text)

    misaligned = [
        i for i in range(n)
        if squash_tokens(tokenized[i]["en_tokens"]) != squash_text(processed[i]["en"])
        or squash_tokens(tokenized[i]["de_tokens"]) != squash_text(processed[i]["de"])
        or len(encoded[i]["en_ids"]) != len(tokenized[i]["en_tokens"]) + 1
        or len(encoded[i]["de_ids"]) != len(tokenized[i]["de_tokens"]) + 2
    ]
    if misaligned:
        raise ValueError(f"{len(misaligned)} câu lệch căn hàng, vd. {misaligned[:5]}")

    return [{
        "id": i,
        "en_ids": encoded[i]["en_ids"],
        "de_ids": encoded[i]["de_ids"],
        "source_en": processed[i]["en"],
        "reference_de": processed[i]["de"],
        "en_tokens": tokenized[i]["en_tokens"],
        "de_tokens": tokenized[i]["de_tokens"],
    } for i in range(n)]


def load_model(project_dir, config_path, checkpoint_path, device):
    """Khởi tạo kiến trúc từ config, nạp best.pt với strict=True, chế độ eval."""
    project_dir = Path(project_dir)
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    vocab_en, id2tok_en = load_vocab(project_dir / cfg["data"]["vocab_en"])
    vocab_de, id2tok_de = load_vocab(project_dir / cfg["data"]["vocab_de"])

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if ckpt.get("config", {}).get("model") != cfg["model"]:
        raise ValueError("Cấu hình mô hình trong best.pt khác configs/transformer.yaml")

    model = build_transformer(cfg["model"], len(vocab_en), len(vocab_de))
    result = model.load_state_dict(ckpt["model_state"], strict=True)
    num_params = count_parameters(model)      # đếm TRƯỚC khi khóa gradient
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    info = {
        "checkpoint_epoch": ckpt.get("epoch"),
        "checkpoint_val_loss": ckpt.get("metrics", {}).get("val_loss"),
        "state_keys": len(ckpt["model_state"]),
        "missing_keys": list(result.missing_keys),
        "unexpected_keys": list(result.unexpected_keys),
        "num_params": num_params,
    }
    return model, cfg, (vocab_en, id2tok_en), (vocab_de, id2tok_de), info


# ----------------------------------------------------------------------
# 2. Greedy decoding theo batch
# ----------------------------------------------------------------------
@torch.no_grad()
def greedy_decode_batch(model, src_ids, max_len_a, max_len_b, use_amp=False):
    """
    Cùng thuật toán với TransformerNMT.greedy_decode, khác ở hai điểm:
      - chỉ chiếu vector ẩn của VỊ TRÍ CUỐI ra vocab ở mỗi bước (nhanh hơn);
      - giới hạn độ dài RIÊNG từng câu: a * len(src_i) + b (len tính cả EOS),
        nên kết quả của một câu không phụ thuộc câu nào nằm chung batch.
    Trả về (list token id đã cắt tại EOS, list bool "đạt giới hạn mà chưa EOS").
    """
    device = src_ids.device
    with torch.autocast(device_type=device.type, dtype=torch.float16,
                        enabled=use_amp):
        memory, src_mask = model.encode(src_ids)
    b = src_ids.size(0)
    src_len = src_ids.ne(PAD_ID).sum(dim=1)
    limits = (max_len_a * src_len.float() + max_len_b).long()
    limits = limits.clamp(max=model.max_len - 1)

    ys = torch.full((b, 1), BOS_ID, dtype=torch.long, device=device)
    finished = torch.zeros(b, dtype=torch.bool, device=device)
    for step in range(int(limits.max())):
        last = torch.zeros_like(ys, dtype=torch.bool)
        last[:, -1] = True
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=use_amp):
            logits = model.decode(ys, memory, src_mask, target_mask=last)
        next_token = logits.argmax(dim=-1).masked_fill(finished, PAD_ID)
        ys = torch.cat([ys, next_token[:, None]], dim=1)
        finished |= next_token.eq(EOS_ID) | (step + 1 >= limits)
        if finished.all():
            break

    outputs, hit_limit = [], []
    for row in ys[:, 1:].tolist():
        if EOS_ID in row:
            outputs.append(row[:row.index(EOS_ID)])
            hit_limit.append(False)
        else:
            outputs.append([t for t in row if t != PAD_ID])
            hit_limit.append(True)
    return outputs, hit_limit


def translate_all(model, test_set, device, max_len_a, max_len_b,
                  batch_size=128, use_amp=False):
    """
    Dịch toàn bộ tập test. Sắp theo độ dài nguồn để batch gọn, sau đó trả về
    đúng thứ tự ban đầu. Đo thời gian giải mã (đồng bộ CUDA).
    """
    order = sorted(range(len(test_set)),
                   key=lambda i: len(test_set[i]["en_ids"]), reverse=True)
    pred_ids = [None] * len(test_set)
    hit = [None] * len(test_set)

    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for k in range(0, len(order), batch_size):
        idx = order[k:k + batch_size]
        src = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(test_set[i]["en_ids"]) for i in idx],
            batch_first=True, padding_value=PAD_ID).to(device)
        outs, hits = greedy_decode_batch(model, src, max_len_a, max_len_b,
                                         use_amp)
        for i, o, h in zip(idx, outs, hits):
            pred_ids[i], hit[i] = o, h
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return pred_ids, hit, elapsed


# ----------------------------------------------------------------------
# 3. Hậu xử lý
# ----------------------------------------------------------------------
def ids_to_tokens(ids, id2tok):
    """ID -> token; UNK giữ nguyên chuỗi '<unk>'."""
    return [id2tok.get(int(i), UNK_TOKEN) for i in ids]


def detokenize_all(token_lists, lang="de"):
    """MosesDetokenizer: ghép token và bỏ escape (&apos; -> ' ...)."""
    from sacremoses import MosesDetokenizer
    md = MosesDetokenizer(lang=lang)
    return [md.detokenize(toks) if toks else "" for toks in token_lists]


def has_repetition(tokens):
    """Lặp bất thường: 1 token lặp >= 3 lần liền, hoặc 1 trigram xuất hiện >= 2 lần."""
    for i in range(len(tokens) - 2):
        if tokens[i] == tokens[i + 1] == tokens[i + 2]:
            return True
    trigrams = Counter(tuple(tokens[i:i + 3]) for i in range(len(tokens) - 2))
    return any(c >= 2 for c in trigrams.values())


# ----------------------------------------------------------------------
# 4. Chỉ số
# ----------------------------------------------------------------------
def corpus_scores(hyps, refs):
    """Corpus BLEU (SacreBLEU, cấu hình mặc định) + chrF bổ sung."""
    from sacrebleu.metrics import BLEU, CHRF
    bleu, chrf = BLEU(), CHRF()
    b = bleu.corpus_score(hyps, [refs])
    c = chrf.corpus_score(hyps, [refs])
    return {
        "bleu": round(b.score, 2),
        "bleu_precisions": [round(p, 2) for p in b.precisions],
        "bleu_brevity_penalty": round(b.bp, 4),
        "bleu_length_ratio": round(b.ratio, 4),
        "bleu_sys_len": b.sys_len,
        "bleu_ref_len": b.ref_len,
        "sacrebleu_signature": str(bleu.get_signature()),
        "chrf": round(c.score, 2),
        "chrf_signature": str(chrf.get_signature()),
    }


def bleu_by_length(rows):
    """BLEU corpus theo nhóm độ dài câu nguồn (số token Moses, không tính EOS)."""
    from sacrebleu.metrics import BLEU
    result = []
    for lo, hi in LENGTH_BINS:
        sel = [r for r in rows
               if r["src_len"] >= lo and (hi is None or r["src_len"] <= hi)]
        name = f"{lo}-{hi}" if hi else f">{lo - 1}"
        if not sel:
            result.append({"group": name, "sentences": 0, "bleu": None})
            continue
        score = BLEU().corpus_score([r["prediction_de"] for r in sel],
                                    [[r["reference_de"] for r in sel]])
        result.append({"group": name, "sentences": len(sel),
                       "bleu": round(score.score, 2),
                       "unk_sentence_rate": round(
                           sum(r["n_unk"] > 0 for r in sel) / len(sel), 4)})
    return result


# ----------------------------------------------------------------------
# 5. Thống kê UNK, phân biệt OOV và từ hiếm
# ----------------------------------------------------------------------
def train_frequencies(project_dir, lang="de"):
    counter = Counter()
    path = Path(project_dir) / "data" / "features" / "train_tokenized.jsonl"
    with open(path, encoding="utf-8") as f:
        for line in f:
            counter.update(json.loads(line)[f"{lang}_tokens"])
    return counter


def word_status(word, vocab, train_freq):
    """OOV (không có trong vocab) / rare (có, <= RARE_MAX_FREQ lần) / frequent."""
    if word not in vocab:
        return "OOV"
    return "rare" if train_freq[word] <= RARE_MAX_FREQ else "frequent"


def unk_analysis(rows, test_set, vocab_de, train_freq, n_examples=8, seed=42):
    """
    - Thống kê <unk> trong bản dịch.
    - Phía tham chiếu: tỷ lệ token OOV thật (không có trong vocab).
    - Với câu dịch có <unk>: các từ tham chiếu KHÔNG xuất hiện trong bản dịch
      là "ứng viên" cho vị trí <unk>; phân loại OOV / từ hiếm / từ thường.
      (Không khẳng định chắc chắn <unk> thay cho từ nào.)
    """
    generated = sum(r["pred_len"] for r in rows)
    unk_total = sum(r["n_unk"] for r in rows)
    with_unk = [r for r in rows if r["n_unk"] > 0]

    ref_tokens = sum(len(t["de_tokens"]) for t in test_set)
    ref_oov = sum(w not in vocab_de for t in test_set for w in t["de_tokens"])
    ref_oov_sent = sum(any(w not in vocab_de for w in t["de_tokens"])
                       for t in test_set)

    category = Counter()
    candidate_counter = Counter()
    per_row = {}
    for r in with_unk:
        pred = Counter(r["pred_tokens"])
        cands = []
        for w in test_set[r["id"]]["de_tokens"]:
            if PUNCT_RE.match(w):
                continue
            if pred[w] > 0:
                pred[w] -= 1
                continue
            cands.append(w)
        statuses = [word_status(w, vocab_de, train_freq) for w in cands]
        if "OOV" in statuses:
            category["co_tu_OOV"] += 1
        elif "rare" in statuses:
            category["chi_co_tu_hiem_trong_vocab"] += 1
        else:
            category["khong_co_OOV_hay_tu_hiem"] += 1
        for w, s in zip(cands, statuses):
            if s != "frequent":
                candidate_counter[(w, s)] += 1
        per_row[r["id"]] = [
            {"word": w, "status": s, "vocab_id": vocab_de.get(w),
             "train_freq": train_freq[w]}
            for w, s in zip(cands, statuses) if s != "frequent"
        ]

    rng = random.Random(seed)
    pool = [r for r in with_unk if 8 <= r["src_len"] <= 30]
    examples = rng.sample(pool, min(n_examples, len(pool)))
    examples = sorted(examples, key=lambda r: r["id"])

    top_candidates = [
        {"word": w, "status": s, "vocab_id": vocab_de.get(w),
         "train_freq": train_freq[w], "count_in_unk_sentences": c}
        for (w, s), c in candidate_counter.most_common(15)
    ]
    return {
        "unk_token_count": unk_total,
        "sentences_with_unk": len(with_unk),
        "sentence_unk_rate": round(len(with_unk) / len(rows), 4),
        "generated_token_count": generated,
        "unk_token_rate": round(unk_total / generated, 4) if generated else None,
        "reference_token_count": ref_tokens,
        "reference_oov_token_count": ref_oov,
        "reference_oov_token_rate": round(ref_oov / ref_tokens, 4),
        "reference_sentences_with_oov": ref_oov_sent,
        "rare_word_definition": f"có trong vocab_de và xuất hiện ≤ {RARE_MAX_FREQ} lần trong tập Train",
        "unk_sentence_categories": dict(category),
        "top_candidate_words": top_candidates,
    }, examples, per_row


def pick_examples(rows, n=5, seed=42):
    """Chọn ví dụ tốt / chưa tốt theo sentence-BLEU (chỉ để minh họa)."""
    from sacrebleu.metrics import BLEU
    sbleu = BLEU(effective_order=True)
    pool = [r for r in rows if 8 <= r["src_len"] <= 25]
    rng = random.Random(seed)
    rng.shuffle(pool)
    for r in pool:
        r["_sbleu"] = sbleu.sentence_score(r["prediction_de"],
                                           [r["reference_de"]]).score
    pool.sort(key=lambda r: r["_sbleu"])
    worst = pool[:n]
    best = pool[::-1][:n]
    return best, worst


# ----------------------------------------------------------------------
# 6. Bảng kết quả từng câu
# ----------------------------------------------------------------------
def build_rows(test_set, pred_ids, hit_limit, id2tok_de):
    """Một dòng / câu test, giữ đúng thứ tự gốc; <unk> giữ nguyên."""
    tokens = [ids_to_tokens(ids, id2tok_de) for ids in pred_ids]
    texts = detokenize_all(tokens, lang="de")
    rows = []
    for t, ids, toks, text, hit in zip(test_set, pred_ids, tokens, texts,
                                       hit_limit):
        rows.append({
            "id": t["id"],
            "source_en": t["source_en"],
            "reference_de": t["reference_de"],
            "prediction_de": text,
            "src_len": len(t["en_ids"]) - 1,          # không tính EOS
            "pred_len": len(ids),                     # không tính BOS/EOS
            "n_unk": sum(i == UNK_ID for i in ids),
            "reached_max_len": hit,
            "repetition": has_repetition(toks),
            "pred_tokens": toks,
        })
    return rows


CSV_COLUMNS = ["id", "source_en", "reference_de", "prediction_de", "src_len",
               "pred_len", "n_unk", "reached_max_len"]


def save_predictions_csv(rows, path):
    import csv
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ----------------------------------------------------------------------
# 7. Báo cáo Markdown (định dạng số kiểu Việt Nam: 8.079 ; 25,31)
# ----------------------------------------------------------------------
def vn_int(n):
    return f"{int(n):,}".replace(",", ".")


def vn_num(x, d=2):
    return f"{x:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def vn_pct(x, d=2):
    return vn_num(100 * x, d) + "%"


def _md(text):
    return text.replace("|", "\\|").replace("<unk>", "`<unk>`")


def write_report(path, m, unk_examples, unk_candidates, good, bad):
    u = m["unk_analysis"]
    n = m["test_size"]
    groups = [g for g in m["bleu_by_source_length"] if g["sentences"]]
    L = []
    add = L.append

    add("# Báo cáo đánh giá — Transformer Main (Đạt)\n")
    add("> Đánh giá độc lập trên tập Test IWSLT 2017 (Anh → Đức). "
        "Chưa so sánh, xếp hạng hay kết luận giữa ba mô hình.\n")

    add("## 1. Mục tiêu và dữ liệu đánh giá\n")
    add(f"- Mục tiêu: đánh giá checkpoint tốt nhất của Transformer Main trên toàn bộ "
        f"{vn_int(n)} cặp câu Test. Không huấn luyện lại, không thay đổi trọng số, "
        "không dùng Test để chọn checkpoint hay điều chỉnh tham số.")
    add("- Câu nguồn: `data/features/test_encoded.jsonl`, đã qua tiền xử lý Bước 2–3 "
        "(chuẩn hóa NFC và khoảng trắng, Moses tokenizer, vocabulary cấp từ, thêm EOS).")
    add("- Câu tham chiếu: `data/processed/test.jsonl`, văn bản sau làm sạch, chưa tokenize. "
        "Căn hàng processed ↔ tokenized ↔ encoded đã được kiểm tra: khớp "
        f"{vn_int(n)}/{vn_int(n)} câu.\n")

    add("## 2. Checkpoint và cấu hình mô hình\n")
    add(f"- Checkpoint: `{m['checkpoint']}`, epoch {m['best_epoch']}, validation loss "
        f"{vn_num(m['checkpoint_val_loss'], 5)}. Nạp bằng `load_state_dict(strict=True)`: "
        f"{m['state_keys']} state keys, không thiếu, không thừa.")
    add(f"- MD5 của best.pt trước và sau đánh giá: `{m['checkpoint_md5_before']}` và "
        f"`{m['checkpoint_md5_after']}` (giống nhau, checkpoint không bị thay đổi).")
    mc = m["model_config"]
    add(f"- Cấu hình (`configs/transformer.yaml`): d_model {mc['d_model']}, "
        f"{mc['n_heads']} attention heads, {mc['num_encoder_layers']} encoder layers, "
        f"{mc['num_decoder_layers']} decoder layers, feed-forward {mc['d_ff']}, "
        f"dropout {vn_num(mc['dropout'], 1)}, attention dropout {vn_num(mc['attn_dropout'], 1)}, "
        f"{'Pre-LayerNorm' if mc.get('norm_first') else 'Post-LayerNorm'}"
        f"{', tied output embedding' if mc.get('tie_output_embedding') else ''}.")
    add(f"- Transformer Main có {vn_int(m['num_params'])} tham số học được "
        f"(xấp xỉ {vn_num(m['num_params'] / 1e6, 1)}M). Output embedding được chia sẻ "
        "trọng số với embedding tiếng Đức (tied output embedding), vì vậy ma trận trọng số "
        "dùng chung chỉ được tính một lần khi đếm số tham số duy nhất.\n")

    add("## 3. Quy trình dịch và tính BLEU\n")
    add(f"- Giải mã: **greedy decoding**. Độ dài sinh tối đa của mỗi câu là "
        f"{vn_num(m['max_len_a'], 1)} × độ dài câu nguồn (tính cả EOS) + {m['max_len_b']} token; "
        f"dừng khi sinh EOS. Độ chính xác số học khi suy luận: {m['inference_precision']}.")
    add("- Hậu xử lý: bỏ BOS, EOS, PAD; ánh xạ ID sang token; ghép câu bằng "
        "`MosesDetokenizer(lang=\"de\")` (đồng thời bỏ escape `&apos;`, `&quot;`, ...).")
    add(f"- Xử lý `<unk>`: {m['unk_handling_bleu']}")
    add(f"- BLEU: corpus-level bằng SacreBLEU với cấu hình mặc định, không lấy trung bình "
        f"BLEU từng câu. Signature: `{m['sacrebleu_signature']}`.")
    add(f"- Môi trường: {', '.join(f'{k} {v}' for k, v in m['library_versions'].items())}; "
        f"thiết bị {m['device']}.\n")

    add("## 4. Kết quả định lượng\n")
    add("| Chỉ số | Giá trị |\n|---|---|")
    for k, v in [
        ("Số câu Test dịch thành công", f"{vn_int(m['translated_sentences'])} / {vn_int(n)}"),
        ("**BLEU (corpus)**", f"**{vn_num(m['bleu'])}**"),
        ("Precision 1/2/3/4-gram", " / ".join(vn_num(p, 1) for p in m["bleu_precisions"])),
        ("Brevity penalty", vn_num(m["bleu_brevity_penalty"], 3)),
        ("Tỷ lệ độ dài bản dịch / tham chiếu", vn_num(m["bleu_length_ratio"], 3)),
        ("chrF (bổ sung)", vn_num(m["chrf"])),
        ("Bản dịch rỗng", vn_int(m["empty_predictions"])),
        ("Câu chạm giới hạn độ dài mà chưa sinh EOS", vn_int(m["reached_max_length"])),
        ("Câu có dấu hiệu lặp từ/cụm từ", f"{vn_int(m['repetition_sentences'])} ({vn_pct(m['repetition_rate'])})"),
        ("Thời gian dịch toàn bộ Test", f"{vn_num(m['total_inference_time_seconds'], 1)} giây"),
        ("Tốc độ dịch trung bình", f"{vn_num(m['sentences_per_second'], 1)} câu/giây"),
    ]:
        add(f"| {k} | {v} |")
    add("\n**BLEU theo độ dài câu nguồn** (số token Moses, không tính EOS):\n")
    add("| Nhóm độ dài | Số câu | BLEU | Tỷ lệ câu có `<unk>` |\n|---|---|---|---|")
    for g in groups:
        add(f"| {g['group']} | {vn_int(g['sentences'])} | {vn_num(g['bleu'])} | {vn_pct(g['unk_sentence_rate'], 1)} |")
    add("")

    add("## 5. Thống kê `<unk>` và phân tích từ hiếm\n")
    add("| Chỉ số | Giá trị |\n|---|---|")
    add(f"| Tổng token `<unk>` trong bản dịch | {vn_int(u['unk_token_count'])} |")
    add(f"| Tổng token được sinh (không tính BOS/EOS/PAD) | {vn_int(u['generated_token_count'])} |")
    add(f"| Tỷ lệ token `<unk>` | {vn_pct(u['unk_token_rate'])} |")
    add(f"| Số câu có ít nhất một `<unk>` | {vn_int(u['sentences_with_unk'])} / {vn_int(n)} ({vn_pct(u['sentence_unk_rate'])}) |")
    add(f"| Token OOV trong tham chiếu (không có trong vocab_de) | {vn_int(u['reference_oov_token_count'])} / {vn_int(u['reference_token_count'])} ({vn_pct(u['reference_oov_token_rate'])}) |")
    add(f"| Câu tham chiếu có ít nhất một từ OOV | {vn_int(u['reference_sentences_with_oov'])} |\n")
    add(f"**Phân biệt OOV và từ hiếm.** *Từ OOV* là từ không tồn tại trong vocabulary. "
        f"*Từ hiếm* là từ {u['rare_word_definition']}. Bản dịch chứa `<unk>` **không** "
        "chứng minh từ tương ứng là OOV. Ví dụ đã xác minh: *Forschungsprojekt* có trong "
        "vocab_de (ID 20106) nhưng chỉ xuất hiện 7 lần trong tập Train; việc mô hình dự đoán "
        "`<unk>` thay cho từ này là do mô hình chưa học tốt một từ hiếm, không phải do OOV.\n")
    add("Với mỗi câu dịch có `<unk>`, các từ của câu tham chiếu không xuất hiện trong bản dịch "
        "được coi là **ứng viên** cho vị trí `<unk>`. Đây là phép đối chiếu gần đúng, không "
        "khẳng định chắc chắn `<unk>` thay cho từ nào.\n")
    add("| Nhóm câu có `<unk>` (theo ứng viên) | Số câu |\n|---|---|")
    for key, label in [("co_tu_OOV", "Có ít nhất một ứng viên OOV"),
                       ("chi_co_tu_hiem_trong_vocab", "Không có OOV, có ứng viên là từ hiếm trong vocab"),
                       ("khong_co_OOV_hay_tu_hiem", "Không có ứng viên OOV hay từ hiếm")]:
        add(f"| {label} | {vn_int(u['unk_sentence_categories'].get(key, 0))} |")
    add("\nCác ứng viên OOV / từ hiếm gặp nhiều nhất trong các câu có `<unk>`:\n")
    add("| Từ | Loại | ID trong vocab | Tần suất ở Train | Số câu |\n|---|---|---|---|---|")
    for c in u["top_candidate_words"]:
        kind = "OOV" if c["status"] == "OOV" else "từ hiếm"
        vid = c["vocab_id"] if c["vocab_id"] is not None else "—"
        add(f"| {c['word']} | {kind} | {vid} | {vn_int(c['train_freq'])} | {c['count_in_unk_sentences']} |")
    add("\n**Ví dụ câu có `<unk>`:**\n")
    for r in unk_examples:
        cands = unk_candidates.get(r["id"], [])
        cand_txt = "; ".join(
            f"{c['word']} (OOV)" if c["status"] == "OOV"
            else f"{c['word']} (ID {c['vocab_id']}, {c['train_freq']} lần ở Train)"
            for c in cands) or "không có ứng viên OOV hay từ hiếm"
        add(f"- **#{r['id']}**  \n  EN: {_md(r['source_en'])}  \n"
            f"  REF: {_md(r['reference_de'])}  \n  HYP: {_md(r['prediction_de'])}  \n"
            f"  Ứng viên: {cand_txt}")
    add("")

    add("## 6. Ví dụ bản dịch\n")
    add("Ví dụ được chọn theo sentence-BLEU **chỉ để minh họa** (câu nguồn 8–25 token). "
        "Điểm đánh giá chính thức là corpus BLEU ở mục 4.\n")
    for title, items in [("Bản dịch tốt", good), ("Bản dịch chưa tốt", bad)]:
        add(f"**{title}:**\n")
        for r in items:
            add(f"- **#{r['id']}** (sentence-BLEU {vn_num(r['_sbleu'], 1)})  \n"
                f"  EN: {_md(r['source_en'])}  \n  REF: {_md(r['reference_de'])}  \n"
                f"  HYP: {_md(r['prediction_de'])}")
        add("")

    add("## 7. Ưu điểm, hạn chế và hướng cải thiện\n")
    add("*Các nhận định dưới đây được sinh tự động từ số liệu ở mục 4–5. Người thực hiện "
        "đọc lại cùng các ví dụ ở mục 5–6 và bổ sung nhận xét về lỗi dịch quan sát được.*\n")
    add("**Ưu điểm**\n")
    add(f"- Dịch đủ {vn_int(m['translated_sentences'])}/{vn_int(n)} câu, "
        f"{vn_int(m['empty_predictions'])} bản dịch rỗng; "
        f"{vn_pct(1 - m['reached_max_length'] / n, 1)} câu tự kết thúc bằng EOS.")
    if groups:
        top = max(groups, key=lambda g: g["bleu"])
        add(f"- BLEU cao nhất ở nhóm câu nguồn {top['group']} token ({vn_num(top['bleu'])}).")
    add(f"- Tốc độ suy luận {vn_num(m['sentences_per_second'], 1)} câu/giây với greedy decoding.\n")
    add("**Hạn chế**\n")
    add(f"- {vn_pct(u['sentence_unk_rate'], 1)} câu dịch chứa `<unk>` "
        f"({vn_pct(u['unk_token_rate'])} số token sinh ra); `<unk>` luôn bị tính là sai khi chấm BLEU.")
    if len(groups) >= 2 and groups[-1]["bleu"] < groups[0]["bleu"]:
        add(f"- BLEU giảm ở câu dài: nhóm {groups[0]['group']} token đạt {vn_num(groups[0]['bleu'])}, "
            f"nhóm {groups[-1]['group']} token còn {vn_num(groups[-1]['bleu'])}.")
    if m["bleu_length_ratio"] < 1:
        add(f"- Bản dịch ngắn hơn tham chiếu (tỷ lệ độ dài {vn_num(m['bleu_length_ratio'], 3)}, "
            f"brevity penalty {vn_num(m['bleu_brevity_penalty'], 3)}).")
    if m["repetition_sentences"]:
        add(f"- {vn_int(m['repetition_sentences'])} câu ({vn_pct(m['repetition_rate'])}) "
            "có dấu hiệu lặp từ hoặc cụm từ.")
    if m["reached_max_length"]:
        add(f"- {vn_int(m['reached_max_length'])} câu chạm giới hạn độ dài mà chưa sinh EOS.")
    add("- Vocabulary cấp từ (word-level, 30.000 từ mỗi ngôn ngữ) chỉ bao phủ một phần từ vựng "
        "tiếng Đức vốn giàu từ ghép; nhiều từ có trong vocabulary nhưng xuất hiện quá ít "
        "nên mô hình khó học tốt.\n")
    add("**Hướng cải thiện** (cho nghiên cứu tiếp theo; không thay đổi mô hình đã đánh giá)\n")
    add("- BPE/subword tokenization (ví dụ SentencePiece) để tách từ ghép và từ hiếm thành "
        "các đơn vị nhỏ hơn, giúp giảm `<unk>` và tăng khả năng khái quát với từ hiếm.")
    add("- Beam search thay cho greedy decoding (nếu dùng, cần áp dụng thống nhất cho cả nhóm).\n")

    add("## 8. Kết luận riêng cho Transformer Main\n")
    add(f"Transformer Main (checkpoint best epoch {m['best_epoch']}) đạt **BLEU {vn_num(m['bleu'])}** "
        f"(chrF {vn_num(m['chrf'])}) trên {vn_int(n)} câu Test IWSLT 2017 Anh → Đức với greedy "
        f"decoding. Hạn chế chính quan sát được là token `<unk>` xuất hiện ở "
        f"{vn_pct(u['sentence_unk_rate'], 1)} câu dịch, gắn với vocabulary cấp từ. "
        "Kết quả này chưa được so sánh với Seq2Seq và Seq2Seq + Attention.\n")

    add("## 9. Thông tin tái lập\n")
    add(f"- SacreBLEU signature: `{m['sacrebleu_signature']}`")
    add(f"- chrF signature: `{m['chrf_signature']}`")
    add(f"- Phiên bản thư viện: {', '.join(f'{k} {v}' for k, v in m['library_versions'].items())}")
    add(f"- Thời điểm đánh giá: {m['evaluated_at']}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def library_versions():
    import sacrebleu
    import sacremoses
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "sacrebleu": sacrebleu.__version__,
        "sacremoses": getattr(sacremoses, "__version__", "không rõ"),
    }
