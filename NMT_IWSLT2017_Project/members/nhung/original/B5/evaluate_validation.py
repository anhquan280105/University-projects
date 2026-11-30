"""
Evaluate Seq2Seq LSTM No-Attention on VALIDATION only.
This script does NOT train and does NOT write into any experiment/test folder.
Run from project root:
python src/evaluate_validation.py
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch
import yaml

from torch.utils.data import DataLoader
from src.data_loader import (
    TranslationDataset, collate_batch,
    PAD_IDX, UNK_IDX, BOS_IDX, EOS_IDX,
)
from src.models.seq2seq_lstm import Encoder, Decoder, Seq2Seq, count_parameters


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def make_id_to_token(vocab):
    # Support common vocab JSON forms: token->id or list of tokens.
    if isinstance(vocab, list):
        return {i: token for i, token in enumerate(vocab)}
    if isinstance(vocab, dict):
        if vocab and all(isinstance(v, int) for v in vocab.values()):
            return {int(i): token for token, i in vocab.items()}
        if vocab and all(str(k).isdigit() for k in vocab.keys()):
            return {int(k): v for k, v in vocab.items()}
    raise ValueError("Không nhận diện được cấu trúc vocab JSON (mong đợi token->id hoặc id->token).")


def ids_to_text(ids, id_to_token):
    tokens = []
    for idx in ids:
        idx = int(idx)
        if idx == EOS_IDX:
            break
        if idx in (PAD_IDX, BOS_IDX):
            continue
        tokens.append(id_to_token.get(idx, "<UNK>"))
    # Common subword detokenization conventions
    text = " ".join(tokens)
    text = text.replace(" ##", "").replace("▁", " ").replace("@@ ", "")
    return " ".join(text.split()).strip()


def greedy_decode(model, src, src_len, max_len=60):
    model.eval()
    with torch.no_grad():
        _, hidden, cell = model.encoder(src, src_lengths=src_len)
        token = torch.tensor([BOS_IDX], device=src.device)
        result = []
        for _ in range(max_len):
            logits, hidden, cell = model.decoder(token, hidden, cell)
            token = logits.argmax(dim=1)
            idx = int(token.item())
            if idx == EOS_IDX:
                break
            result.append(idx)
        return result


def beam_decode(model, src, src_len, beam_size=4, max_len=60, length_penalty=0.6):
    """Beam search for a single source sentence; length-normalized log score."""
    model.eval()
    with torch.no_grad():
        _, h0, c0 = model.encoder(src, src_lengths=src_len)
        beams = [([BOS_IDX], 0.0, h0, c0, False)]

        for _ in range(max_len):
            candidates = []
            all_finished = True
            for tokens, score, hidden, cell, finished in beams:
                if finished:
                    candidates.append((tokens, score, hidden, cell, True))
                    continue
                all_finished = False
                input_token = torch.tensor([tokens[-1]], device=src.device)
                logits, next_hidden, next_cell = model.decoder(input_token, hidden, cell)
                log_probs = torch.log_softmax(logits.squeeze(0), dim=-1)
                top_scores, top_ids = torch.topk(log_probs, beam_size)

                for lp, next_id in zip(top_scores.tolist(), top_ids.tolist()):
                    new_tokens = tokens + [int(next_id)]
                    new_score = score + float(lp)
                    candidates.append((
                        new_tokens, new_score, next_hidden.clone(), next_cell.clone(),
                        int(next_id) == EOS_IDX
                    ))

            if all_finished:
                break

            def rank(item):
                toks, sc, _, _, _ = item
                length = max(1, len(toks) - 1)
                norm = ((5.0 + length) / 6.0) ** length_penalty
                return sc / norm

            beams = sorted(candidates, key=rank, reverse=True)[:beam_size]
            if all(b[4] for b in beams):
                break

        best = max(beams, key=lambda b: ((b[1] / (((5.0 + max(1, len(b[0])-1))/6.0) ** length_penalty))))
        tokens = best[0][1:]
        if EOS_IDX in tokens:
            tokens = tokens[:tokens.index(EOS_IDX)]
        return tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/lstm_no_attention.yaml")
    parser.add_argument("--checkpoint", default=None, help="Mặc định checkpoints/<experiment>/best.pt")
    parser.add_argument("--data-dir", default=None, help="Mặc định lấy feature_dir trong YAML")
    parser.add_argument("--output-dir", default=None, help="Mặc định results/validation/<experiment>")
    parser.add_argument("--beam-size", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=60)
    parser.add_argument("--max-val-samples", type=int, default=None, help="Chỉ dùng khi muốn chạy thử nhanh; mặc định toàn bộ Val")
    args = parser.parse_args()

    project_root = Path.cwd().resolve()
    config_path = project_root / args.config
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    exp_name = cfg.get("experiment", {}).get("name", "lstm_no_attention_nhung_official")
    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    feature_dir = Path(args.data_dir) if args.data_dir else project_root / data_cfg.get("feature_dir", "data/features")
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else project_root / "checkpoints" / exp_name / "best.pt"
    output_dir = Path(args.output_dir) if args.output_dir else project_root / "results" / "validation" / exp_name
    output_dir.mkdir(parents=True, exist_ok=True)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {checkpoint_path}")
    if not (feature_dir / data_cfg.get("vocab_en", "vocab_en.json")).exists():
        raise FileNotFoundError(f"Thiếu vocab hoặc feature folder: {feature_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_en = load_json(feature_dir / data_cfg.get("vocab_en", "vocab_en.json"))
    vocab_de = load_json(feature_dir / data_cfg.get("vocab_de", "vocab_de.json"))
    id_to_de = make_id_to_token(vocab_de)

    # Load ONLY validation file. Train and Test data are not read by this evaluator.
    val_file = feature_dir / data_cfg.get("validation_file", "validation_encoded.jsonl")
    val_dataset = TranslationDataset(val_file, max_samples=args.max_val_samples)
    val_loader = DataLoader(
        val_dataset,
        batch_size=data_cfg.get("batch_size", 64),
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=cfg.get("training", {}).get("num_workers", 0),
    )

    encoder = Encoder(
        input_dim=len(vocab_en),
        embedding_dim=model_cfg.get("embedding_dim", 256),
        hidden_dim=model_cfg.get("hidden_dim", 512),
        num_layers=model_cfg.get("num_layers", 2),
        dropout=model_cfg.get("dropout", 0.3),
        pad_idx=PAD_IDX,
    )
    decoder = Decoder(
        output_dim=len(vocab_de),
        embedding_dim=model_cfg.get("embedding_dim", 256),
        hidden_dim=model_cfg.get("hidden_dim", 512),
        num_layers=model_cfg.get("num_layers", 2),
        dropout=model_cfg.get("dropout", 0.3),
        pad_idx=PAD_IDX,
    )
    model = Seq2Seq(encoder, decoder).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,  # trusted checkpoint trained by you
    )
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    model.eval()

    records = []
    refs, greedy_hyps, beam_hyps = [], [], []
    start = time.time()

    for batch_idx, (src_batch, tgt_batch, src_lengths) in enumerate(val_loader):
        src_batch = src_batch.to(device)
        tgt_batch = tgt_batch.to(device)
        src_lengths = src_lengths.to(device)

        for i in range(src_batch.size(0)):
            src = src_batch[i:i+1]
            src_len = src_lengths[i:i+1]
            tgt = tgt_batch[i].tolist()

            ref = ids_to_text(tgt, id_to_de)
            greedy_ids = greedy_decode(model, src, src_len, max_len=args.max_len)
            beam_ids = beam_decode(
                model, src, src_len, beam_size=args.beam_size,
                max_len=args.max_len
            )
            greedy_text = ids_to_text(greedy_ids, id_to_de)
            beam_text = ids_to_text(beam_ids, id_to_de)

            refs.append(ref)
            greedy_hyps.append(greedy_text)
            beam_hyps.append(beam_text)
            records.append({
                "index": len(records),
                "reference_de": ref,
                "greedy_translation": greedy_text,
                "beam_translation": beam_text,
            })

        if (batch_idx + 1) % 5 == 0:
            print(f"Validation batches processed: {batch_idx+1}/{len(val_loader)}")

    elapsed = time.time() - start

    try:
        import sacrebleu
        greedy_bleu = sacrebleu.corpus_bleu(greedy_hyps, [refs]).score
        beam_bleu = sacrebleu.corpus_bleu(beam_hyps, [refs]).score
        bleu_method = "SacreBLEU corpus BLEU"
    except ImportError:
        raise ImportError("Cần cài SacreBLEU: !pip install sacrebleu")

    csv_path = output_dir / "translations_validation.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    metrics = {
        "experiment": exp_name,
        "split": "validation",
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "best_epoch": checkpoint.get("best_epoch"),
        "best_validation_loss_from_checkpoint": checkpoint.get("best_val_loss"),
        "validation_samples_evaluated": len(records),
        "architecture": model_cfg.get("architecture", "Seq2Seq_LSTM_No_Attention"),
        "embedding_dim": model_cfg.get("embedding_dim", 256),
        "hidden_dim": model_cfg.get("hidden_dim", 512),
        "num_layers": model_cfg.get("num_layers", 2),
        "dropout": model_cfg.get("dropout", 0.3),
        "trainable_parameters": count_parameters(model),
        "beam_size": args.beam_size,
        "max_decode_length": args.max_len,
        "bleu_method": bleu_method,
        "greedy_bleu": round(greedy_bleu, 4),
        "beam_bleu": round(beam_bleu, 4),
        "evaluation_time_seconds": round(elapsed, 2),
        "note": "Validation only; test split is not loaded or evaluated.",
    }
    metrics_path = output_dir / "metrics_validation.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    summary_path = output_dir / "summary_validation.md"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"""# Validation Evaluation — {exp_name}

- Checkpoint: `{checkpoint_path}`
- Checkpoint epoch: {checkpoint.get('epoch')}
- Best epoch (checkpoint metadata): {checkpoint.get('best_epoch')}
- Validation samples: {len(records)}
- Model: Seq2Seq LSTM No-Attention
- Trainable parameters: {count_parameters(model):,}
- Greedy BLEU: **{greedy_bleu:.4f}**
- Beam Search (k={args.beam_size}) BLEU: **{beam_bleu:.4f}**
- Evaluation duration: {elapsed:.2f} seconds

## Interpretation
Use Validation BLEU to compare decoding choices (Greedy vs Beam). Do not report these as final Test results.
""")

    print("\\nVALIDATION EVALUATION COMPLETE")
    print(f"Greedy BLEU: {greedy_bleu:.4f}")
    print(f"Beam BLEU (k={args.beam_size}): {beam_bleu:.4f}")
    print(f"Saved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
