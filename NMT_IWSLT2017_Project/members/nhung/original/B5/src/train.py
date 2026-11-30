"""
Huấn luyện chính thức Bước 5 (B5 Official): Seq2Seq LSTM không Attention (Nhung).
Bộ dữ liệu: IWSLT 2017 English-German (206.112 train / 888 validation).
Cấu hình: Nạp trực tiếp từ configs/lstm_no_attention.yaml.

Chức năng chính:
- Nạp cấu hình từ configs/lstm_no_attention.yaml
- Mặc định huấn luyện trên toàn bộ tập train (206.112 câu) và validation (888 câu)
- Lưu checkpoint kép:
    + best.pt: Lưu khi validation loss đạt kỷ lục mới
    + last.pt: Lưu sau mỗi epoch để resume an toàn khi Colab bị ngắt
- Khôi phục huấn luyện (--resume [path hoặc auto]):
    Phục hồi model, optimizer, GradScaler, epoch, best_val_loss, bad_epochs, history, tổng thời gian
- Early stopping (patience = 5)
- Ghi log lịch sử training (history.csv) và báo cáo tổng kết (summary.json)
- Hỗ trợ chế độ --smoke-test chạy trên thư mục riêng biệt (smoke/), không ảnh hưởng official
"""

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import yaml

# Đảm bảo import hoạt động đúng khi chạy từ thư mục gốc project
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (
    collate_batch,
    TranslationDataset,
    PAD_IDX,
    UNK_IDX,
    BOS_IDX,
    EOS_IDX,
)
from src.models.seq2seq_lstm import Encoder, Decoder, Seq2Seq, count_parameters


def set_seed(seed=42):
    """Cố định seed ngẫu nhiên cho tính tái lập kết quả."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def capture_rng_state(train_generator=None):
    """Lưu trạng thái RNG để resume gần như liên tục với lần chạy trước."""
    state = {
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "train_generator_state": train_generator.get_state() if train_generator is not None else None,
    }
    return state


def restore_rng_state(checkpoint, train_generator=None):
    """Khôi phục các trạng thái RNG đã lưu trong checkpoint."""
    if checkpoint.get("python_rng_state") is not None:
        random.setstate(checkpoint["python_rng_state"])
    if checkpoint.get("numpy_rng_state") is not None:
        np.random.set_state(checkpoint["numpy_rng_state"])
    if checkpoint.get("torch_rng_state") is not None:
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    cuda_states = checkpoint.get("cuda_rng_state_all")
    if torch.cuda.is_available() and cuda_states is not None:
        if isinstance(cuda_states, (torch.Tensor, np.ndarray)):
            cuda_states = [cuda_states]

        cuda_states = [
            torch.as_tensor(state, dtype=torch.uint8, device="cpu")
            for state in cuda_states
        ]

        torch.cuda.set_rng_state_all(cuda_states)
    generator_state = checkpoint.get("train_generator_state")
    if train_generator is not None and generator_state is not None:
        generator_state = torch.as_tensor(
            generator_state,
            dtype=torch.uint8,
            device="cpu"
        )
        train_generator.set_state(generator_state)


def load_yaml_config(config_path):
    """Đọc file cấu hình YAML."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_vocab_sizes(feature_dir, vocab_en_file="vocab_en.json", vocab_de_file="vocab_de.json"):
    """Nạp kích thước từ vựng từ file JSON trong thư mục features."""
    vocab_en_path = feature_dir / vocab_en_file
    vocab_de_path = feature_dir / vocab_de_file

    if vocab_en_path.exists() and vocab_de_path.exists():
        with open(vocab_en_path, "r", encoding="utf-8") as f:
            v_en = json.load(f)
        with open(vocab_de_path, "r", encoding="utf-8") as f:
            v_de = json.load(f)
        return len(v_en), len(v_de)

    # Dự phòng chuẩn theo Bước 3 nếu chưa tìm thấy file
    return 30004, 30004


def create_subset_loader(dataset, subset_size, batch_size, shuffle, seed=42, device=None):
    """Tạo DataLoader cho một tập con cố định (chỉ dùng cho smoke test)."""
    subset_size = min(subset_size, len(dataset))
    generator = torch.Generator()
    generator.manual_seed(seed)

    indices = torch.randperm(len(dataset), generator=generator)[:subset_size].tolist()
    subset = Subset(dataset, indices)

    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_batch,
        num_workers=0,
        pin_memory=(device is not None and device.type == "cuda"),
        generator=generator
    )


def train_epoch(model, loader, optimizer, criterion, scaler, device, use_amp, teacher_forcing_ratio, clip):
    """Huấn luyện mô hình trong 1 epoch. Trả về đúng 3 giá trị: (avg_loss, epoch_time, total_tokens)."""
    model.train()
    total_loss = 0.0
    total_tokens = 0
    start_time = time.time()

    for src, tgt, src_lengths in loader:
        src = src.to(device, non_blocking=True)
        tgt = tgt.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            output = model(
                src=src,
                tgt=tgt,
                teacher_forcing_ratio=teacher_forcing_ratio,
                src_lengths=src_lengths
            )

            output_dim = output.shape[-1]
            output = output.reshape(-1, output_dim)
            target = tgt[:, 1:].reshape(-1)

            loss_sum = criterion(output, target)
            non_pad_tokens = (target != PAD_IDX).sum()
            loss = loss_sum / non_pad_tokens.clamp(min=1)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()

        total_loss += loss_sum.detach().item()
        total_tokens += non_pad_tokens.item()

    epoch_time = time.time() - start_time
    avg_loss = total_loss / max(total_tokens, 1)
    return avg_loss, epoch_time, total_tokens


def evaluate_loss(model, loader, criterion, device, use_amp):
    """Đánh giá loss trên tập validation. Trả về đúng 3 giá trị: (avg_loss, epoch_time, total_tokens)."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    start_time = time.time()

    with torch.no_grad():
        for src, tgt, src_lengths in loader:
            src = src.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                # Khi validate, dùng teacher_forcing_ratio=1.0 để đo CrossEntropy chuẩn xác theo target prefix
                output = model(
                    src=src,
                    tgt=tgt,
                    teacher_forcing_ratio=1.0,
                    src_lengths=src_lengths
                )
                output_dim = output.shape[-1]
                output = output.reshape(-1, output_dim)
                target = tgt[:, 1:].reshape(-1)

                loss_sum = criterion(output, target)

            non_pad_tokens = (target != PAD_IDX).sum().item()
            total_loss += loss_sum.item()
            total_tokens += non_pad_tokens

    epoch_time = time.time() - start_time
    avg_loss = total_loss / max(total_tokens, 1)
    return avg_loss, epoch_time, total_tokens


def save_history_csv(history, csv_path):
    """Lưu lịch sử huấn luyện ra file CSV."""
    if not history:
        return
    fieldnames = list(history[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def parse_args():
    """Khai báo các tham số dòng lệnh một lần duy nhất, không trùng lặp."""
    parser = argparse.ArgumentParser(
        description="Huấn luyện mô hình B5 Official: Seq2Seq LSTM không Attention (Nhung)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/lstm_no_attention.yaml",
        help="Đường dẫn file cấu hình YAML (mặc định: configs/lstm_no_attention.yaml)"
    )
    parser.add_argument(
        "--resume",
        type=str,
        nargs="?",
        const="auto",
        default=None,
        help="Khôi phục huấn luyện từ checkpoint ('auto' để tìm last.pt trong checkpoint_dir, hoặc chỉ định đường dẫn file .pt)"
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Chạy smoke test ngắn trên CPU/GPU để kiểm tra pipeline (1 epoch, 128 mẫu train, 64 mẫu val, lưu tại smoke/)"
    )
    parser.add_argument("--epochs", type=int, default=None, help="Ghi đè số epoch tối đa (mặc định đọc từ YAML: 20)")
    parser.add_argument("--batch-size", type=int, default=None, help="Ghi đè batch size (mặc định đọc từ YAML: 64)")
    parser.add_argument("--lr", type=float, default=None, help="Ghi đè learning rate (mặc định đọc từ YAML: 0.001)")
    parser.add_argument("--device", type=str, default=None, help="Thiết bị chạy ('cuda' hoặc 'cpu')")
    parser.add_argument("--data-dir", type=str, default=None, help="Ghi đè thư mục features")
    parser.add_argument("--save-dir", type=str, default=None, help="Ghi đè thư mục lưu checkpoints")
    parser.add_argument("--results-dir", type=str, default=None, help="Ghi đè thư mục lưu kết quả results")
    return parser.parse_args()


def main():
    args = parse_args()

    # 1. NẠP CẤU HÌNH TỪ FILE YAML
    config_file_path = PROJECT_ROOT / args.config
    cfg = load_yaml_config(config_file_path)

    exp_cfg = cfg.get("experiment", {})
    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})

    # Các tham số đọc trực tiếp từ YAML
    seed = exp_cfg.get("seed", 42)
    exp_name = exp_cfg.get("name", "lstm_no_attention_nhung_official")

    batch_size = args.batch_size if args.batch_size is not None else data_cfg.get("batch_size", 64)
    train_file = data_cfg.get("train_file", "train_encoded.jsonl")
    val_file = data_cfg.get("validation_file", "validation_encoded.jsonl")
    vocab_en_file = data_cfg.get("vocab_en", "vocab_en.json")
    vocab_de_file = data_cfg.get("vocab_de", "vocab_de.json")

    embedding_dim = model_cfg.get("embedding_dim", 256)
    hidden_dim = model_cfg.get("hidden_dim", 512)
    num_layers = model_cfg.get("num_layers", 2)
    dropout = model_cfg.get("dropout", 0.3)

    learning_rate = args.lr if args.lr is not None else train_cfg.get("learning_rate", 0.001)
    teacher_forcing_ratio = train_cfg.get("teacher_forcing_ratio", 0.5)
    gradient_clip = train_cfg.get("gradient_clip_norm", 1.0)
    max_epochs = args.epochs if args.epochs is not None else train_cfg.get("max_epochs", 20)
    patience = train_cfg.get("early_stopping_patience", 5)

    # 2. THIẾT LẬP SEED VÀ THIẾT BỊ
    set_seed(seed)
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_amp = (device.type == "cuda") and train_cfg.get("use_amp", True)

    # 3. PHÂN ĐỊNH THƯ MỤC LƯU TRỮ (SMOKE TEST VS OFFICIAL)
    feature_dir = Path(args.data_dir) if args.data_dir else (PROJECT_ROOT / data_cfg.get("feature_dir", "data/features"))

    if args.smoke_test:
        checkpoint_dir = PROJECT_ROOT / "checkpoints" / exp_name / "smoke"
        results_dir = PROJECT_ROOT / "results" / exp_name / "smoke"
    else:
        checkpoint_dir = Path(args.save_dir) if args.save_dir else (PROJECT_ROOT / "checkpoints" / exp_name)
        results_dir = Path(args.results_dir) if args.results_dir else (PROJECT_ROOT / "results" / exp_name)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    best_checkpoint_path = checkpoint_dir / "best.pt"
    last_checkpoint_path = checkpoint_dir / "last.pt"
    history_csv_path = results_dir / "history.csv"
    summary_json_path = results_dir / "summary.json"

    print("=" * 70)
    print("HUẤN LUYỆN B5 OFFICIAL: SEQ2SEQ LSTM KHÔNG ATTENTION (NHUNG)")
    print("=" * 70)
    print(f"Cấu hình file: {config_file_path}")
    print(f"Thiết bị: {device} (Tên: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"AMP FP16: {use_amp} | Seed: {seed} | Batch size: {batch_size}")
    print(f"Thư mục Features: {feature_dir}")
    print(f"Thư mục Checkpoints: {checkpoint_dir}")
    print(f"Thư mục Results: {results_dir}")

    # 4. NẠP TỪ VỰNG VÀ DỮ LIỆU
    input_dim, output_dim = load_vocab_sizes(feature_dir, vocab_en_file, vocab_de_file)
    print(f"Kích thước từ vựng: EN={input_dim:,} | DE={output_dim:,}")

    train_generator = torch.Generator().manual_seed(seed)
    if args.smoke_test:
        print("\n[CHẾ ĐỘ SMOKE TEST]: Nạp 128 mẫu train, 64 mẫu validation để kiểm tra pipeline.")
        train_dataset = TranslationDataset(feature_dir / train_file, max_samples=128)
        val_dataset = TranslationDataset(feature_dir / val_file, max_samples=64)
        train_loader = create_subset_loader(train_dataset, 128, batch_size, shuffle=True, seed=seed, device=device)
        val_loader = create_subset_loader(val_dataset, 64, batch_size, shuffle=False, seed=seed, device=device)
        # Lấy đúng generator đang được RandomSampler dùng để shuffle train.
        train_generator = train_loader.sampler.generator
        max_epochs = 1 if args.epochs is None else args.epochs
    else:
        print("\n[CHẾ ĐỘ B5 OFFICIAL]: Đang nạp toàn bộ tập dữ liệu chính thức...")
        train_dataset = TranslationDataset(feature_dir / train_file)
        val_dataset = TranslationDataset(feature_dir / val_file)

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_batch,
            num_workers=train_cfg.get("num_workers", 0),
            pin_memory=(device.type == "cuda"),
            generator=train_generator
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_batch,
            num_workers=train_cfg.get("num_workers", 0),
            pin_memory=(device.type == "cuda")
        )

    print(f"Số mẫu Train: {len(train_dataset):,} (Batches: {len(train_loader):,})")
    print(f"Số mẫu Validation: {len(val_dataset):,} (Batches: {len(val_loader):,})")

    # 5. KHỞI TẠO MÔ HÌNH VÀ OPTIMIZER
    encoder = Encoder(
        input_dim=input_dim,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        pad_idx=PAD_IDX
    )
    decoder = Decoder(
        output_dim=output_dim,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        pad_idx=PAD_IDX
    )
    model = Seq2Seq(encoder, decoder).to(device)

    num_params = count_parameters(model)
    print(f"Tổng tham số trainable: {num_params:,}")

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, reduction="sum")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # 6. XỬ LÝ RESUME TRAINING
    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history = []
    total_training_time_s = 0.0

    resume_target = None
    if args.resume:
        if args.resume == "auto":
            resume_target = last_checkpoint_path if last_checkpoint_path.exists() else None
        else:
            resume_target = Path(args.resume)

    if args.resume and (resume_target is None or not resume_target.exists()):
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint resume: {resume_target}. "
            "Với --resume auto, cần có last.pt trong checkpoint_dir."
        )

    if resume_target is not None:
        print(f"\n[RESUME]: Đang nạp checkpoint từ: {resume_target}")
        checkpoint = torch.load(resume_target, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if use_amp and checkpoint.get("scaler_state_dict") is not None:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        restore_rng_state(checkpoint, train_generator=train_generator)

        start_epoch = checkpoint.get("epoch", 0) + 1
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        best_epoch = checkpoint.get("best_epoch", 0)
        bad_epochs = checkpoint.get("bad_epochs", 0)
        history = checkpoint.get("history", [])
        total_training_time_s = checkpoint.get("total_training_time_s", 0.0)

        print(f"-> Khôi phục thành công! Tiếp tục từ Epoch {start_epoch}/{max_epochs}.")
        print(f"-> Best Val Loss trước đó: {best_val_loss:.4f} (ở Epoch {best_epoch}), bad_epochs: {bad_epochs}")
    if start_epoch > max_epochs:
        print(f"Mô hình đã hoàn thành {start_epoch - 1}/{max_epochs} epochs. Không cần huấn luyện thêm.")
        return

    # 7. VÒNG LẶP HUẤN LUYỆN CHÍNH THỨC
    print("\n" + "=" * 70)
    print(f"BẮT ĐẦU HUẤN LUYỆN (TỪ EPOCH {start_epoch} ĐẾN {max_epochs})")
    print("=" * 70)

    for epoch in range(start_epoch, max_epochs + 1):
        epoch_start_time = time.time()

        train_loss, train_time, train_tokens = train_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            teacher_forcing_ratio=teacher_forcing_ratio,
            clip=gradient_clip
        )

        val_loss, val_time, val_tokens = evaluate_loss(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp
        )

        epoch_time = time.time() - epoch_start_time
        total_training_time_s += epoch_time
        val_ppl = math.exp(min(val_loss, 100.0))

        is_best = False
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            bad_epochs = 0
            is_best = True
        else:
            bad_epochs += 1

        # Ghi nhận record lịch sử cho epoch
        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_ppl": round(val_ppl, 2),
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
            "train_time_s": round(train_time, 2),
            "val_time_s": round(val_time, 2),
            "epoch_time_s": round(epoch_time, 2),
            "is_best": is_best,
            "bad_epochs": bad_epochs,
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        history.append(epoch_record)

        print(
            f"Epoch {epoch:02d}/{max_epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} (PPL: {val_ppl:.2f}) | "
            f"TG: {epoch_time:.1f}s | "
            f"{'★ BEST' if is_best else f'bad={bad_epochs}/{patience}'}"
        )

        # Lưu checkpoint LAST sau mỗi epoch (phục vụ Resume nếu Colab ngắt)
        state_to_save = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict() if use_amp else None,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "bad_epochs": bad_epochs,
            "history": history,
            "total_training_time_s": total_training_time_s,
            "config": cfg,
            "src_vocab_size": input_dim,
            "tgt_vocab_size": output_dim,
            **capture_rng_state(train_generator=train_generator),
        }
        torch.save(state_to_save, last_checkpoint_path)

        # Lưu checkpoint BEST nếu val loss cải thiện
        if is_best:
            torch.save(state_to_save, best_checkpoint_path)
            print(f"  -> Đã cập nhật best checkpoint tại: {best_checkpoint_path}")

        # Cập nhật liên tục history.csv và summary.json sau mỗi epoch
        save_history_csv(history, history_csv_path)

        summary_data = {
            "experiment": exp_name,
            "architecture": model_cfg.get("architecture", "Seq2Seq_LSTM_No_Attention"),
            "status": "completed" if epoch == max_epochs else "running",
            "epochs_completed": epoch,
            "max_epochs": max_epochs,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "best_val_ppl": math.exp(min(best_val_loss, 100.0)),
            "bad_epochs": bad_epochs,
            "early_stopping_patience": patience,
            "num_parameters": num_params,
            "total_training_time_s": round(total_training_time_s, 2),
            "device": str(device),
            "use_amp": use_amp,
            "best_checkpoint": str(best_checkpoint_path),
            "last_checkpoint": str(last_checkpoint_path),
            "history": history
        }
        with open(summary_json_path, "w", encoding="utf-8") as f:
            json.dump(summary_data, f, indent=2, ensure_ascii=False)

        # Kiểm tra Early Stopping
        if bad_epochs >= patience:
            print(f"\n[EARLY STOPPING]: Không cải thiện trong {patience} epoch liên tiếp. Dừng huấn luyện tại epoch {epoch}.")
            summary_data["status"] = "early_stopped"
            with open(summary_json_path, "w", encoding="utf-8") as f:
                json.dump(summary_data, f, indent=2, ensure_ascii=False)
            break

    print("\n" + "=" * 70)
    print("KẾT THÚC HUẤN LUYỆN")
    print("=" * 70)
    print(f"Tổng thời gian: {total_training_time_s/60:.2f} phút")
    print(f"Best Validation Loss: {best_val_loss:.4f} (Epoch {best_epoch})")
    print(f"Best Checkpoint: {best_checkpoint_path}")
    print(f"Last Checkpoint: {last_checkpoint_path}")
    print(f"History CSV: {history_csv_path}")
    print(f"Summary JSON: {summary_json_path}")

    # Chạy thử nghiệm suy luận nhanh nếu là smoke test
    if args.smoke_test:
        sample_src, _, sample_lens = next(iter(val_loader))
        sample_src = sample_src[:2].to(device)
        sample_lens = sample_lens[:2]
        translations = model.translate(sample_src, max_len=15, src_lengths=sample_lens)
        assert translations.shape[0] == 2
        assert translations.shape[1] == 15
        print("\n[SMOKE TEST THÀNH CÔNG]: Kiểm tra greedy translate() và pipeline hoàn tất 100%!")


if __name__ == "__main__":
    main()
