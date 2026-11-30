"""
Bước 5 — Huấn luyện Transformer encoder-decoder (có lưu và tiếp tục huấn luyện).

Dùng cho:
  - huấn luyện chính thức trên toàn bộ train (n_train=None, n_val=None);
  - chạy thử / benchmark / kiểm tra resume trên tập con (output_root riêng).

Đầu ra mặc định (huấn luyện chính thức):
  results/train_logs/<run_name>/history.csv    loss + thời gian từng epoch (ghi sau MỖI epoch)
  results/train_logs/<run_name>/summary.json   tổng hợp, trạng thái chạy
  checkpoints/transformer/<run_name>/best.pt   trọng số có val loss thấp nhất
  checkpoints/transformer/<run_name>/last.pt   trạng thái đầy đủ để chạy tiếp
  checkpoints/transformer/<run_name>/last_prev.pt  bản của epoch trước (chỉ khi keep_prev=True)

last.pt chứa: trọng số, optimizer, scheduler, GradScaler (AMP), trạng thái
ngẫu nhiên (Python/NumPy/PyTorch/CUDA), best val loss, epoch tốt nhất (cho
early stopping), lịch sử từng epoch và các phiên chạy.
Khi Colab bị ngắt: mount lại Drive, gọi run(..., resume=True) với cùng
run_name -> huấn luyện tiếp từ epoch kế tiếp.

Quy ước loss: cross-entropy trung bình trên TOKEN thật (bỏ PAD). Theo cấu
hình nhóm, label smoothing = 0.0 nên loss tối ưu và loss báo cáo trùng nhau.
"""

import argparse
import csv
import json
import math
import os
import platform
import random
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.data_loader import (
    PAD_ID, load_encoded, make_dataloader, make_subset_indices,
    set_loader_epoch,
)
from src.models.transformer import build_transformer, count_parameters

FULL_TRAIN_SIZE = 206_112


# ----------------------------------------------------------------------
# Tiện ích chung
# ----------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": (torch.cuda.get_rng_state_all()
                 if torch.cuda.is_available() else None),
    }


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def inverse_sqrt_schedule(warmup_steps):
    r"""
    Hệ số nhân learning rate (Vaswani et al., 2017):
        f(s) = min(s / W, sqrt(W / s))
    Tăng tuyến tính tới lr đỉnh tại s = W, sau đó giảm theo 1/sqrt(s).
    """
    def factor(step):
        step = max(step, 1)
        return min(step / warmup_steps, math.sqrt(warmup_steps / step))
    return factor


def token_losses(logits, target, label_smoothing=0.0):
    r"""
    logits: [N, V] chỉ gồm các vị trí token thật; target: [N].
    Tính một lần log-softmax rồi suy ra cả hai loss (tổng trên N token):

        nll     = -log p(y)
        smooth  = -(1/V) * sum_c log p(c)
        loss_ls = (1 - eps) * nll + eps * smooth

    Đây đúng là định nghĩa label smoothing của F.cross_entropy.
    Trả về (nll_sum, ls_sum, n_tokens).
    """
    logp = F.log_softmax(logits.float(), dim=-1)          # [N, V]
    nll = -logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    if label_smoothing > 0:
        smooth = -logp.mean(dim=-1)
        ls = (1 - label_smoothing) * nll + label_smoothing * smooth
    else:
        ls = nll
    return nll.sum(), ls.sum(), target.numel()


def batch_logits(model, batch, device, use_amp):
    """Chạy mô hình, trả về logits [N, V] và nhãn [N] tại token thật."""
    src = batch["en_ids"].to(device, non_blocking=True)
    tgt = batch["de_ids"].to(device, non_blocking=True)
    tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]              # teacher forcing
    target_mask = tgt_out.ne(PAD_ID)
    with torch.autocast(device_type=device.type, dtype=torch.float16,
                        enabled=use_amp):
        logits = model(src, tgt_in, target_mask=target_mask)
    return logits, tgt_out[target_mask]


def gpu_info():
    if not torch.cuda.is_available():
        return {"name": "CPU", "total_vram_gb": None}
    props = torch.cuda.get_device_properties(0)
    return {
        "name": props.name,
        "total_vram_gb": round(props.total_memory / 1024 ** 3, 2),
    }


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ----------------------------------------------------------------------
# Lưu / nạp checkpoint
# ----------------------------------------------------------------------
def atomic_save(obj, path, keep_prev=False):
    """
    Ghi ra file tạm rồi đổi tên -> nếu phiên bị ngắt giữa lúc ghi thì file
    cũ vẫn nguyên vẹn. keep_prev=True giữ bản trước thành *_prev.pt.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    if keep_prev and path.exists():
        os.replace(path, path.with_name(path.stem + "_prev" + path.suffix))
    os.replace(tmp, path)


def free_space_gb(path):
    """
    Dung lượng còn trống (GB) nơi chứa `path`. Trên Colab, thư mục Drive
    đã mount trả về hạn mức còn lại của tài khoản Google Drive.
    """
    try:
        path.mkdir(parents=True, exist_ok=True)
        return shutil.disk_usage(path).free / 1024 ** 3
    except OSError:
        return None


def load_resume_state(ckpt_dir):
    """Đọc last.pt; nếu hỏng thì thử last_prev.pt. Trả về (state, path)."""
    for name in ("last.pt", "last_prev.pt"):
        path = ckpt_dir / name
        if not path.exists():
            continue
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
            return state, path
        except Exception as err:  # file ghi dở / Drive chưa đồng bộ xong
            print(f"Không đọc được {name}: {err}. Thử bản dự phòng.")
    return None, None


def _write_history(history, path):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


# ----------------------------------------------------------------------
# Train / evaluate một epoch
# ----------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, scheduler, scaler, device,
                    use_amp, label_smoothing, clip_norm, log_every=0,
                    epoch=1, max_nonfinite=20):
    model.train()
    nll_total, ls_total, tok_total, steps, nonfinite = 0.0, 0.0, 0, 0, 0
    n_batches = len(loader)
    _sync(device)
    start = time.perf_counter()

    for batch in loader:
        logits, target = batch_logits(model, batch, device, use_amp)
        nll_sum, ls_sum, n_tok = token_losses(logits, target,
                                              label_smoothing)
        loss = ls_sum / n_tok

        # Chặn NaN/Inf: bỏ qua batch lỗi; quá nhiều thì dừng để tắt AMP
        if not torch.isfinite(loss):
            nonfinite += 1
            optimizer.zero_grad(set_to_none=True)
            if nonfinite > max_nonfinite:
                raise FloatingPointError(
                    f"Loss NaN/Inf ở {nonfinite} batch trong epoch {epoch}. "
                    "Thử tắt AMP (use_amp=False), ghi lại thay đổi, rồi "
                    "chạy tiếp với resume=True."
                )
            continue

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        nll_total += nll_sum.item()
        ls_total += ls_sum.item()
        tok_total += n_tok
        steps += 1

        if log_every and steps % log_every == 0:
            print(f"  epoch {epoch} | step {steps:5d}/{n_batches} | "
                  f"loss {nll_total / tok_total:.4f} | "
                  f"lr {scheduler.get_last_lr()[0]:.2e} | "
                  f"{time.perf_counter() - start:.1f}s")

    _sync(device)
    elapsed = time.perf_counter() - start
    return {
        "train_loss": nll_total / tok_total,
        "train_loss_smoothed": ls_total / tok_total,
        "train_tokens": tok_total,
        "train_steps": steps,
        "nonfinite_steps": nonfinite,
        "train_time_s": elapsed,
        "train_tokens_per_s": tok_total / elapsed,
    }


@torch.no_grad()
def evaluate(model, loader, device, use_amp):
    model.eval()
    nll_total, tok_total = 0.0, 0
    _sync(device)
    start = time.perf_counter()
    for batch in loader:
        logits, target = batch_logits(model, batch, device, use_amp)
        nll_sum, _, n_tok = token_losses(logits, target, 0.0)
        nll_total += nll_sum.item()
        tok_total += n_tok
    _sync(device)
    val_loss = nll_total / tok_total
    return {
        "val_loss": val_loss,
        "val_ppl": math.exp(min(val_loss, 50)),
        "val_time_s": time.perf_counter() - start,
    }


# ----------------------------------------------------------------------
# Một lần huấn luyện hoàn chỉnh (có resume)
# ----------------------------------------------------------------------
def run(config_path, run_name, project_dir=".", train_records=None,
        val_records=None, n_train=None, n_val=None, epochs=None,
        batch_size=None, max_tokens=None, warmup_steps=None, seed=None,
        use_amp=None, resume=False, output_root=None, save_ckpt=True,
        save_optimizer=True, keep_prev=False, overwrite=False,
        allow_config_change=False, stop_after_epochs=None, log_every=0):
    """
    Huấn luyện theo config (có thể ghi đè vài tham số khi chạy thử).

    resume=True        : nếu đã có last.pt của run_name thì chạy tiếp.
    output_root        : None -> results/ + checkpoints/transformer/ (chính
                         thức); hoặc một thư mục riêng cho benchmark/test.
    save_optimizer     : ghi last.pt đầy đủ để resume (mặc định True).
    keep_prev          : giữ thêm last_prev.pt (+~750 MB với bản Main);
                         mặc định tắt để tiết kiệm dung lượng Drive.
    stop_after_epochs  : dừng sau k epoch của phiên này (giả lập bị ngắt).
    Trả về dict tổng hợp (cũng lưu ở summary.json).
    """
    project_dir = Path(project_dir)
    cfg = load_config(config_path)
    data_cfg, model_cfg, train_cfg = cfg["data"], cfg["model"], cfg["training"]

    seed = seed if seed is not None else cfg["experiment"]["seed"]
    epochs = epochs or train_cfg["max_epochs"]
    batch_size = batch_size or data_cfg.get("batch_size")
    max_tokens = max_tokens or data_cfg.get("max_tokens_per_batch")
    warmup_steps = warmup_steps or train_cfg["warmup_steps"]
    patience = train_cfg.get("early_stopping_patience")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if use_amp is None:
        use_amp = train_cfg.get("use_amp", True)
    use_amp = bool(use_amp and device.type == "cuda")
    if batch_size is None and max_tokens is None:
        raise ValueError("Cần batch_size hoặc max_tokens_per_batch")

    # ---- thư mục đầu ra ----
    if output_root is None:
        log_dir = project_dir / "results" / "train_logs" / run_name
        ckpt_dir = project_dir / "checkpoints" / "transformer" / run_name
        subset_dir = project_dir / "data" / "subsets"
    else:
        output_root = Path(output_root)
        log_dir = output_root / "train_logs" / run_name
        ckpt_dir = output_root / "checkpoints" / run_name
        subset_dir = output_root / "subsets"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Dấu vân tay cấu hình: chỉ cho chạy tiếp khi cấu hình không đổi
    signature = {
        "model": model_cfg,
        "training": {k: v for k, v in train_cfg.items()
                     if k not in ("max_epochs", "use_amp")},
        "seed": seed, "n_train": n_train, "n_val": n_val,
        "batch_size": batch_size, "max_tokens": max_tokens,
        "warmup_steps": warmup_steps,
    }

    state, state_path = (load_resume_state(ckpt_dir) if resume
                         else (None, None))
    if (state is None and not overwrite and save_optimizer
            and (ckpt_dir / "last.pt").exists()):
        raise FileExistsError(
            f"{ckpt_dir} đã có last.pt. Dùng resume=True để chạy tiếp, "
            "hoặc đổi run_name / overwrite=True để chạy lại từ đầu."
        )
    if state is not None:
        diffs = [k for k in signature
                 if json.dumps(signature[k], sort_keys=True)
                 != json.dumps(state["signature"].get(k), sort_keys=True)]
        if diffs and not allow_config_change:
            raise ValueError(
                f"Cấu hình khác với lần chạy đã lưu ở các mục: {diffs}. "
                "Không chạy tiếp để tránh trộn hai cấu hình. Đổi run_name, "
                "hoặc allow_config_change=True nếu thay đổi có chủ đích "
                "(và ghi lại lý do)."
            )
        if state["status"] == "early_stopped" or state["epoch"] >= epochs:
            print(f"{run_name}: đã kết thúc ({state['status']}) ở epoch "
                  f"{state['epoch']}. Không huấn luyện thêm.")
            return json.loads((log_dir / "summary.json").read_text(
                encoding="utf-8"))

    # ---- dữ liệu ----
    feat = project_dir / data_cfg["feature_dir"]
    if train_records is None:
        train_records = load_encoded(feat / "train_encoded.jsonl")
    if val_records is None:
        val_records = load_encoded(feat / "validation_encoded.jsonl")

    subsets = {}
    for split, records, n in [("train", train_records, n_train),
                              ("validation", val_records, n_val)]:
        if n is None or n == len(records):
            subsets[split] = records
            continue
        idx = make_subset_indices(len(records), size=n, seed=seed)
        subset_dir.mkdir(parents=True, exist_ok=True)
        (subset_dir / f"{split}_{n}_seed{seed}.json").write_text(
            json.dumps(idx), encoding="utf-8")
        subsets[split] = [records[i] for i in idx]

    loader_kw = dict(batch_size=batch_size, max_tokens=max_tokens, seed=seed,
                     max_len=data_cfg["max_len"])
    train_loader = make_dataloader(subsets["train"], shuffle=True, **loader_kw)
    val_loader = make_dataloader(subsets["validation"], shuffle=False,
                                 **loader_kw)

    # ---- mô hình + tối ưu ----
    set_seed(seed)
    src_v = len(json.loads((project_dir / data_cfg["vocab_en"]).read_text(
        encoding="utf-8")))
    tgt_v = len(json.loads((project_dir / data_cfg["vocab_de"]).read_text(
        encoding="utf-8")))
    model = build_transformer(model_cfg, src_v, tgt_v).to(device)
    n_params = count_parameters(model)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=train_cfg["lr"],
        betas=tuple(train_cfg["betas"]), eps=train_cfg["eps"],
        weight_decay=train_cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, inverse_sqrt_schedule(warmup_steps)
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    history, sessions = [], []
    best_val, best_epoch, start_epoch = float("inf"), 0, 1
    if state is not None:
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["scheduler_state"])
        if use_amp and state.get("scaler_state"):
            scaler.load_state_dict(state["scaler_state"])
        set_rng_state(state["rng_state"])
        history, sessions = state["history"], state["sessions"]
        # last.pt được ghi trước khi đo xong thời gian lưu checkpoint của
        # chính epoch đó -> lấy lại số đúng từ history.csv (ghi sau cùng)
        csv_path = log_dir / "history.csv"
        if csv_path.exists():
            with open(csv_path, encoding="utf-8-sig") as f:
                logged = {int(r["epoch"]): r for r in csv.DictReader(f)}
            for h in history:
                r = logged.get(h["epoch"])
                if r and h["ckpt_time_s"] == 0.0:
                    h["ckpt_time_s"] = float(r["ckpt_time_s"])
                    h["epoch_time_s"] = float(r["epoch_time_s"])
        for h in history:
            h.setdefault("disk_free_gb", None)
        best_val, best_epoch = state["best_val_loss"], state["best_epoch"]
        start_epoch = state["epoch"] + 1
        print(f"Chạy tiếp từ {state_path.name}: đã xong {state['epoch']} "
              f"epoch, best val_loss {best_val:.4f} (epoch {best_epoch}).")

    sessions.append({
        "started_at": _now(), "start_epoch": start_epoch,
        "device": gpu_info()["name"], "use_amp": use_amp,
        "torch_version": torch.__version__,
    })

    print(f"=== {run_name} ===")
    print(f"device={device} ({gpu_info()['name']}), AMP={use_amp}, "
          f"seed={seed}, phiên #{len(sessions)}")
    batching = (f"batch_size={batch_size}" if batch_size
                else f"max_tokens={max_tokens}")
    print(f"train={len(subsets['train']):,} câu ({len(train_loader)} batch), "
          f"val={len(subsets['validation']):,} câu, {batching}, "
          f"epochs={epochs}, warmup={warmup_steps}, "
          f"label_smoothing={train_cfg['label_smoothing']}")
    print(f"tham số: {n_params:,}")

    # Kích thước ước tính của last.pt: trọng số + 2 moment của Adam (fp32)
    param_gb = sum(p.numel() * p.element_size()
                   for p in model.parameters()) / 1024 ** 3
    need_gb = (3 * param_gb if save_optimizer else 0) + param_gb  # + best.pt
    free_gb = free_space_gb(ckpt_dir) if save_ckpt else None
    if free_gb is not None:
        print(f"Dung lượng trống nơi lưu checkpoint: {free_gb:.2f} GB "
              f"(cần ~{need_gb:.2f} GB cho last.pt + best.pt)")
        if free_gb < need_gb * 1.2:
            print("CẢNH BÁO: có thể không đủ dung lượng để lưu checkpoint. "
                  "Giải phóng bộ nhớ Drive (xóa file + dọn Thùng rác).")

    def build_summary(status):
        epoch_times = [h["epoch_time_s"] for h in history]
        vram = [h["peak_vram_gb"] for h in history if h["peak_vram_gb"]]
        return {
            "run_name": run_name, "status": status,
            "config_file": str(config_path), "model_config": model_cfg,
            "training_config": train_cfg, "seed": seed,
            "n_train": len(subsets["train"]),
            "n_val": len(subsets["validation"]),
            "batch_size": batch_size, "max_tokens_per_batch": max_tokens,
            "batches_per_epoch": len(train_loader),
            "max_epochs": epochs, "epochs_done": len(history),
            "warmup_steps": warmup_steps, "num_params": n_params,
            "python_version": platform.python_version(),
            "best_val_loss": best_val, "best_epoch": best_epoch,
            "final_train_loss": history[-1]["train_loss"] if history else None,
            "final_val_loss": history[-1]["val_loss"] if history else None,
            "total_train_time_s": sum(epoch_times),
            "mean_epoch_time_s": (sum(epoch_times) / len(epoch_times)
                                  if epoch_times else None),
            "peak_vram_gb": max(vram) if vram else None,
            "best_checkpoint": str(ckpt_dir / "best.pt") if save_ckpt else None,
            "estimated_full_train_epoch_time_s": (
                history[-1]["train_time_s"] * FULL_TRAIN_SIZE
                / len(subsets["train"]) if history else None),
            "sessions": sessions, "history": history,
        }

    # ---- vòng lặp epoch ----
    status, epochs_this_session = "running", 0
    for epoch in range(start_epoch, epochs + 1):
        set_loader_epoch(train_loader, epoch, seed)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        tr = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler, device,
            use_amp, train_cfg["label_smoothing"],
            train_cfg["clip_grad_norm"], log_every, epoch,
        )
        va = evaluate(model, val_loader, device, use_amp)
        peak_vram = (torch.cuda.max_memory_allocated() / 1024 ** 3
                     if device.type == "cuda" else None)

        is_best = va["val_loss"] < best_val
        if is_best:
            best_val, best_epoch = va["val_loss"], epoch
        if patience and epoch - best_epoch >= patience:
            status = "early_stopped"
        elif epoch == epochs:
            status = "completed"

        row = {
            "epoch": epoch,
            "train_loss": tr["train_loss"],
            "train_loss_smoothed": tr["train_loss_smoothed"],
            "val_loss": va["val_loss"],
            "val_ppl": va["val_ppl"],
            "lr": scheduler.get_last_lr()[0],
            "train_steps": tr["train_steps"],
            "nonfinite_steps": tr["nonfinite_steps"],
            "train_time_s": tr["train_time_s"],
            "val_time_s": va["val_time_s"],
            "ckpt_time_s": 0.0,
            "epoch_time_s": tr["train_time_s"] + va["val_time_s"],
            "train_tokens_per_s": tr["train_tokens_per_s"],
            "peak_vram_gb": peak_vram,
            "is_best": is_best,
            "session": len(sessions),
            "finished_at": _now(),
        }
        history.append(row)

        t0 = time.perf_counter()
        if save_ckpt and is_best:
            atomic_save({
                "model_state": model.state_dict(), "epoch": epoch,
                "metrics": {**tr, **va}, "config": cfg,
            }, ckpt_dir / "best.pt")
        if save_ckpt and save_optimizer:
            atomic_save({
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict(),
                "rng_state": get_rng_state(),
                "epoch": epoch, "status": status,
                "best_val_loss": best_val, "best_epoch": best_epoch,
                "history": history, "sessions": sessions,
                "signature": signature, "config": cfg,
            }, ckpt_dir / "last.pt", keep_prev=keep_prev)
        row["ckpt_time_s"] = time.perf_counter() - t0
        row["epoch_time_s"] += row["ckpt_time_s"]
        row["disk_free_gb"] = free_space_gb(ckpt_dir) if save_ckpt else None
        if row["disk_free_gb"] is not None \
                and row["disk_free_gb"] < 3 * param_gb:
            print(f"CẢNH BÁO: chỉ còn {row['disk_free_gb']:.2f} GB trống — "
                  "lần lưu sau có thể lỗi. Kiểm tra Thùng rác của Drive.")

        # Ghi log ngay sau mỗi epoch để không mất lịch sử khi bị ngắt
        _write_history(history, log_dir / "history.csv")
        (log_dir / "summary.json").write_text(json.dumps(
            build_summary(status), ensure_ascii=False, indent=2),
            encoding="utf-8")

        print(f"epoch {epoch}/{epochs} | train_loss {row['train_loss']:.4f} "
              f"| val_loss {row['val_loss']:.4f} (ppl {row['val_ppl']:.1f}) "
              f"| train {row['train_time_s']:.1f}s + val "
              f"{row['val_time_s']:.1f}s + ckpt {row['ckpt_time_s']:.1f}s"
              + (" | *best*" if is_best else ""))

        epochs_this_session += 1
        if status == "early_stopped":
            print(f"Early stopping: {patience} epoch liên tiếp không cải "
                  f"thiện val_loss (best: epoch {best_epoch}).")
            break
        if stop_after_epochs and epochs_this_session >= stop_after_epochs \
                and epoch < epochs:
            print(f"Dừng sau {stop_after_epochs} epoch của phiên này "
                  "(giả lập bị ngắt). Gọi lại với resume=True để chạy tiếp.")
            break

    summary = build_summary(status)
    (log_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Trạng thái: {status} | best val_loss {best_val:.4f} "
          f"(epoch {best_epoch}) | log: {log_dir}")

    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


# ----------------------------------------------------------------------
# Chạy từ dòng lệnh, vd. huấn luyện chính thức (tự chạy tiếp nếu đã có):
#   python -m src.train_transformer --config configs/transformer.yaml \
#       --run-name transformer_main --resume
# ----------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--output-root")
    parser.add_argument("--n-train", type=int)
    parser.add_argument("--n-val", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-epochs", type=int)
    parser.add_argument("--no-optimizer-state", action="store_true")
    parser.add_argument("--keep-prev", action="store_true")
    parser.add_argument("--log-every", type=int, default=200)
    args = parser.parse_args()
    run(args.config, args.run_name, args.project_dir,
        n_train=args.n_train, n_val=args.n_val, epochs=args.epochs,
        batch_size=args.batch_size, max_tokens=args.max_tokens,
        warmup_steps=args.warmup_steps, seed=args.seed,
        resume=args.resume, output_root=args.output_root,
        save_optimizer=not args.no_optimizer_state,
        keep_prev=args.keep_prev, stop_after_epochs=args.stop_after_epochs,
        log_every=args.log_every)
