import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence


PAD_IDX = 0
UNK_IDX = 1
BOS_IDX = 2
EOS_IDX = 3


class TranslationDataset(Dataset):
    """Dataset cho bài toán dịch máy Anh - Đức từ các file JSONL đã mã hóa token IDs."""

    def __init__(self, file_path, max_samples=None):
        self.data = []
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file dữ liệu: {file_path}")

        with open(file_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if max_samples is not None and i >= max_samples:
                    break
                record = json.loads(line)
                self.data.append(record)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        record = self.data[idx]
        src = torch.tensor(record["en_ids"], dtype=torch.long)
        tgt = torch.tensor(record["de_ids"], dtype=torch.long)
        return src, tgt


def collate_batch(batch):
    """Padding động cho batch nguồn và đích theo độ dài lớn nhất trong batch."""
    src_batch, tgt_batch = zip(*batch)

    # Độ dài chuỗi nguồn trước khi pad (dùng cho pack_padded_sequence)
    src_lengths = torch.tensor(
        [len(src) for src in src_batch],
        dtype=torch.long
    )

    # Dynamic padding theo batch
    src_batch = pad_sequence(
        src_batch,
        batch_first=True,
        padding_value=PAD_IDX
    )

    tgt_batch = pad_sequence(
        tgt_batch,
        batch_first=True,
        padding_value=PAD_IDX
    )

    return src_batch, tgt_batch, src_lengths


def create_dataloaders(
    feature_dir,
    batch_size=64,
    num_workers=0,
    max_train_samples=None,
    max_val_samples=None,
    max_test_samples=None,
    include_test=True
):
    """Tạo DataLoader cho train, validation (và tùy chọn test)."""
    feature_dir = Path(feature_dir)

    train_path = feature_dir / "train_encoded.jsonl"
    val_path = feature_dir / "validation_encoded.jsonl"
    test_path = feature_dir / "test_encoded.jsonl"

    train_dataset = TranslationDataset(train_path, max_samples=max_train_samples)
    val_dataset = TranslationDataset(val_path, max_samples=max_val_samples)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_batch,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=num_workers
    )

    test_loader = None
    if include_test and test_path.exists():
        test_dataset = TranslationDataset(test_path, max_samples=max_test_samples)
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_batch,
            num_workers=num_workers
        )

    return train_loader, val_loader, test_loader
