"""
Đọc dữ liệu đã mã hóa ở Bước 3 và tạo DataLoader dùng chung cho cả 3 mô hình.

Quy ước giữ nguyên từ Bước 3:
    PAD=0, UNK=1, BOS=2, EOS=3
    en_ids: [w1, ..., wn, EOS]
    de_ids: [BOS, w1, ..., wm, EOS]
    mask:   True = token thật, False = padding
"""

import json
import math
import random
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Sampler

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]


# ----------------------------------------------------------------------
# Đọc file
# ----------------------------------------------------------------------
def load_encoded(path, limit=None):
    """Đọc file *_encoded.jsonl thành list[dict(en_ids, de_ids)]."""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            records.append({
                "en_ids": record["en_ids"],
                "de_ids": record["de_ids"],
            })
            if limit is not None and len(records) >= limit:
                break
    return records


def load_vocab(path):
    """Trả về (token_to_id, id_to_token)."""
    token_to_id = json.loads(Path(path).read_text(encoding="utf-8"))
    id_to_token = {idx: token for token, idx in token_to_id.items()}
    return token_to_id, id_to_token


def decode_ids(ids, id_to_token, skip_special=True):
    """Chuyển list ID -> list token; dừng tại EOS đầu tiên."""
    tokens = []
    for token_id in ids:
        token_id = int(token_id)
        if token_id == EOS_ID:
            break
        token = id_to_token.get(token_id, "<unk>")
        if skip_special and token in SPECIAL_TOKENS:
            continue
        tokens.append(token)
    return tokens


# ----------------------------------------------------------------------
# Dataset + collate
# ----------------------------------------------------------------------
class TranslationDataset(Dataset):
    """Bọc list record; lọc (tùy chọn) câu dài hơn max_len token."""

    def __init__(self, records, max_len=None):
        if max_len is not None:
            records = [
                r for r in records
                if len(r["en_ids"]) <= max_len
                and len(r["de_ids"]) <= max_len
            ]
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        return self.records[idx]

    def num_tokens(self, idx):
        """Độ dài dùng để gom batch theo token."""
        r = self.records[idx]
        return max(len(r["en_ids"]), len(r["de_ids"]))


def collate_batch(records):
    """
    Giống hàm collate_batch ở Bước 3 (padding động theo batch).
    Trả về en_ids/de_ids [B, L] và mask Boolean (True = token thật).
    """
    en = [torch.tensor(r["en_ids"], dtype=torch.long) for r in records]
    de = [torch.tensor(r["de_ids"], dtype=torch.long) for r in records]

    en_padded = pad_sequence(en, batch_first=True, padding_value=PAD_ID)
    de_padded = pad_sequence(de, batch_first=True, padding_value=PAD_ID)

    return {
        "en_ids": en_padded,
        "de_ids": de_padded,
        "en_mask": en_padded.ne(PAD_ID),
        "de_mask": de_padded.ne(PAD_ID),
    }


# ----------------------------------------------------------------------
# Gom batch theo số token (giảm padding, tăng tốc Transformer)
# ----------------------------------------------------------------------
class TokenBucketSampler(Sampler):
    """
    Sinh batch sao cho (số câu x độ dài dài nhất) <= max_tokens.

    - Sắp câu theo độ dài trong từng "bucket" lớn để câu cùng batch có
      độ dài gần nhau -> ít padding.
    - shuffle=True: xáo thứ tự câu và thứ tự batch mỗi epoch (theo seed
      + epoch để tái lập được). Gọi set_epoch(epoch) đầu mỗi epoch.
    """

    def __init__(self, dataset, max_tokens=4096, shuffle=True, seed=42,
                 bucket_size_multiplier=100):
        self.dataset = dataset
        self.max_tokens = max_tokens
        self.shuffle = shuffle
        self.seed = seed
        self.bucket_size_multiplier = bucket_size_multiplier
        self.epoch = 0
        self.lengths = [dataset.num_tokens(i) for i in range(len(dataset))]

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _make_batches(self):
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.lengths)))

        if self.shuffle:
            rng.shuffle(indices)
            # Kích thước bucket ~ 100 batch trung bình
            avg_len = max(1, sum(self.lengths) // max(1, len(self.lengths)))
            bucket = max(1, self.max_tokens // avg_len)
            bucket *= self.bucket_size_multiplier
            chunks = [
                sorted(indices[i:i + bucket], key=lambda k: self.lengths[k])
                for i in range(0, len(indices), bucket)
            ]
        else:
            # Đánh giá: sắp toàn bộ theo độ dài, thứ tự xác định
            chunks = [sorted(indices, key=lambda k: self.lengths[k])]

        batches = []
        for chunk in chunks:
            batch, max_len = [], 0
            for idx in chunk:
                new_max = max(max_len, self.lengths[idx])
                if batch and new_max * (len(batch) + 1) > self.max_tokens:
                    batches.append(batch)
                    batch, new_max = [], self.lengths[idx]
                batch.append(idx)
                max_len = new_max
            if batch:
                batches.append(batch)

        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def _batches(self):
        # Lưu đệm theo epoch để len() không phải tạo lại batch mỗi lần gọi
        if getattr(self, "_cache_epoch", None) != self.epoch:
            self._cache = self._make_batches()
            self._cache_epoch = self.epoch
        return self._cache

    def __iter__(self):
        return iter(self._batches())

    def __len__(self):
        return len(self._batches())


def set_loader_epoch(loader, epoch, seed):
    """
    Đặt thứ tự dữ liệu của epoch `epoch` chỉ phụ thuộc (seed, epoch).
    Nhờ vậy khi huấn luyện tiếp từ checkpoint, các epoch sau có đúng thứ tự
    batch như khi chạy liền một mạch.
    """
    sampler = loader.batch_sampler
    if isinstance(sampler, TokenBucketSampler):
        sampler.set_epoch(epoch)
    elif loader.generator is not None:
        loader.generator.manual_seed(seed + epoch)


def make_dataloader(records, batch_size=None, max_tokens=4096, shuffle=True,
                    seed=42, max_len=None, num_workers=0):
    """
    Tạo DataLoader với collate_batch.

    - batch_size (vd. 64): batch theo SỐ CÂU, xáo ngẫu nhiên bằng
      generator có seed -> cách làm thông dụng, dễ thống nhất trong nhóm.
    - batch_size=None: batch theo SỐ TOKEN (TokenBucketSampler, max_tokens).
    """
    dataset = TranslationDataset(records, max_len=max_len)
    pin = torch.cuda.is_available()

    if batch_size is not None:
        generator = torch.Generator().manual_seed(seed)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            generator=generator if shuffle else None,
            collate_fn=collate_batch,
            num_workers=num_workers,
            pin_memory=pin,
        )

    sampler = TokenBucketSampler(
        dataset, max_tokens=max_tokens, shuffle=shuffle, seed=seed,
    )
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_batch,
        num_workers=num_workers,
        pin_memory=pin,
    )


def make_subset_indices(num_examples, fraction=None, seed=42, size=None):
    """
    Chọn ngẫu nhiên (không lặp) chỉ số của một tập con.
    Truyền `size` (số mẫu, vd. 3000) hoặc `fraction` (vd. 0.25).
    Cùng seed -> cùng tập con, nên cả 3 mô hình học trên cùng dữ liệu.
    """
    if size is None:
        if fraction is None:
            raise ValueError("Cần truyền size hoặc fraction")
        size = math.ceil(num_examples * fraction)
    if size > num_examples:
        raise ValueError(
            f"Yêu cầu {size} mẫu nhưng tập chỉ có {num_examples} mẫu"
        )
    rng = random.Random(seed)
    return sorted(rng.sample(range(num_examples), size))
