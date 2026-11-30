import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src.data_loader import create_dataloaders
except ModuleNotFoundError:
    from data_loader import create_dataloaders


FEATURE_DIR = PROJECT_ROOT / "data" / "features"

train_loader, val_loader, test_loader = create_dataloaders(
    feature_dir=FEATURE_DIR,
    batch_size=32,
    max_train_samples=1000,
    max_val_samples=200,
    max_test_samples=200
)

src_batch, tgt_batch, src_lengths = next(iter(train_loader))

print("Train batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Test batches:", len(test_loader) if test_loader else 0)

print("\nSource shape:", src_batch.shape)
print("Target shape:", tgt_batch.shape)
print("Source lengths shape:", src_lengths.shape)

print("\nSource dtype:", src_batch.dtype)
print("Target dtype:", tgt_batch.dtype)

print("\nPAD count source:", (src_batch == 0).sum().item())
print("PAD count target:", (tgt_batch == 0).sum().item())

assert src_batch.ndim == 2
assert tgt_batch.ndim == 2
assert src_lengths.ndim == 1
assert src_batch.size(0) == tgt_batch.size(0)
assert src_batch.size(0) == src_lengths.size(0)

print("\nDataLoader test passed!")
