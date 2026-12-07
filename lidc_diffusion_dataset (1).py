#!/usr/bin/env python3
"""Read the LIDC all-slices export as a 2D DDPM noise-prediction dataset.

Inputs: nodule_images.npy (N, 1, H, W) in [0, 1] and nodule_metadata.csv.
Each item contains x0, x_t, t, noise, and image_index. NumPy arrays and scalars
are converted to tensors by the default PyTorch DataLoader collator.

Smoke check:
    python lidc_diffusion_dataset.py --data /path/to/lidc_all_slices

Training:
    dataset = LIDCDiffusionDataset(data_dir, split="train")
    loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=4)
    for batch in loader:
        x_t = batch["x_t"].to(device)
        t = batch["t"].to(device)
        noise = batch["noise"].to(device)
        loss = torch.nn.functional.mse_loss(model(x_t, t), noise)

Use the same number of timesteps and schedule in training and reverse sampling.
"""

import argparse
import csv
from pathlib import Path

import numpy as np


SPLITS = ("train", "val", "test")
DEFAULT_DATA = Path("/sfs/weka/scratch/nyr5zq/data_mining/lidc_all_slices")


class CosineSchedule:
    """Cosine DDPM schedule with zero-based indices for the noisy states."""

    def __init__(self, steps: int = 1000):
        if steps < 2:
            raise ValueError("steps must be at least 2")
        self.steps = steps
        offset = 0.008
        grid = np.linspace(0.0, 1.0, steps + 1)
        target = np.cos((grid + offset) / (1 + offset) * np.pi / 2) ** 2
        self.betas = np.minimum(1 - target[1:] / target[:-1], 0.999)
        self.alpha_bar = np.cumprod(1 - self.betas)
        self.signal_scale = np.sqrt(self.alpha_bar).astype(np.float32)
        self.noise_scale = np.sqrt(1 - self.alpha_bar).astype(np.float32)

    def add_noise(self, x0: np.ndarray, t: int, noise: np.ndarray) -> np.ndarray:
        if not 0 <= t < self.steps:
            raise ValueError(f"t must be in [0, {self.steps - 1}]")
        return self.signal_scale[t] * x0 + self.noise_scale[t] * noise


def read_split_indices(path: Path, image_count: int) -> dict[str, np.ndarray]:
    """Validate image alignment and patient assignments before selecting a split."""
    rows_by_split = {split: [] for split in SPLITS}
    split_by_patient = {}
    seen = set()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"image_index", "patient_id", "split"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            try:
                image_index = int(row["image_index"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid image_index on CSV line {reader.line_num}") from exc
            if not 0 <= image_index < image_count or image_index in seen:
                raise ValueError(f"Duplicate or out-of-range image_index: {image_index}")
            seen.add(image_index)
            split = row["split"]
            patient = (row["patient_id"] or "").strip()
            if split not in rows_by_split or not patient:
                raise ValueError(f"Invalid patient or split on CSV line {reader.line_num}")
            if split_by_patient.setdefault(patient, split) != split:
                raise ValueError(f"Patient {patient} appears in more than one split")
            rows_by_split[split].append(image_index)
    if len(seen) != image_count:
        raise ValueError(f"Expected {image_count} indexed images, found {len(seen)} metadata rows")
    return {
        split: np.asarray(sorted(indices), dtype=np.int64)
        for split, indices in rows_by_split.items()
    }


class LIDCDiffusionDataset:
    """Memory-mapped slices with fresh training noise and repeatable eval noise.

    Dataset indices are split-local. image_index identifies the original row of
    nodule_images.npy and can be joined to its original CSV metadata.
    """

    def __init__(
        self,
        data_dir: str | Path = DEFAULT_DATA,
        split: str = "train",
        steps: int = 1000,
        eval_seed: int = 42,
    ):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        if eval_seed < 0:
            raise ValueError("eval_seed must be nonnegative")
        root = Path(data_dir).expanduser().resolve()
        self.image_path = root / "nodule_images.npy"
        self.images = np.load(self.image_path, mmap_mode="r", allow_pickle=False)
        shape = self.images.shape
        if len(shape) != 4 or shape[1] != 1 or min(shape) <= 0:
            raise ValueError(f"Expected images of shape (N, 1, H, W), got {shape}")
        if self.images.dtype.kind != "f":
            raise ValueError(f"Expected floating-point images in [0, 1], got {self.images.dtype}")
        self.indices = read_split_indices(root / "nodule_metadata.csv", shape[0])[split]
        if not len(self.indices):
            raise ValueError(f"The {split} split is empty")
        self.split = split
        self.eval_seed = eval_seed
        self.schedule = CosineSchedule(steps)

    def __getstate__(self):
        state = self.__dict__.copy()
        # Workers started with spawn reopen the array instead of pickling its pixels.
        state["images"] = None
        return state

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, np.ndarray | np.int64]:
        if self.images is None:
            self.images = np.load(self.image_path, mmap_mode="r", allow_pickle=False)
        image_index = self.indices[index]
        x0 = np.array(self.images[image_index], dtype=np.float32, copy=True)
        if not np.isfinite(x0).all() or x0.min() < 0 or x0.max() > 1:
            raise ValueError(f"Image {image_index} must contain finite values in [0, 1]")
        x0 *= 2
        x0 -= 1

        if self.split == "train":
            # PyTorch's DataLoader seeds this NumPy RNG separately in each worker.
            t = np.int64(np.random.randint(self.schedule.steps))
            noise = np.random.standard_normal(x0.shape).astype(np.float32)
        else:
            rng = np.random.default_rng([self.eval_seed, int(image_index)])
            t = rng.integers(self.schedule.steps, dtype=np.int64)
            noise = rng.standard_normal(x0.shape, dtype=np.float32)
        return {
            "x0": x0,
            "x_t": self.schedule.add_noise(x0, t, noise),
            "t": t,
            "noise": noise,
            "image_index": image_index,
        }


def main():
    parser = argparse.ArgumentParser(description="Smoke-check the LIDC DDPM dataset.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    np.random.seed(args.seed)

    for split in SPLITS:
        ds = LIDCDiffusionDataset(args.data, split, args.steps, eval_seed=args.seed)
        sample = ds[0]
        print(
            f"{split}: {len(ds):,} slices | sample shape {sample['x0'].shape} | "
            f"image_index={sample['image_index']} | t={sample['t']} | "
            f"noise std={sample['noise'].std():.3f}"
        )
    schedule = ds.schedule
    print(f"alpha_bar: first={schedule.alpha_bar[0]:.6f}, last={schedule.alpha_bar[-1]:.3g}")


if __name__ == "__main__":
    main()
