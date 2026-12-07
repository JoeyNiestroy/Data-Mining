#!/usr/bin/env python3
"""Train an unconditional 2D diffusion model on the LIDC all-slices export.

Place lidc_diffusion_dataset.py next to this script. Requires PyTorch 2.6+,
NumPy, and Pillow for PNG previews. Checkpoints are saved at epoch boundaries.
"""

import argparse
import copy
import csv
from itertools import islice
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from lidc_diffusion_dataset import DEFAULT_DATA, SPLITS, LIDCDiffusionDataset


class TimeEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        half = width // 2
        frequencies = torch.exp(-math.log(10_000) * torch.arange(half) / (half - 1))
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.project = nn.Sequential(nn.Linear(width, 4 * width), nn.SiLU(),
                                     nn.Linear(4 * width, 4 * width))

    def forward(self, t):
        angles = t.float()[:, None] * self.frequencies
        return self.project(torch.cat((angles.sin(), angles.cos()), dim=1))


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_width):
        super().__init__()
        self.norm_in = nn.GroupNorm(8, in_channels)
        self.conv_in = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm_out = nn.GroupNorm(8, out_channels)
        self.time = nn.Sequential(nn.SiLU(), nn.Linear(time_width, 2 * out_channels))
        self.conv_out = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (nn.Identity() if in_channels == out_channels
                     else nn.Conv2d(in_channels, out_channels, 1))

    def forward(self, x, time):
        h = self.conv_in(F.silu(self.norm_in(x)))
        scale, shift = self.time(time)[:, :, None, None].chunk(2, dim=1)
        h = self.norm_out(h) * (1 + scale) + shift
        return self.skip(x) + self.conv_out(F.silu(h))


class DenoisingUNet(nn.Module):
    def __init__(self, base_channels):
        super().__init__()
        c = base_channels
        self.time = TimeEmbedding(c)
        self.input = nn.Conv2d(1, c, 3, padding=1)
        self.enc1 = ResidualBlock(c, c, 4 * c)
        self.down1 = nn.Conv2d(c, 2 * c, 4, stride=2, padding=1)
        self.enc2 = ResidualBlock(2 * c, 2 * c, 4 * c)
        self.down2 = nn.Conv2d(2 * c, 4 * c, 4, stride=2, padding=1)
        self.mid1 = ResidualBlock(4 * c, 4 * c, 4 * c)
        self.mid2 = ResidualBlock(4 * c, 4 * c, 4 * c)
        self.up2 = nn.ConvTranspose2d(4 * c, 2 * c, 4, stride=2, padding=1)
        self.dec2 = ResidualBlock(4 * c, 2 * c, 4 * c)
        self.up1 = nn.ConvTranspose2d(2 * c, c, 4, stride=2, padding=1)
        self.dec1 = ResidualBlock(2 * c, c, 4 * c)
        self.output = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(),
                                    nn.Conv2d(c, 1, 3, padding=1))

    def forward(self, x_t, t):
        time = self.time(t)
        high = self.enc1(self.input(x_t), time)
        low = self.enc2(self.down1(high), time)
        h = self.mid2(self.mid1(self.down2(low), time), time)
        h = self.dec2(torch.cat((self.up2(h), low), dim=1), time)
        h = self.dec1(torch.cat((self.up1(h), high), dim=1), time)
        return self.output(h)


@torch.no_grad()
def update_ema(ema, model, decay):
    for averaged, current in zip(ema.parameters(), model.parameters(), strict=True):
        averaged.lerp_(current, 1 - decay)


def run_epoch(model, loader, device, mixed_precision, max_batches, optimizer=None, ema=None,
              ema_decay=0.999):
    training = optimizer is not None
    model.train(training)
    squared_error = torch.zeros((), device=device)
    count = 0
    batches = islice(loader, max_batches) if max_batches else loader
    with torch.set_grad_enabled(training):
        for batch in batches:
            x_t = batch["x_t"].to(device, non_blocking=True)
            t = batch["t"].to(device, non_blocking=True)
            noise = batch["noise"].to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=mixed_precision):
                pred = model(x_t, t)
            loss = F.mse_loss(pred.float(), noise)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                update_ema(ema, model, ema_decay)
            squared_error.add_(loss.detach() * len(x_t))
            count += len(x_t)
    mse = squared_error.item() / count
    if not math.isfinite(mse):
        raise FloatingPointError("Nonfinite diffusion loss")
    return mse


@torch.inference_mode()
def ddim_sample(model, schedule, image_shape, count, sample_steps, device, seed):
    """Deterministic DDIM updates from a fixed initial Gaussian draw."""
    model.eval()
    rng = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((count, *image_shape), device=device, generator=rng)
    # Include both the final forward-noise state and the first noisy state.
    indices = np.linspace(schedule.steps - 1, 0, sample_steps).round().astype(int).tolist()
    for index, t in enumerate(indices):
        t_batch = torch.full((count,), t, dtype=torch.long, device=device)
        noise = model(x, t_batch)
        signal = float(schedule.signal_scale[t])
        noise_scale = float(schedule.noise_scale[t])
        clean = ((x - noise_scale * noise) / signal).clamp(-1, 1)
        if index == len(indices) - 1:
            return clean
        # Keep the noise prediction consistent with the clipped clean prediction.
        noise = (x - signal * clean) / noise_scale
        next_t = indices[index + 1]
        x = float(schedule.signal_scale[next_t]) * clean + float(schedule.noise_scale[next_t]) * noise


def save_preview(images, path):
    from PIL import Image

    pixels = ((images[:, 0].cpu().numpy() + 1) * 127.5).round().astype(np.uint8)
    count, height, width = pixels.shape
    columns = min(count, 4)
    rows = math.ceil(count / columns)
    grid = Image.new("L", (columns * (width + 2) - 2, rows * (height + 2) - 2), 32)
    for i, patch in enumerate(pixels):
        row, column = divmod(i, columns)
        grid.paste(Image.fromarray(patch), (column * (width + 2), row * (height + 2)))
    grid.save(path)


def save_checkpoint(path, state):
    file = NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}-", delete=False)
    temp = Path(file.name)
    try:
        with file:
            torch.save(state, file)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_history(path, history):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("epoch", "train_noise_mse", "val_noise_mse"))
        writer.writeheader()
        writer.writerows(history)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=None,
                        help="Output directory (default: DATA/diffusion_2d)")
    parser.add_argument("--epochs", type=int, default=100, help="Total epochs, including on resume")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--steps", type=int, default=1000, help="Forward diffusion timesteps")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16"), default="auto")
    parser.add_argument("--sample-steps", type=int, default=None,
                        help="DDIM steps per preview (default: min(50, forward steps))")
    parser.add_argument("--sample-count", type=int, default=8, help="Use 0 to disable PNG previews")
    parser.add_argument("--sample-every", type=int, default=5, help="Preview every N epochs")
    parser.add_argument("--max-batches", type=int, default=0,
                        help="Smoke test only: cap batches in each split (0 means no cap)")
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt in --output")
    args = parser.parse_args()

    if args.sample_steps is None:
        args.sample_steps = min(50, args.steps)
    if min(args.epochs, args.batch_size, args.sample_every) < 1:
        parser.error("epochs, batch size, and sample-every must be positive")
    if args.base_channels < 8 or args.base_channels % 8:
        parser.error("base channels must be a positive multiple of 8")
    if min(args.sample_count, args.workers, args.max_batches) < 0 or not 0 <= args.seed < 2**32:
        parser.error("sample-count, workers, and max-batches must be nonnegative and seed < 2**32")
    if not 2 <= args.sample_steps <= args.steps:
        parser.error("require 2 <= sample-steps <= steps")
    if not math.isfinite(args.lr) or args.lr <= 0 or not 0 <= args.ema_decay < 1:
        parser.error("lr must be finite and positive, and EMA decay must be in [0, 1)")
    return args


def main():
    args = parse_args()
    data = args.data.expanduser().resolve()
    out = (args.output or data / "diffusion_2d").expanduser().resolve()
    last_path, best_path = out / "last.pt", out / "best.pt"
    if args.resume and not last_path.is_file():
        raise FileNotFoundError(f"No checkpoint to resume at {last_path}")
    if not args.resume and out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out}. Use --resume or a new --output.")
    if args.sample_count:
        import PIL.Image  # Check preview dependency before starting a long run.

    wants_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    if wants_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device")
    device = torch.device("cuda" if wants_cuda else "cpu")
    supports_bf16 = wants_cuda and torch.cuda.is_bf16_supported(including_emulation=False)
    if args.precision == "bf16" and not supports_bf16:
        raise RuntimeError("bf16 requires a CUDA device with native bfloat16 support")
    mixed_precision = args.precision != "fp32" and supports_bf16
    torch.manual_seed(args.seed)

    datasets = {
        split: LIDCDiffusionDataset(data, split, args.steps, eval_seed=args.seed)
        for split in SPLITS
    }
    train = datasets["train"]
    image_shape = tuple(train.images.shape[1:])
    if any(size < 4 or size % 4 for size in image_shape[1:]):
        raise ValueError(f"The U-Net requires image height and width divisible by 4, got {image_shape}")
    shuffle_rng = torch.Generator()
    loaders = {
        split: DataLoader(dataset, batch_size=args.batch_size, shuffle=(split == "train"),
                          num_workers=args.workers, pin_memory=wants_cuda,
                          generator=shuffle_rng if split == "train" else torch.Generator().manual_seed(args.seed))
        for split, dataset in datasets.items()
    }
    model = DenoisingUNet(args.base_channels).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    config = {
        "data": str(data), "image_shape": image_shape, "schedule": "cosine",
        "steps": args.steps, "base_channels": args.base_channels, "seed": args.seed,
        "batch_size": args.batch_size, "max_batches": args.max_batches,
        "workers": args.workers, "lr": args.lr, "ema_decay": args.ema_decay,
    }
    history = []
    best_mse, best_epoch, start_epoch = math.inf, 0, 1
    best_weights = None
    if args.resume:
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        changed = [key for key, value in config.items() if state["config"].get(key) != value]
        if changed:
            raise ValueError(f"Resume settings differ: {', '.join(changed)}")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        history, best_mse, best_epoch = state["history"], state["best_mse"], state["best_epoch"]
        best_weights = state["best_weights"]
        start_epoch = state["epoch"] + 1
        if args.epochs < start_epoch - 1:
            raise ValueError("--epochs cannot be below the checkpoint epoch")
        del state

    print(f"{device} | {'bf16 autocast' if mixed_precision else 'fp32'} | "
          f"{sum(p.numel() for p in model.parameters()):,} parameters", flush=True)
    for split, dataset in datasets.items():
        print(f"{split}: {len(dataset):,} slices", flush=True)
    if args.max_batches:
        print(f"Smoke test: at most {args.max_batches} batches per split", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for epoch in range(start_epoch, args.epochs + 1):
        # Derive both shuffle/worker seeds and the zero-worker NumPy seed from the epoch.
        epoch_seed = (args.seed + epoch) % 2**32
        shuffle_rng.manual_seed(epoch_seed)
        np.random.seed(epoch_seed)
        train_mse = run_epoch(model, loaders["train"], device, mixed_precision, args.max_batches,
                              optimizer, ema, args.ema_decay)
        val_mse = run_epoch(ema, loaders["val"], device, mixed_precision, args.max_batches)
        history.append({"epoch": epoch, "train_noise_mse": train_mse, "val_noise_mse": val_mse})
        improved = val_mse < best_mse
        if improved:
            best_mse, best_epoch = val_mse, epoch
            best_weights = {name: value.detach().to("cpu", copy=True)
                            for name, value in ema.state_dict().items()}
        save_checkpoint(last_path, {
            "epoch": epoch, "config": config, "model": model.state_dict(),
            "ema": ema.state_dict(), "optimizer": optimizer.state_dict(), "history": history,
            "best_weights": best_weights, "best_mse": best_mse, "best_epoch": best_epoch,
        })
        if improved:
            save_checkpoint(best_path, {"model": best_weights, "config": config,
                                        "epoch": best_epoch, "val_noise_mse": best_mse})
        write_history(out / "history.csv", history)
        print(f"Epoch {epoch:03d} | train noise MSE {train_mse:.6f} | "
              f"val EMA noise MSE {val_mse:.6f}", flush=True)
        if args.sample_count and (epoch in (1, args.epochs) or epoch % args.sample_every == 0):
            samples = ddim_sample(ema, train.schedule, image_shape, args.sample_count,
                                  args.sample_steps, device, args.seed)
            save_preview(samples, out / f"samples_epoch_{epoch:04d}.png")

    # Re-export the best weights from the authoritative resume state, even after a retry.
    save_checkpoint(best_path, {"model": best_weights, "config": config,
                                "epoch": best_epoch, "val_noise_mse": best_mse})
    write_history(out / "history.csv", history)
    ema.load_state_dict(best_weights)
    test_mse = run_epoch(ema, loaders["test"], device, mixed_precision, args.max_batches)
    metrics = {"best_epoch": best_epoch, "val_noise_mse": best_mse,
               "test_noise_mse": test_mse, "epochs_completed": args.epochs,
               "max_batches_per_split": args.max_batches}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Best epoch {best_epoch} | held-out test noise MSE {test_mse:.6f} | {out}", flush=True)


if __name__ == "__main__":
    main()
