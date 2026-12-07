#!/usr/bin/env python3
"""Train a configurable convolutional VAE on pre-extracted LIDC 64x64 patches.

Uses nodule_images.npy and nodule_metadata.csv from the extraction pipeline.
Preserves patient-level splits; evaluation uses posterior means (deterministic).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class VAE(nn.Module):
    def __init__(self, latent_dim=32, base_channels=32, extra_conv=True):
        super().__init__()
        widths = [base_channels * (2 ** i) for i in range(4)]
        enc = []
        input_ch = 1
        for width in widths:
            enc += [nn.Conv2d(input_ch, width, 4, stride=2, padding=1), nn.ReLU(inplace=True)]
            if extra_conv:
                enc += [nn.Conv2d(width, width, 3, padding=1), nn.ReLU(inplace=True)]
            input_ch = width
        self.encoder = nn.Sequential(*enc, nn.Flatten())
        flat = widths[-1] * 4 * 4
        self.mu = nn.Linear(flat, latent_dim)
        self.logvar = nn.Linear(flat, latent_dim)
        self.from_z = nn.Linear(latent_dim, flat)
        dec = [nn.Unflatten(1, (widths[-1], 4, 4))]
        current = widths[-1]
        for next_width in reversed(widths[:-1]):
            if extra_conv:
                dec += [nn.Conv2d(current, current, 3, padding=1), nn.ReLU(inplace=True)]
            dec += [nn.ConvTranspose2d(current, next_width, 4, 2, 1), nn.ReLU(inplace=True)]
            current = next_width
        if extra_conv:
            dec += [nn.Conv2d(current, current, 3, padding=1), nn.ReLU(inplace=True)]
        dec += [nn.ConvTranspose2d(current, 1, 4, 2, 1), nn.Sigmoid()]
        self.decoder = nn.Sequential(*dec)

    def encode(self, x):
        h = self.encoder(x)
        return self.mu(h), self.logvar(h)

    def decode(self, z):
        return self.decoder(self.from_z(z))

    def forward(self, x):
        mu, logvar = self.encode(x)
        if self.training:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        else:
            z = mu
        return self.decode(z), mu, logvar


def loss_parts(pred, x, mu, logvar, beta):
    mse = (pred - x).square().mean()
    kl = (-0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(dim=1)).mean()
    return mse + beta * kl, mse, kl


def evaluate(model, loader, device, beta):
    model.eval()
    sums = np.zeros(4, dtype=np.float64)
    count = 0
    with torch.no_grad():
        for (x,) in loader:
            x = x.to(device)
            pred, mu, logvar = model(x)
            total, mse, kl = loss_parts(pred, x, mu, logvar, beta)
            sums += len(x) * np.array([total.item(), mse.item(), kl.item(), (pred-x).abs().mean().item()])
            count += len(x)
    return sums / count


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, default=Path('/sfs/weka/scratch/nyr5zq/data_mining/lidc_processed'))
    ap.add_argument('--output', type=Path, default=None)
    ap.add_argument('--latent-dim', type=int, default=32)
    ap.add_argument('--base-channels', type=int, default=32, help='Channels in first encoder layer (32 or 64 recommended)')
    ap.add_argument('--no-extra-conv', action='store_true', help='Remove second convolution in each resolution block')
    ap.add_argument('--beta', type=float, default=0.0001)
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=0.0003)
    ap.add_argument('--patience', type=int, default=20)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    name = f'vae_large_c{args.base_channels}_d{args.latent_dim}_b{args.beta:g}'
    out = args.output or (args.data / name)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device, flush=True)

    images = np.load(args.data / 'nodule_images.npy', mmap_mode='r')
    meta = pd.read_csv(args.data / 'nodule_metadata.csv')
    if images.ndim != 4 or images.shape[1:] != (1, 64, 64):
        raise ValueError(f'Expected images shape (N,1,64,64), got {images.shape}')
    needed = {'image_index', 'patient_id', 'split'}
    if not needed.issubset(meta.columns) or len(meta) != len(images):
        raise ValueError(f'Metadata must have one row per image and columns {needed}')
    if meta.image_index.duplicated().any() or set(meta.image_index) != set(range(len(images))):
        raise ValueError('image_index must cover 0..N-1 uniquely')
    if (meta.groupby('patient_id')['split'].nunique() > 1).any():
        raise ValueError('Patient leakage across splits')

    loaders, split_rows = {}, {}
    for split in ('train', 'val', 'test'):
        rows = meta.loc[meta.split == split].sort_values('image_index').copy()
        if rows.empty:
            raise ValueError(f'Empty {split} split')
        x = torch.tensor(np.asarray(images[rows.image_index.to_numpy()]), dtype=torch.float32)
        loaders[split] = DataLoader(TensorDataset(x), batch_size=args.batch_size,
                                    shuffle=(split == 'train'), num_workers=0)
        split_rows[split] = rows.reset_index(drop=True)
        print(f'{split}: {len(rows)} nodules, {rows.patient_id.nunique()} patients', flush=True)

    model = VAE(args.latent_dim, args.base_channels, not args.no_extra_conv).to(device)
    print(f'Parameters: {sum(p.numel() for p in model.parameters()):,}', flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_val, best_epoch, stale, history = float('inf'), 0, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for (x,) in loaders['train']:
            x = x.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred, mu, logvar = model(x)
            total, _, _ = loss_parts(pred, x, mu, logvar, args.beta)
            total.backward()
            optimizer.step()
        train = evaluate(model, loaders['train'], device, args.beta)
        val = evaluate(model, loaders['val'], device, args.beta)
        history.append({'epoch': epoch, 'train_loss': train[0], 'train_mse': train[1],
                        'train_kl': train[2], 'val_loss': val[0], 'val_mse': val[1],
                        'val_kl': val[2], 'val_mae': val[3]})
        print(f'Epoch {epoch:03d} | train MSE {train[1]:.5f} | val MSE {val[1]:.5f} '
              f'| val KL {val[2]:.3f} | val loss {val[0]:.5f}', flush=True)
        if val[0] < best_val - 1e-6:
            best_val, best_epoch, stale = val[0], epoch, 0
            torch.save({'model': model.state_dict(), 'latent_dim': args.latent_dim,
                        'base_channels': args.base_channels, 'extra_conv': not args.no_extra_conv,
                        'beta': args.beta, 'epoch': epoch}, out / 'best_vae.pt')
        else:
            stale += 1
            if stale >= args.patience:
                print('Early stopping', flush=True)
                break

    pd.DataFrame(history).to_csv(out / 'history.csv', index=False)
    # Compatible with PyTorch 2.3+; checkpoint contains only tensors and simple values.
    ckpt = torch.load(out / 'best_vae.pt', map_location=device, weights_only=True)
    model.load_state_dict(ckpt['model'])
    test = evaluate(model, loaders['test'], device, args.beta)
    metrics = {'best_epoch': best_epoch, 'latent_dim': args.latent_dim,
               'base_channels': args.base_channels, 'extra_conv': not args.no_extra_conv,
               'parameters': sum(p.numel() for p in model.parameters()), 'beta': args.beta,
               'test_mse': float(test[1]), 'test_mae': float(test[3]),
               'test_kl': float(test[2]), 'test_total_loss': float(test[0]),
               'images': len(images), 'seed': args.seed}
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print('Test metrics:', json.dumps(metrics, indent=2), flush=True)

    hist = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hist.epoch, hist.train_mse, label='Train MSE')
    ax.plot(hist.epoch, hist.val_mse, label='Validation MSE')
    ax.set(xlabel='Epoch', ylabel='Reconstruction MSE', title='VAE training curves')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'training_curves.png', dpi=160)
    plt.close(fig)

    # Export embeddings from ALL splits, enabling train-only downstream probes.
    all_latents = []
    model.eval()
    test_x, test_rec = None, None
    with torch.no_grad():
        for split in ('train', 'val', 'test'):
            rows = split_rows[split]
            latent_chunks, rec_chunks = [], []
            indices = rows.image_index.to_numpy()
            for start in range(0, len(rows), args.batch_size):
                x = torch.tensor(np.asarray(images[indices[start:start+args.batch_size]]).copy(),
                                 dtype=torch.float32, device=device)
                mu, _ = model.encode(x)
                latent_chunks.append(mu.cpu().numpy())
                if split == 'test' and start < 8:
                    rec_chunks.append(model.decode(mu).cpu().numpy())
            z = np.concatenate(latent_chunks)
            table = rows.copy()
            for j in range(args.latent_dim):
                table[f'z{j}'] = z[:, j]
            all_latents.append(table)
            if split == 'test':
                n = min(8, len(rows))
                test_x = np.asarray(images[indices[:n]]).copy()
                test_rec = np.concatenate(rec_chunks)[:n]
    latents = pd.concat(all_latents, ignore_index=True)
    latents.to_csv(out / 'all_latents.csv', index=False)
    latents.loc[latents.split == 'test'].to_csv(out / 'test_latents.csv', index=False)

    n = len(test_x)
    fig, axes = plt.subplots(2, n, figsize=(2 * n, 4), squeeze=False)
    for j in range(n):
        axes[0, j].imshow(test_x[j, 0], cmap='gray', vmin=0, vmax=1)
        axes[1, j].imshow(test_rec[j, 0], cmap='gray', vmin=0, vmax=1)
        axes[0, j].axis('off')
        axes[1, j].axis('off')
    axes[0, 0].set_title('Original', loc='left')
    axes[1, 0].set_title('Reconstruction', loc='left')
    fig.tight_layout()
    fig.savefig(out / 'reconstructions.png', dpi=160)
    plt.close(fig)
    print('Saved outputs to:', out, flush=True)


if __name__ == '__main__':
    main()
