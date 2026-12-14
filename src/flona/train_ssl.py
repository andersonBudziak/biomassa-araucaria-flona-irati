"""Pré-treino autossupervisionado da CNN nos recortes LiDAR + RGB (sem rótulos de biomassa).

    python -m flona.train_ssl --patches C:/dev/flona_resultados/patches.npz --out C:/dev/flona_resultados/ssl

Na RTX 4050 (6 GB) use batch 64 com precisão mista (padrão quando há CUDA).
O pré-treino usa recortes de todos os blocos, mas nenhum rótulo; a avaliação de biomassa
continua deixando um bloco inteiro de fora. Use --exclude-blocks para um teste ainda mais estrito.
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .config import seed_everything
from .models.mae import MaskedAutoencoder


class PatchDataset(Dataset):
    def __init__(self, patches: np.ndarray, augment: bool = True):
        self.p, self.augment = patches, augment

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        x = torch.from_numpy(self.p[i].astype("float32"))
        if self.augment:
            x = torch.rot90(x, int(torch.randint(4, (1,))), dims=(1, 2))
            if torch.rand(1) < 0.5:
                x = torch.flip(x, dims=(2,))
        return x


def _worker_init(wid):
    np.random.seed(torch.initial_seed() % 2**32)


def train(patches: np.ndarray, out: Path, epochs=100, batch_size=64, lr=1.5e-3, weight_decay=0.05,
          mask_ratio=0.6, mask_patch=8, seed=42, workers=2, device=None):
    seed_everything(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out.mkdir(parents=True, exist_ok=True)
    model = MaskedAutoencoder(patches.shape[1], mask_patch, mask_ratio).to(device)
    dl = DataLoader(PatchDataset(patches), batch_size=batch_size, shuffle=True, drop_last=len(patches) > batch_size,
                    num_workers=workers, worker_init_fn=_worker_init, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = max(1, epochs * len(dl))
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    log = open(out / "log_treino.csv", "w", newline="")
    w = csv.writer(log)
    w.writerow(["epoca", "perda", "lr", "segundos"])
    best = float("inf")
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x in dl:
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss, _, _ = model(x)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(x)
            n += len(x)
        ep_loss = tot / max(n, 1)
        w.writerow([ep, f"{ep_loss:.5f}", f"{sched.get_last_lr()[0]:.2e}", f"{time.time() - t0:.1f}"])
        log.flush()
        print(f"época {ep:3d}  perda {ep_loss:.4f}")
        ckpt = {"model": model.state_dict(), "in_ch": patches.shape[1], "mask_patch": mask_patch,
                "mask_ratio": mask_ratio, "epoch": ep, "loss": ep_loss, "seed": seed}
        torch.save(ckpt, out / "ultimo.pt")
        if ep_loss < best:
            best = ep_loss
            torch.save(ckpt, out / "melhor.pt")
    log.close()
    return out / "melhor.pt"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--mask-ratio", type=float, default=0.6)
    ap.add_argument("--exclude-blocks", type=int, nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    d = np.load(a.patches)
    p = d["patches"]
    if a.exclude_blocks:
        p = p[~np.isin(d["blocks"], a.exclude_blocks)]
    print(f"{len(p)} recortes, {p.shape[1]} canais")
    train(p, Path(a.out), a.epochs, a.batch_size, a.lr, mask_ratio=a.mask_ratio, seed=a.seed, workers=a.workers)


if __name__ == "__main__":
    main()
