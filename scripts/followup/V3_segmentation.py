"""V3 segmentation pilot on the existing tumor masks.

EXPLORATORY (v3).  The design is ``V3_DESIGN.md``.  This is a small 2-D U-Net
trained on original 128x128 images with patient-disjoint folds (repeat 0 of the
frozen E4 folds), then applied to M0/M1/M2*/wavelet reconstructions at R = 4,
25 dB.

Go/no-go gate (fixed here before the run, as the design asks):

    Go  if mean held-out Dice on original images >= 0.60, the fold range is
        <= 0.15, and every fold is >= 0.45.
    No-go otherwise; then ROI-NMSE remains the fine-detail proxy and the paper
    states that the segmentation pilot was underpowered.

The gate is about the *segmenter*, not about the reconstruction.  A no-go means
the reconstructed-image Dice ordering would not be interpretable.

Stages
------
``pilot``  train the five folds and evaluate original images; writes
           ``V3_segmentation_pilot.json`` and per-slice pilot predictions.
``apply``  load the fold checkpoints and score M0/M1/M2*/wavelet; writes
           ``V3_segmentation.csv`` and ``V3_segmentation_summary.json``.
``all``    both, aborting before ``apply`` if the gate fails.

Outputs are under ``results/followup/`` with the ``V3_`` prefix.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from src import common, metrics, recon
from src import mri_ops as mo
from src import wavelet as wv
from scripts.followup.e4_pipeline import patient_disjoint_folds
from scripts.followup.V3_recon import HIGH_R, _settings, load_v3_params, m1_params_for

OUT = config.RESULTS_DIR / "followup"
MODEL_DIR = OUT / "seg_models"
R_SEG = 4
SNR_SEG = config.SNR_PRIMARY
EPOCHS = 20
BATCH = 8
LR = 1e-3
GATE_DICE = 0.60
GATE_RANGE = 0.15
GATE_FLOOR = 0.45
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, base=8):
        super().__init__()
        self.e1 = ConvBlock(1, base)
        self.e2 = ConvBlock(base, base * 2)
        self.e3 = ConvBlock(base * 2, base * 4)
        self.bott = ConvBlock(base * 4, base * 8)
        self.u3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.d3 = ConvBlock(base * 8, base * 4)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.d2 = ConvBlock(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.d1 = ConvBlock(base * 2, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        b = self.bott(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(b), e3], dim=1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], dim=1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], dim=1))
        return self.out(d1)


def dice_np(pred: np.ndarray, true: np.ndarray) -> float:
    p, t = pred.astype(bool), true.astype(bool)
    denom = p.sum() + t.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * (p & t).sum() / denom)


def surface(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(bool)
    if not m.any():
        return m
    er = ndimage.binary_erosion(m, iterations=1)
    return m & ~er


def hd95_np(pred: np.ndarray, true: np.ndarray) -> float:
    p, t = surface(pred), surface(true)
    if not p.any() and not t.any():
        return 0.0
    if not p.any() or not t.any():
        return float(np.sqrt(2.0) * pred.shape[0])
    dp = ndimage.distance_transform_edt(~p)
    dt = ndimage.distance_transform_edt(~t)
    d = np.concatenate([dp[t].ravel(), dt[p].ravel()])
    return float(np.percentile(d, 95))


def augment(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if torch.rand(1).item() < 0.5:
        x, y = torch.flip(x, [-1]), torch.flip(y, [-1])
    if torch.rand(1).item() < 0.5:
        x, y = torch.flip(x, [-2]), torch.flip(y, [-2])
    k = int(torch.randint(0, 4, (1,)).item())
    if k:
        x, y = torch.rot90(x, k, [-2, -1]), torch.rot90(y, k, [-2, -1])
    return x, y


def train_fold(fold: int, tr_idx: np.ndarray, imgs: np.ndarray, masks: np.ndarray) -> dict:
    torch.manual_seed(config.GLOBAL_SEED + fold)
    np.random.seed(config.GLOBAL_SEED + fold)
    model = UNet().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    xtr = torch.from_numpy(imgs[tr_idx]).float().unsqueeze(1)
    ytr = torch.from_numpy(masks[tr_idx]).float().unsqueeze(1)
    pos_weight = torch.tensor([max((ytr.numel() - ytr.sum()).item() / max(ytr.sum().item(), 1.0) * 0.25, 1.0)])
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(DEVICE))
    n = len(tr_idx)
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for s in range(0, n, BATCH):
            idx = perm[s : s + BATCH]
            xb, yb = augment(xtr[idx], ytr[idx])
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = model(xb)
            loss = bce(logits, yb)
            prob = torch.sigmoid(logits)
            inter = (prob * yb).sum()
            dice_loss = 1.0 - (2.0 * inter + 1.0) / (prob.sum() + yb.sum() + 1.0)
            loss = loss + dice_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
        if ep == 0 or (ep + 1) % 10 == 0:
            print(f"  fold {fold} epoch {ep + 1}/{EPOCHS} loss {tot / n:.4f}", flush=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_DIR / f"fold{fold}.pt")
    return dict(fold=fold, epochs=EPOCHS, final_loss=tot / n)


@torch.no_grad()
def predict(model: nn.Module, imgs: np.ndarray) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(imgs), 16):
        xb = torch.from_numpy(imgs[s : s + 16]).float().unsqueeze(1).to(DEVICE)
        out.append(torch.sigmoid(model(xb)).cpu().numpy()[:, 0])
    return np.concatenate(out, axis=0)


def load_models(folds):
    models = []
    for fo in folds:
        m = UNet().to(DEVICE)
        m.load_state_dict(torch.load(MODEL_DIR / f"fold{fo['fold']}.pt", map_location=DEVICE))
        m.eval()
        models.append(m)
    return models


def recon_condition(method: str, img: np.ndarray, i: int, m2params: dict, lam_wave: float, k_m2: int) -> np.ndarray:
    x = img[i]
    if method == "original":
        return x
    M, yv = mo.simulate(x, R_SEG, SNR_SEG, i)
    if method == "M0":
        return recon.zero_filled(yv, M)
    if method == "M1":
        p = m1_params_for(R_SEG, SNR_SEG)
        xh, _ = common.reconstruct(x, i, "M1", R_SEG, SNR_SEG, p, tag="V3_seg")
        return xh
    if method == "M2":
        xh, _ = common.reconstruct(
            x, i, "M2", R_SEG, SNR_SEG, m2params, settings=_settings(k_m2),
            use_cache=True, tag="V3_seg",
        )
        return xh
    if method == "WAVELET":
        xh, _ = wv.fista(yv, M, lam_wave, outer=400, rtol=1e-6)
        return xh
    raise ValueError(method)


def evaluate(method: str, pool, img, msk, models, folds, m2params, lam_wave, k_m2):
    rows = []
    for fo, model in zip(folds, models):
        te = np.array(fo["test"])
        imgs = np.stack([recon_condition(method, img, pool[j], m2params, lam_wave, k_m2) for j in te])
        prob = predict(model, imgs)
        for j, pr, g in zip(te, prob, msk[np.array(pool)[te]]):
            pred = pr > 0.5
            rows.append(
                dict(
                    slice_index=int(pool[j]),
                    fold=int(fo["fold"]),
                    method=method,
                    dice=dice_np(pred, g > 0.5),
                    hd95=hd95_np(pred, g > 0.5),
                )
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pilot", "apply", "all"], required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    df, img, msk, splits = common.load_all()
    pool = list(splits["clf_pool"]["slice_index"])
    sub = df.set_index("index").loc[pool]
    y = sub.y.to_numpy().astype(int)
    groups = sub.pid.astype(str).to_numpy()
    folds = [f for f in patient_disjoint_folds() if f["repeat"] == 0]
    folds = sorted(folds, key=lambda f: f["fold"])
    pool_arr = np.array(pool)
    masks = (msk[pool_arr] > 0.5).astype(np.float32)
    imgs = img[pool_arr].astype(np.float32)

    t0 = time.time()
    pilot_path = OUT / "V3_segmentation_pilot.json"
    if a.stage in ("pilot", "all"):
        print(f"segmentation pilot: {len(folds)} folds, {len(pool)} slices, device={DEVICE}", flush=True)
        train = [train_fold(fo["fold"], np.array(fo["train"]), imgs, masks) for fo in folds]
        models = load_models(folds)
        rows = evaluate("original", pool, img, msk, models, folds, None, None, None)
        d = pd.DataFrame(rows)
        by_fold = d.groupby("fold").dice.mean()
        gate = dict(
            mean_dice=float(d.dice.mean()),
            dice_sd=float(d.dice.std(ddof=1)),
            fold_min=float(by_fold.min()),
            fold_max=float(by_fold.max()),
            fold_range=float(by_fold.max() - by_fold.min()),
            mean_hd95=float(d.hd95.mean()),
            gate_dice=GATE_DICE,
            gate_range=GATE_RANGE,
            gate_floor=GATE_FLOOR,
        )
        gate["passed"] = bool(
            gate["mean_dice"] >= GATE_DICE
            and gate["fold_range"] <= GATE_RANGE
            and gate["fold_min"] >= GATE_FLOOR
        )
        d.to_csv(OUT / "V3_segmentation_pilot.csv", index=False)
        common.write_json(pilot_path, dict(status="exploratory (v3 design committed before run)", train=train, gate=gate, folds=by_fold.to_dict()))
        print(json.dumps(gate, indent=2), flush=True)
        print(f"pilot done in {time.time() - t0:.1f}s", flush=True)

    if a.stage == "apply":
        gate = json.loads(pilot_path.read_text())["gate"]
        if not gate["passed"]:
            raise SystemExit("segmentation gate failed; apply stage refused (see V3_segmentation_pilot.json)")

    if a.stage in ("apply", "all"):
        gate = json.loads(pilot_path.read_text())["gate"]
        if not gate["passed"]:
            print("gate failed; skipping apply", flush=True)
            return
        models = load_models(folds)
        m2 = load_v3_params()[(R_SEG, SNR_SEG)]
        sel = pd.read_csv(OUT / "V3_m2star_selection.csv")
        sub = sel[(sel.R == R_SEG) & (sel.snr == SNR_SEG) & sel.selected]
        k_m2 = int(sub.K.iloc[0])
        lam_wave = float(json.loads((OUT / "V3_wavelet_summary.json").read_text())["best"][f"R{R_SEG}_SNR{int(SNR_SEG)}"]["lam"])
        rows = []
        for method in ("original", "M0", "M1", "M2", "WAVELET"):
            print(f"segmentation apply: {method}", flush=True)
            rows.extend(evaluate(method, pool, img, msk, models, folds, m2, lam_wave, k_m2))
        d = pd.DataFrame(rows)
        d.to_csv(OUT / "V3_segmentation.csv", index=False)
        summary = (
            d.groupby("method", as_index=False)
            .agg(n=("slice_index", "count"), dice_mean=("dice", "mean"), dice_sd=("dice", "std"),
                 hd95_mean=("hd95", "mean"), hd95_sd=("hd95", "std"))
            .to_dict("records")
        )
        common.write_json(
            OUT / "V3_segmentation_summary.json",
            dict(
                status="exploratory (v3 design committed before run)",
                design="V3_DESIGN.md",
                R=R_SEG,
                snr=SNR_SEG,
                m2_k=k_m2,
                wavelet_lam=lam_wave,
                gate=gate,
                summary=summary,
                note="Dice is computed on the native 128x128 grid; HD95 is in pixels.",
            ),
        )
        print(pd.DataFrame(summary).to_string(index=False), flush=True)
        print(f"apply done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
