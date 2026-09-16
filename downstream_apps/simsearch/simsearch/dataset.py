"""Augmented Surya stack dataset. Subclasses HelioNetCDFDataset; returns original +
one randomly affine-augmented (rotate/flip) copy -- augmentation is always applied,
not optional, since the model needs a genuinely different `ts_aug` -- same matrix
applied to a box mask built from x0/x1/y0/y1 columns in the index CSV. Uses
cv2.warpAffine (single call, ~8x faster than np.rot90 on a 4096x4096x26 cube)."""

import random
from typing import NamedTuple

import cv2
import numpy as np
import torch
from einops import rearrange
from workshop_infrastructure.datasets.helio import HelioNetCDFDataset

_AUGMENTATION_NAMES = ("rot90", "rot180", "rot270", "hflip", "vflip")


def affine_matrix(name: str, h: int, w: int) -> np.ndarray:
    """2x3 cv2 affine matrix for one augmentation (exact np.rot90/np.flip equivalent).

    Center must be pixel-index ((w-1)/2, (h-1)/2), not (w/2, h/2) — the latter
    is half a pixel off on even-sized images and corrupts the border.
    """
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    if name in ("rot90", "rot180", "rot270"):
        angle = {"rot90": 90, "rot180": 180, "rot270": 270}[name]
        return cv2.getRotationMatrix2D((cx, cy), angle, 1.0).astype(np.float32)
    if name == "hflip":
        return np.array([[-1, 0, w - 1], [0, 1, 0]], dtype=np.float32)
    if name == "vflip":
        return np.array([[1, 0, 0], [0, -1, h - 1]], dtype=np.float32)
    raise ValueError(f"Unknown augmentation {name!r}")


class SimSearchTuple(NamedTuple):
    ts: torch.Tensor  # (C, T, H, W), original (unaugmented) input frames
    ts_aug: torch.Tensor  # (C, T, H, W), `ts` warped by one affine transform
    mask: torch.Tensor  # (H, W) bool, box mask (x0/x1/y0/y1), aligned to `ts`
    mask_aug: torch.Tensor  # (H, W) bool, same box mask warped to align with `ts_aug`
    time_delta_input: torch.Tensor  # (T,), input time offsets in hours
    augmentation: str  # name of the augmentation applied to `ts_aug` / `mask_aug`


class SimSearchDataset(HelioNetCDFDataset):
    """Args forwarded to HelioNetCDFDataset unchanged."""

    def __getitem__(self, idx: int) -> SimSearchTuple:  # ty: ignore[invalid-method-override]
        sample = super().__getitem__(idx)
        ts = sample["ts"]  # (C, T, H, W)
        c, t, h, w = ts.shape

        # Masking
        reference_timestep = self.valid_indices[idx]
        x0, x1, y0, y1 = self.index.loc[reference_timestep, ["x0", "x1", "y0", "y1"]]
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[int(y0) : int(y1), int(x0) : int(x1)] = 1

        augmentation = random.choice(_AUGMENTATION_NAMES)
        matrix = affine_matrix(augmentation, h, w)

        # cv2.warpAffine wants channels last; fold C*T into one channel-last
        # array so the whole cube warps in a single call instead of looping
        # per slice.
        ts_hwc = rearrange(ts, "c t h w -> h w (c t)")
        ts_aug_hwc = cv2.warpAffine(ts_hwc, matrix, (w, h), flags=cv2.INTER_NEAREST)
        ts_aug = rearrange(ts_aug_hwc, "h w (c t) -> c t h w", c=c, t=t)
        mask_aug = cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_NEAREST)

        return SimSearchTuple(
            ts=torch.from_numpy(np.ascontiguousarray(ts)).float(),
            ts_aug=torch.from_numpy(np.ascontiguousarray(ts_aug)).float(),
            mask=torch.from_numpy(mask).bool(),
            mask_aug=torch.from_numpy(mask_aug).bool(),
            time_delta_input=torch.from_numpy(sample["time_delta_input"]).float(),
            augmentation=augmentation,
        )
