"""SimSearchBaseline: runs a given Surya model on both the original and augmented
views from SimSearchDataset, for similarity-search / contrastive-style training.

Each view's box mask (pixel resolution, from SimSearchDataset) is average-pooled
down to the model's 16x16-patch token grid and thresholded, then used to
masked-mean-pool that view's per-token output into a single embedding.
"""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


class SimSearchOutput(NamedTuple):
    out: torch.Tensor  # (B, D), masked-mean-pooled embedding for batch.ts
    out_aug: torch.Tensor  # (B, D), masked-mean-pooled embedding for batch.ts_aug
    num_patches: torch.Tensor  # (B,), count of mask-token-grid patches used for `out`
    num_patches_aug: torch.Tensor  # (B,), same, for `out_aug`


def mask_to_patch_tokens(mask: torch.Tensor, patch_size: int) -> torch.Tensor:
    """(B, H, W) bool -> (B, N) bool token mask, N = (H/patch_size)*(W/patch_size).

    A token counts as "in" if >=50% of its patch's pixels are in the mask.
    """
    mask = rearrange(mask.float(), "b h w -> b 1 h w")
    pooled = F.avg_pool2d(mask, kernel_size=patch_size, stride=patch_size)
    return rearrange(pooled >= 0.5, "b 1 h w -> b (h w)")


def masked_token_mean(tokens: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
    """(B, N, D) tokens, (B, N) bool mask -> (B, D) mean over masked-in tokens."""
    weights = rearrange(token_mask.float(), "b n -> b n 1")
    counts = weights.sum(dim=1).clamp(min=1)  # (B, 1)
    return (tokens * weights).sum(dim=1) / counts


class SimSearchBaseline(nn.Module):
    """Wraps a pre-built Surya model (e.g. HelioSpectFormer); does not construct or
    load one itself. Forward runs the model once on `ts` and once on `ts_aug`, then
    masked-mean-pools each output over that view's box-mask token grid."""

    def __init__(self, model: nn.Module, patch_size: int = 16):
        super().__init__()
        self.model = model
        self.patch_size = patch_size

    def forward(self, batch) -> SimSearchOutput:
        # N = (H/patch_size)*(W/patch_size)
        tokens = self.model(  # (B, N, D)
            {"ts": batch.ts, "time_delta_input": batch.time_delta_input}
        )
        tokens_aug = self.model(  # (B, N, D)
            {"ts": batch.ts_aug, "time_delta_input": batch.time_delta_input}
        )

        mask_tokens = mask_to_patch_tokens(batch.mask, self.patch_size)  # (B, N)
        mask_tokens_aug = mask_to_patch_tokens(batch.mask_aug, self.patch_size)  # (B, N

        out = masked_token_mean(tokens, mask_tokens)  # (B, D)
        out_aug = masked_token_mean(tokens_aug, mask_tokens_aug)  # (B, D)
        return SimSearchOutput(
            out=out,
            out_aug=out_aug,
            num_patches=mask_tokens.sum(dim=1),  # (B,)
            num_patches_aug=mask_tokens_aug.sum(dim=1),  # (B,)
        )


class SimSiamOutput(NamedTuple):
    p: torch.Tensor  # (B, D), predictor output for `out`
    p_aug: torch.Tensor  # (B, D), predictor output for `out_aug`
    z: torch.Tensor  # (B, D), stop-gradient target = out.detach()
    z_aug: torch.Tensor  # (B, D), stop-gradient target = out_aug.detach()


class SimSiamProjectionHead(nn.Module):
    """3-layer projection MLP f_proj(y) -> z, as in SimSiam (Chen & He, 2020)."""

    def __init__(self, dim: int, hidden_dim: int | None = None):
        super().__init__()
        hidden_dim = hidden_dim or dim
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, dim, bias=False),
            nn.BatchNorm1d(dim),
        )

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        return self.net(y)


class SimSiamHead(nn.Module):
    """2-layer prediction MLP h(z) -> p, as in SimSiam (Chen & He, 2020)."""

    def __init__(self, dim: int, hidden_dim: int | None = None):
        super().__init__()
        hidden_dim = hidden_dim or dim
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, dim),  # no BN after this one, so bias stays
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class SimSiamModel(nn.Module):
    """SimSiam-style self-supervised heads on top of a (frozen) SimSearchBaseline.

    encoder (frozen Surya backbone, via `baseline`) -> projection head -> prediction
    head, following Chen & He 2020. Only the projection/prediction heads are
    trainable. `z`/`z_aug` are the PROJECTION head's detached outputs (the
    stop-gradient targets) -- not the raw encoder embeddings. The SimSiam loss
    (not implemented here) pairs each `p` with the OTHER view's detached `z`,
    e.g. 0.5 * (-cos_sim(p, z_aug) - cos_sim(p_aug, z)).mean().
    """

    def __init__(
        self, baseline: nn.Module, embed_dim: int = 1280, hidden_dim: int | None = None
    ):
        super().__init__()
        self.baseline = baseline
        self.projector = SimSiamProjectionHead(embed_dim, hidden_dim)
        self.predictor = SimSiamHead(embed_dim, hidden_dim)

    def forward(self, batch) -> SimSiamOutput:
        output = self.baseline(batch)  # SimSearchOutput
        z = self.projector(output.out)
        z_aug = self.projector(output.out_aug)
        return SimSiamOutput(
            p=self.predictor(z),
            p_aug=self.predictor(z_aug),
            z=z.detach(),
            z_aug=z_aug.detach(),
        )
