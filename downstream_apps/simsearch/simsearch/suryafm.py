"""Build a HelioSpectFormer, load pretrained weights, and optionally truncate to
any depth into the backbone."""

import torch
from workshop_infrastructure.models.helio_spectformer import HelioSpectFormer

# Mirrors workshop_infrastructure.configs.ModelConfig's backbone defaults (366M model).
DEFAULT_MODEL_CONFIG = {
    "img_size": 4096,
    "patch_size": 16,
    "in_channels": 13,
    "embed_dim": 1280,
    "depth": 10,
    "spectral_blocks": 2,
    "num_heads": 16,
    "mlp_ratio": 4.0,
    "drop_rate": 0.0,
    "window_size": 2,
    "dp_rank": 4,
    "rpe": False,
    "learned_flow": False,
    "init_weights": False,
    "checkpoint_layers": list(range(10)),
    "ensemble": None,
    "nglo": 0,
    "time_embedding": {"type": "linear", "n_queries": None, "time_dim": 2},
    "pretrained_path": None,
}


def load_suryafm(config: dict, depth: int | None = None) -> HelioSpectFormer:
    """config: ModelConfig-shaped dict, merged over DEFAULT_MODEL_CONFIG (+ optional
    pretrained_path). depth: None = full backbone, 0 = embedding only, k = first k
    blocks."""
    cfg = {**DEFAULT_MODEL_CONFIG, **config}

    model = HelioSpectFormer(
        img_size=cfg["img_size"],
        patch_size=cfg["patch_size"],
        in_chans=cfg["in_channels"],
        embed_dim=cfg["embed_dim"],
        time_embedding=cfg["time_embedding"],
        depth=cfg["depth"],
        n_spectral_blocks=cfg["spectral_blocks"],
        num_heads=cfg["num_heads"],
        mlp_ratio=cfg["mlp_ratio"],
        drop_rate=cfg["drop_rate"],
        window_size=cfg["window_size"],
        dp_rank=cfg["dp_rank"],
        rpe=cfg["rpe"],
        learned_flow=cfg["learned_flow"],
        init_weights=cfg["init_weights"],
        checkpoint_layers=cfg["checkpoint_layers"],
        ensemble=cfg["ensemble"],
        nglo=cfg["nglo"],
        finetune=True,
    )

    if cfg["pretrained_path"]:
        checkpoint_state = torch.load(
            cfg["pretrained_path"], weights_only=True, map_location="cpu"
        )
        encoder_state = {
            name: value
            for name, value in checkpoint_state.items()
            if not name.startswith("unembed.")
        }
        model.load_state_dict(encoder_state, strict=True)

    if depth is not None:
        n_spectral = len(model.backbone.blocks_spectral_gating)
        model.backbone.blocks_spectral_gating = model.backbone.blocks_spectral_gating[
            :depth
        ]
        model.backbone.blocks_attention = model.backbone.blocks_attention[
            : max(0, depth - n_spectral)
        ]
    return model
