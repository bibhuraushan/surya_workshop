"""SimSiam baseline (simple, first pass): frozen Surya encoder + randomly
initialized SimSiam projection/prediction heads, run via Lightning's predict path
(Trainer.predict + predict_step) -- no training yet, this is a sanity/shape check.
Lightning's predict loop already runs under no_grad/inference_mode and never
touches an optimizer; `requires_grad_(False)` on the encoder's params and the
`@torch.no_grad()` on predict_step are an explicit belt-and-suspenders guarantee
that nothing here updates the (frozen) encoder. The heads are untrained, so the
reported SimSiam loss is only a wiring check, not a meaningful number yet.
"""

from pathlib import Path

import lightning as L
import torch
import torch.nn.functional as F
import wandb
from simsearch import SimSearchBaseline, SimSearchDataset, SimSiamModel, load_suryafm
from torch.utils.data import DataLoader
from workshop_infrastructure.utils import build_scalers

wandb.init(project="simsearch-surya-baseline")


class SimSiamLightning(L.LightningModule):
    """Predict-only wrapper around SimSiamModel. No training_step,
    validation_step, or configure_optimizers -- this module is never fit()."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, batch):
        return self.model(batch)

    @torch.no_grad()
    def predict_step(self, batch, batch_idx):
        output = self(batch)  # SimSiamOutput: p, p_aug, z, z_aug

        loss = 0.5 * (
            -F.cosine_similarity(output.p, output.z_aug, dim=-1).mean()
            - F.cosine_similarity(output.p_aug, output.z, dim=-1).mean()
        )
        return {"simsiam_loss": loss.item()}


# --- Dataset ---
datapath = Path("/Volumes/SwRI_SSD/research/ml_models/suryaworkshop/")

scalers = build_scalers(info=str(datapath / "assets" / "scalers.yaml"))

CHANNELS = [
    "aia94",
    "aia131",
    "aia171",
    "aia193",
    "aia211",
    "aia304",
    "aia335",
    "aia1600",
    "hmi_m",
    "hmi_bx",
    "hmi_by",
    "hmi_bz",
    "hmi_v",
]

dataset = SimSearchDataset(
    index_path="simsearch_surya_sharp_indices_s3.csv",
    time_delta_input_minutes=[-60, 0],
    time_delta_target_minutes=60,
    n_input_timestamps=2,
    rollout_steps=0,
    scalers=scalers,
    channels=CHANNELS,
    num_mask_aia_channels=0,
    drop_hmi_probability=0.0,
    load_forecast_frames=False,
    s3_cache_dir=str(datapath / "data" / "surya_ws_cache"),
    s3_storage_options={"anon": True},
)
print("dataset length:", len(dataset))

BATCH_SIZE = 2  # >1 since SimSiamModel's heads use BatchNorm1d
loader = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=0)

# --- Model ---
model = load_suryafm(
    {"pretrained_path": str(datapath / "assets" / "surya.366m.v1.pt")}
)  # full backbone

for param in model.parameters():
    param.requires_grad_(False)  # frozen encoder: inference only, no backprop

surya_model = SimSearchBaseline(model)
simsiam = SimSiamModel(surya_model, embed_dim=model.embed_dim)
predictor = SimSiamLightning(simsiam)

# --- Run ---
MAX_BATCHES = 10

trainer = L.Trainer(limit_predict_batches=MAX_BATCHES)
results = trainer.predict(predictor, dataloaders=loader)

for i, result in enumerate(results):
    print(f"batch {i}: simsiam_loss={result['simsiam_loss']:.4f}")
    wandb.log(result, step=i)

wandb.finish()
