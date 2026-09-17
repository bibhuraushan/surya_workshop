"""SimSearch baseline: frozen-inference similarity check between original and
augmented embeddings. No Lightning -- a plain for-loop under torch.no_grad(), so
it runs on a local machine with batch_size=1. Model stays frozen throughout
(requires_grad_(False) + no_grad + eval()): no training, no backprop.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
import wandb
from lightning.pytorch.loggers import CSVLogger
from simsearch import SimSearchBaseline, SimSearchDataset, load_suryafm
from torch.utils.data import DataLoader
from tqdm import tqdm
from workshop_infrastructure.utils import build_scalers

wandb.init(project="simsearch-surya-baseline")

# CSVLogger only -- no Trainer/LightningModule involved, just the standalone
# metrics-to-CSV writer.
csv_logger = CSVLogger(
    save_dir=str(Path(__file__).resolve().parent), name="main_baseline_logs"
)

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

BATCH_SIZE = 1
loader = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=0)

# --- Model ---
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

model = load_suryafm(
    {"pretrained_path": str(datapath / "assets" / "surya.366m.v1.pt")}
)  # full backbone
model.eval()
model.to(device)
for param in model.parameters():
    param.requires_grad_(False)  # frozen: inference only, no backprop
baseline = SimSearchBaseline(model)

# --- Run ---
MAX_BATCHES = 10

progress = tqdm(
    enumerate(loader),
    total=MAX_BATCHES,
    desc=f"batches (n={len(dataset)}, device={device})",
    unit="batch",
)

with torch.no_grad():
    for i, batch in progress:
        batch = type(batch)(*(x.to(device) if torch.is_tensor(x) else x for x in batch))
        output = baseline(batch)  # masked-mean-pooled embeddings, ts and ts_aug

        similarity = -F.cosine_similarity(output.out, output.out_aug, dim=-1)

        # Raw mask pixel count / (16x16) -- expected patch count if the box aligned
        # exactly to the patch grid, to compare against `num_patches` (actual count
        # after avg-pool + >=50% threshold at patch resolution).
        expected_patches = batch.mask.sum(dim=(-2, -1)).float() / (16 * 16)
        expected_patches_aug = batch.mask_aug.sum(dim=(-2, -1)).float() / (16 * 16)

        # BATCH_SIZE=1, no shuffle -- dataset.valid_indices[i] is this sample's
        # reference timestep.
        timestep = dataset.valid_indices[i]

        metrics = {
            "timestep": str(timestep),
            "similarity": similarity.mean().item(),
            "num_patches": output.num_patches.float().mean().item(),
            "num_patches_aug": output.num_patches_aug.float().mean().item(),
            "expected_patches": expected_patches.mean().item(),
            "expected_patches_aug": expected_patches_aug.mean().item(),
        }
        wandb.log(metrics, step=i)
        csv_logger.log_metrics(metrics, step=i)
        if i + 1 >= MAX_BATCHES:
            break

progress.close()
csv_logger.save()
wandb.save(
    str(Path(csv_logger.log_dir) / "simsearch_baseline_metrics.csv"),
    base_path=str(Path(__file__).resolve().parent),
)  # upload the CSV to this run's files, preserving the main_baseline_logs/version_N subdirs
wandb.finish()
