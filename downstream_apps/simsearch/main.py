"""Quick manual test: build a DataLoader over SimSearchDataset and print one batch's
shapes. Run from surya_local: python main.py"""

from pathlib import Path

import torch
import wandb
from simsearch import SimSearchBaseline, SimSearchDataset, load_suryafm
from torch.utils.data import DataLoader
from workshop_infrastructure.utils import build_scalers

wandb.init(project="simsearch-surya-baseline")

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

loader = DataLoader(dataset, batch_size=1, num_workers=0)

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print("device:", device)

model = load_suryafm(
    {"pretrained_path": str(datapath / "assets" / "surya.366m.v1.pt")}
)  # full backbone
model.eval()
model.to(device)
baseline = SimSearchBaseline(model)

MAX_BATCHES = 10

with torch.no_grad():
    for i, batch in enumerate(loader):
        print(f"batch {i + 1}/{MAX_BATCHES}", end="\r")
        batch = type(batch)(*(x.to(device) if torch.is_tensor(x) else x for x in batch))
        output = baseline(batch)  # masked-mean-pooled embeddings, ts and ts_aug
        similarity = torch.nn.functional.cosine_similarity(
            output.out, output.out_aug, dim=-1
        )
        print(
            f"batch {i}: augmentation={batch.augmentation} "
            f"out={output.out.shape} out_aug={output.out_aug.shape} "
            f"num_patches={output.num_patches} num_patches_aug={output.num_patches_aug} "
            f"similarity={similarity}"
        )
        wandb.log(
            {
                "similarity": similarity.mean().item(),
                "num_patches": output.num_patches.float().mean().item(),
                "num_patches_aug": output.num_patches_aug.float().mean().item(),
            },
            step=i,
        )
        if i + 1 >= MAX_BATCHES:
            break

wandb.finish()
