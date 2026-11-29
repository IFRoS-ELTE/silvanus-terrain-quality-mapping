"""Import and check the author's pretrained crack checkpoint without training.

    .venv/bin/python scripts/setup_vgg16_cpu.py --download

Downloads only when --download is supplied and the original file is absent.
Checks file hashes, all state-dict keys, the robot train/val splits and one
synthetic CPU forward pass. Never creates an optimizer or runs a dataset model
evaluation. No source images, annotations or old training results are modified.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torchvision

from crackseg.data.dataset import MEAN, STD
from crackseg.data.splits import read_index
from crackseg.inference import predict_logits
from crackseg.models import build_model, count_parameters
from crackseg.utils import PROJECT_ROOT, load_config, resolve_path

SOURCE_URL = "https://drive.google.com/uc?id=1wA2eAsyFZArG3Zc9OaKvnBuxSAPyDl08"
SOURCE_SHA256 = "b37880c241dc516f486f75d9aa63fe55f8f6c80b1d212b324eaf6bda7450d293"
UPSTREAM_COMMIT = "e924b6a3632134848b993c68e7295b1aae92ce28"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_dataset(cfg):
    root = resolve_path(cfg["data"]["processed_root"])
    robot = read_index(root / "index.csv", sources=["robot"])
    groups = {}
    for row in robot:
        if row.group in groups and groups[row.group] != row.split:
            raise ValueError(f"Bag {row.group} leaks between splits")
        groups[row.group] = row.split
    counts = Counter()
    dimensions = set()
    # Read only the train/val references; test labels remain outside setup.
    for row in robot:
        if row.split not in ("train", "val"):
            continue
        with Image.open(root / row.image) as image:
            size = image.size
            image.verify()
        with Image.open(root / row.mask) as image:
            mask = np.asarray(image.convert("L"))
        if mask.shape != (size[1], size[0]) or not np.isin(mask, [0, 255]).all():
            raise ValueError(f"Invalid reference mask: {row.mask}")
        dimensions.add(size)
        counts[(row.split, "positive" if mask.any() else "negative")] += 1
    with Image.open(resolve_path(cfg["eval"]["ground_mask"])) as image:
        valid = np.asarray(image.convert("L")) > 127
    if dimensions != {(valid.shape[1], valid.shape[0])} or not valid.any():
        raise ValueError("Ground ROI and robot image dimensions differ")
    return {"counts": {f"{split}_{kind}": n for (split, kind), n in counts.items()},
            "bags": groups, "index_sha256": sha256(root / "index.csv"),
            "ground_mask_sha256": sha256(resolve_path(cfg["eval"]["ground_mask"])),
            "ground_pixels": int(valid.sum()),
            "reference_status": "provisional AI labels; not independently human verified"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cfg = load_config(PROJECT_ROOT / "configs/finetune_vgg16_cpu.yaml")
    original = resolve_path("models/khanhha_unet_vgg16_original.pt")
    temporary = original.with_suffix(".pt.download")
    original.parent.mkdir(parents=True, exist_ok=True)
    if not original.exists():
        if not temporary.exists() or sha256(temporary) != SOURCE_SHA256:
            if not args.download:
                parser.error("Original checkpoint absent/incomplete; pass --download to fetch it")
            import gdown

            result = gdown.download(SOURCE_URL, str(temporary), quiet=False,
                                    use_cookies=False, resume=True)
            if result is None:
                raise RuntimeError("Checkpoint download failed")
        if sha256(temporary) != SOURCE_SHA256:
            raise ValueError("Downloaded checkpoint hash does not match the recorded release")
        temporary.rename(original)
    if sha256(original) != SOURCE_SHA256:
        raise ValueError("Original checkpoint hash mismatch")

    source = torch.load(original, map_location="cpu", weights_only=True)
    model = build_model(cfg["model"])
    model.load_state_dict(source["model"], strict=True)
    model.eval()
    dataset_report = check_dataset(cfg)
    converted = resolve_path(cfg["model"]["init_from"])
    if converted.exists():
        saved = torch.load(converted, map_location="cpu", weights_only=True)
        if saved.get("provenance", {}).get("source_sha256") != SOURCE_SHA256:
            raise FileExistsError(f"Refusing to replace unrelated checkpoint: {converted}")
        for key, tensor in model.state_dict().items():
            if not torch.equal(tensor, saved["model"][key]):
                raise ValueError(f"Converted weight differs from pretrained source: {key}")
    else:
        torch.save({
            "model": model.state_dict(), "config": cfg, "epoch": int(source["epoch"]),
            "threshold": 0.5, "val_metrics": {},
            "normalization": {"mean": MEAN.tolist(), "std": STD.tolist()},
            "provenance": {
                "repository": "https://github.com/khanhha/crack_segmentation",
                "upstream_commit": UPSTREAM_COMMIT, "source_url": SOURCE_URL,
                "source_sha256": SOURCE_SHA256,
                "source_epoch": int(source["epoch"]),
                "source_valid_loss": float(source["valid_loss"]),
                "threshold_origin": "uncalibrated 0.5 preview default; no source Dice supplied",
                "fine_tuned_locally": False,
            },
        }, converted)

    started = time.perf_counter()
    # No labels, optimizer, gradient calculation or parameter updates involved.
    with torch.inference_mode():
        output = predict_logits(model, torch.zeros(1, 3, 65, 97), multiple=32)
    if output.shape != (1, 1, 65, 97) or not torch.isfinite(output).all():
        raise ValueError("Synthetic CPU forward compatibility check failed")
    report = {
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "device": "cpu", "source_bytes": original.stat().st_size,
        "source_sha256": SOURCE_SHA256, "converted_sha256": sha256(converted),
        "upstream_commit": UPSTREAM_COMMIT,
        "parameters_total": sum(p.numel() for p in model.parameters()),
        "parameters_trainable": count_parameters(model),
        "weight_tensors_strictly_loaded": len(source["model"]),
        "synthetic_output_shape": list(output.shape),
        "synthetic_forward_seconds": round(time.perf_counter() - started, 3),
        "optimizer_steps": 0, "training_started": False,
        "dataset_model_evaluation_started": False, "dataset": dataset_report,
    }
    out = resolve_path("runs/vgg16_setup")
    out.mkdir(parents=True, exist_ok=True)
    (out / "setup_report.json").write_text(json.dumps(report, indent=2) + "\n")
    (converted.with_suffix(".json")).write_text(json.dumps({
        "repository": "https://github.com/khanhha/crack_segmentation",
        "source_url": SOURCE_URL, "source_sha256": SOURCE_SHA256,
        "converted_sha256": report["converted_sha256"],
        "upstream_commit": UPSTREAM_COMMIT,
        "architecture": "unet_vgg16", "threshold": 0.5,
        "threshold_origin": "uncalibrated preview default",
        "fine_tuned_locally": False,
    }, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print("Setup ready. Training has NOT started.")
    print("Start manually with: bash scripts/train_vgg16_cpu.sh")


if __name__ == "__main__":
    main()
