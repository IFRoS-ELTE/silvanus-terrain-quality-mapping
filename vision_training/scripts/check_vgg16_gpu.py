"""Check the driver, CUDA PyTorch and a synthetic VGG16 forward pass.

No optimizer, dataset inference or training is started by this command.
"""

import argparse
from datetime import datetime, timezone
import json
import subprocess
import time

import torch
import torchvision

from crackseg.inference import load_checkpoint
from crackseg.utils import load_config, resolve_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/finetune_vgg16_gpu.yaml")
    args = parser.parse_args()
    cfg = load_config(resolve_path(args.config))
    report = {
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "cuda_build": torch.version.cuda, "ready": False,
        "training_started": False, "optimizer_steps": 0,
        "config": args.config,
    }
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        report["nvidia_smi"] = (result.stdout + result.stderr).strip()[:2000]
        report["nvidia_smi_returncode"] = result.returncode
    except (OSError, subprocess.TimeoutExpired) as error:
        report["nvidia_smi"] = str(error)

    try:
        if torch.version.cuda is None:
            raise RuntimeError("CPU-only PyTorch is installed. Install requirements-vgg16-gpu.txt.")
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA cannot access the GPU. Fix the NVIDIA driver and verify nvidia-smi first."
            )
        device = torch.device("cuda:0")
        properties = torch.cuda.get_device_properties(device)
        report["gpu"] = properties.name
        report["gpu_memory_gib"] = round(properties.total_memory / 1024**3, 2)
        checkpoint = resolve_path(cfg["model"]["init_from"])
        model, _ = load_checkpoint(checkpoint, device)
        crop = cfg["data"]["crop_size"]
        batch = cfg["train"]["batch_size"]
        x = torch.zeros(batch, 3, crop, crop, device=device)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", enabled=cfg["train"]["amp"]):
            logits = model(x)
        torch.cuda.synchronize()
        if logits.shape != (batch, 1, crop, crop) or not torch.isfinite(logits).all():
            raise RuntimeError("Synthetic model output is invalid")
        report["synthetic_output_shape"] = list(logits.shape)
        report["synthetic_forward_seconds"] = round(time.perf_counter() - start, 3)
        report["ready"] = True
    except Exception as error:
        report["error"] = str(error)

    directory = resolve_path("runs/vgg16_gpu_setup")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "gpu_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["ready"]:
        print("GPU is not ready. Training has not started; CPU fallback is disabled.")
        raise SystemExit(2)
    print("GPU check passed. No training was started by this check.")


if __name__ == "__main__":
    main()
