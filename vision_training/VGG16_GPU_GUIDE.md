# VGG16 GPU training on Aritra's RTX 4060 laptop

Prepared 17 November 2026. Training remains under Aritra's control. The stopped
CPU run's deleted checkpoints are not used; this experiment starts from
`models/khanhha_unet_vgg16_pretrained.pt`.

Current status: the GPU readiness check passed and Aritra completed
`runs/unet_vgg16_robot_gpu_20261117_172338/` on CUDA. Driver 595.99.02 is active.
The run stopped normally after 15 epochs; best validation Dice was 0.4171 at
epoch 5. See `docs/crack_model.md` for the validation results and limitations.
The driver instructions below describe the setup step that was previously
required; it does not need repeating on a working installation.

## Current next step: retrain with corrected positive training annotations

The original GPU checkpoint's completed test comparison is recorded in
`docs/crack_model.md` (overall Dice 0.3540). All 63 positive training masks
have now been revised, reviewed and synchronized. The 85 training negatives,
validation/test data and old weights remain unchanged.

```bash
cd /home/aritra-das/workspaces/silvanus-terrain-quality-mapping/vision_training
bash scripts/train_corrected_annotations_gpu.sh
```

The launcher checks all 126 raw/processed corrected mask hashes before it
starts GPU training. A new run is saved as
`runs/unet_vgg16_robot_gpu_labels_v2_<timestamp>/`; `best.pt` keeps the best
validation checkpoint. It uses the same public pretrained initialization,
model, learning rate and maximum 30 epochs as the baseline, with early stopping
after ten epochs without validation improvement. The saved configuration
records `data.annotation_revision=robot_training_annotations_v2_20261117`.
This launcher has passed its offline `--check-labels` mode; the assistant has
not started training. Revised labels remain AI-assisted and do not establish
a higher model score until the new model is evaluated.

## Previous experiment: held-out comparison command

The same epoch-5 weights re-scored against validation reference revision 2 give
Dice 0.5497 and IoU 0.3790. This score change comes from revised labels.
The next experiment uses the existing checkpoint; no new training is needed.

```bash
cd /home/aritra-das/workspaces/silvanus-terrain-quality-mapping/vision_training
bash scripts/compare_v1_vgg16_gpu.sh runs/unet_vgg16_robot_gpu_20261117_172338
```

This runs original v1 and the trained VGG16 candidate on CUDA against the same
fixed references in `garden_surfaces_1548` (30 frames, reference revision 2)
and `corridor_groundtruth_1447` (40 frames). Thresholds remain 0.80 and 0.60
from their respective checkpoints. Output goes to
`runs/unet_vgg16_robot_gpu_20261117_172338/comparison_v1_vgg16_test_ref_v2/`.
`comparison.md` contains the small overall Dice/IoU/FP observations per metre
table; `per_bag_comparison.md` separates the bags. The command appends the
overall table and protocol to `../docs/crack_model.md` and refuses to overwrite
an existing output folder. No export or weight updates are performed.

Adding `--check-inputs` validates references/odometry without loading models.
That check passed for 70 frames and 19.9108 m of sampled odometry windows.
FP/m counts repeated component observations in the sampled moving windows,
not distinct physical cracks or the entire bag trajectory. Corridor Dice/IoU
are N/A because its references contain no cracks; FP/m measures its false
alarms. Both bags still have provisional AI labels, not independently verified
ground truth. The VGG16 candidate also differs from v1 in architecture and
initialization, so this compares two systems rather than isolating fine-tuning.

## Driver installation if needed

At initial setup, the RTX 4060 Mobile was detected, but `nvidia-smi` could not
communicate with its driver. Ubuntu recommended `nvidia-driver-595-open`.
Secure Boot is enabled; use Ubuntu's signed/precompiled driver installation
rather than disabling Secure Boot. The then-running 7.0.0-38 kernel lacked
an NVIDIA module, while the old 590 modules were installed for earlier 6.17
kernels.

Administrator authentication is required and was unavailable to the assistant
(`sudo -n true` returned "a password is required"). Run in your own terminal:

```bash
sudo ubuntu-drivers install
```

After installation completes, save your work and reboot when convenient:

```bash
sudo reboot
```

After reboot, verify:

```bash
nvidia-smi
```

It must show the RTX 4060 and a loaded driver before training can start. If the
installation or this check fails, retain the terminal output for diagnosis.
Driver installation and reboot have not been performed by the assistant.

References: [Ubuntu driver installation](https://ubuntu.com/server/docs/nvidia-drivers-installation/)
and [official PyTorch builds](https://pytorch.org/get-started/previous-versions/#v2121).

## Project environment

The existing `.venv` is upgraded in place to PyTorch `2.12.1+cu126` and
torchvision `0.27.1+cu126`, with their CUDA runtime dependencies. This avoids
duplicating the environment on the space-limited laptop. These CUDA builds also
support the existing CPU launchers. A separate system CUDA toolkit install is
not required for these prebuilt PyTorch packages.

To repeat the environment installation if needed:

```bash
cd /home/aritra-das/workspaces/silvanus-terrain-quality-mapping/vision_training
.venv/bin/python -I -m pip install --no-cache-dir -r requirements-vgg16-gpu.txt
```

Exact installed versions and current readiness are recorded under
`runs/vgg16_gpu_setup/`. Installing CUDA libraries cannot replace the missing
kernel driver.

## Check readiness without training

```bash
cd /home/aritra-das/workspaces/silvanus-terrain-quality-mapping/vision_training
bash scripts/train_vgg16_gpu.sh --check-only
```

This checks CUDA access, the pretrained checkpoint and an AMP forward pass on a
synthetic batch. It does not make optimizer updates or run dataset inference.
It writes `runs/vgg16_gpu_setup/gpu_check.json` and fails explicitly if the GPU
is unavailable. There is no automatic CPU fallback.

## Start GPU fine-tuning yourself

Once readiness passes:

```bash
cd /home/aritra-das/workspaces/silvanus-terrain-quality-mapping/vision_training
bash scripts/train_vgg16_gpu.sh
```

Configuration: `configs/finetune_vgg16_gpu.yaml`. CUDA device, batch 4,
mixed precision enabled, 256-pixel crops, two loading workers, frozen VGG16
encoder and trainable decoder, learning rate 0.00005. Maximum 30 epochs;
early stopping after 10 consecutive epochs without validation Dice improvement.
The same 148 training and 64 validation robot images and colour ground ROI are
used. The two test bags remain excluded from training and threshold selection.

Outputs go to `runs/unet_vgg16_robot_gpu_<timestamp>/`, with `best.pt` keeping
the best validation checkpoint. Confirm that startup prints `Device: cuda`.
The existing AI-generated masks remain provisional and are not corrected by
changing the compute device. No improvement in segmentation accuracy is claimed
by environment setup.
