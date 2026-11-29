# Pretrained crack U-Net VGG16 on Aritra's CPU

Setup date: 17 November 2026. Setup downloads/imports pretrained weights and
checks compatibility. **It does not start training.** Existing small U-Net
checkpoints, masks and bag assignments are preserved.

Later on 17 November, Aritra stopped the CPU experiment because it was too slow.
A host-process check confirmed that no project trainer was still running. At
his request, `best.pt` and `last.pt` were deleted from
`runs/unet_vgg16_robot_cpu_20261117_125520/`, freeing 446.3 MiB. The run's logs,
history and configuration remain, with an audit in `stop_cleanup.json`. Both
downloaded/imported pretrained checkpoints were preserved and their hashes
rechecked. A later launch starts again from the pretrained weights.

The laptop's RTX 4060 Mobile is present, but GPU training is not ready:
`nvidia-smi` cannot communicate with the driver, the running
`7.0.0-38-generic` kernel has no `nvidia` module, installed NVIDIA 590 modules
are for older 6.17 kernels, and this `.venv` has CPU-only PyTorch. Before a GPU
run, repair the NVIDIA driver for the running kernel, verify `nvidia-smi`, and
install a compatible CUDA-enabled PyTorch build. No driver, reboot or CUDA
environment change was performed during the stop/cleanup request.

In the later GPU-setup request, this same `.venv` was upgraded to CUDA-enabled
PyTorch; CPU commands still work by selecting `device: cpu`. The remaining
administrator driver step and GPU launch command are in
[VGG16_GPU_GUIDE.md](VGG16_GPU_GUIDE.md).

The source is [Khanh Ha's crack segmentation repository](https://github.com/khanhha/crack_segmentation),
pinned at `e924b6a3632134848b993c68e7295b1aae92ce28`. The author links a full
crack-trained VGG16 U-Net checkpoint, not just an ImageNet encoder. Its claimed
ability to reject tile-like lines still needs checking on this robot camera.

## Start fine-tuning manually

```bash
cd /home/aritra-das/workspaces/silvanus-terrain-quality-mapping/vision_training
bash scripts/train_vgg16_cpu.sh
```

The launcher uses the existing `.venv` in CPU mode, four compute threads,
batch size 2 and 256-pixel crops. The VGG16 encoder stays frozen; the decoder
is fine-tuned at learning rate 0.00005. Configuration:
`configs/finetune_vgg16_cpu.yaml`. Maximum 30 epochs, with early stopping after
10 consecutive epochs without validation Dice improvement. This 29.3M-parameter
model is substantially larger than the previous 1.94M-parameter U-Net, so the
previous run's 50-second epoch time does not apply.

Training uses the existing 148 robot frames (63 positive, 85 negative), including
indoor intact tiles. Validation uses 64 separate robot frames (5 positive,
59 negative). Neither test bag enters training or threshold selection. The
existing public dataset is not downloaded again or mixed into this fine-tune:
the initialization already contains crack training on the author's data.

Every invocation creates a new `runs/unet_vgg16_robot_cpu_<timestamp>/` folder
with `config.yaml`, `train.log`, `history.csv`, `best.pt` and `last.pt`; completion
also writes `curves.png`. Use `best.pt` for later comparisons. The existing
`train_cpu.sh` still starts the earlier small U-Net experiment.

## Files downloaded and checked

- `models/khanhha_unet_vgg16_original.pt`: unchanged author checkpoint,
  117,241,281 bytes, source epoch 19.
- `models/khanhha_unet_vgg16_pretrained.pt`: identical learned tensors with
  this project's configuration/normalization/provenance metadata.
- `models/khanhha_unet_vgg16_pretrained.json`: source and local hashes.
- `runs/vgg16_setup/setup_report.json`: environment, data counts, strict
  checkpoint loading and synthetic CPU forward check. Optimizer steps: zero.
- `runs/vgg16_setup/environment.txt`: installed package versions.

Observed SHA-256 of the original download:
`b37880c241dc516f486f75d9aa63fe55f8f6c80b1d212b324eaf6bda7450d293`.
This records the local download; the author does not supply a published hash.
The original and imported checkpoints take approximately 224 MiB together.

The checkpoint includes source validation loss, but no source Dice score.
No source Dice is fabricated. Its 0.5 preview threshold is an uncalibrated
default; training selects a threshold from the new run's validation set.

To repeat setup checks without training:

```bash
env -u PYTHONPATH PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  .venv/bin/python scripts/setup_vgg16_cpu.py
```

On a fresh copy with missing weights, install the downloader using
`.venv/bin/python -I -m pip install -r requirements-vgg16-setup.txt`, then add
`--download` to the setup command. Do not download the author's entire dataset.

## Optional: inspect the pretrained model before fine-tuning

The imported pretrained checkpoint works with the existing prediction script:

```bash
env -u PYTHONPATH PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  .venv/bin/python scripts/predict.py \
  --checkpoint models/khanhha_unet_vgg16_pretrained.pt \
  --images ../frames/annotation_batch_05_1338/images \
  --mask ../src/crack_detection/models/robot_mask_color.png \
  --out runs/vgg16_pretrained_tile_preview \
  --device cpu
```

This is an optional manual prediction command, not part of setup. No preview,
dataset model evaluation, training or ONNX export is launched automatically.

## How to interpret later results

The new config applies the existing colour ground ROI to validation Dice, IoU,
tolerant F1 and validation loss. Configs without `eval.ground_mask` retain their
previous full-frame behavior. The general evaluation script also honors the
checkpoint's ROI. Compare models on the same frames, ROI and metric definition;
the earlier full-frame 0.2565 cannot be directly compared with a new ROI score.
Straight-line suppression is not part of training validation metrics.

The existing AI-generated training/reference masks are not corrected by this
setup. Some validation traces need refinement, and only five validation images
contain cracks. Fine-tuning cannot guarantee better grout rejection, and these
references remain provisional for presentation Dice/IoU. Evaluate a small set
of independently checked references before treating scores as final results.

After training, use the model as a separate VGG16 candidate. Do not replace the
released v1/v2 robot files automatically. The existing `finish_cpu_run.sh`
exports a small-U-Net-named v2 artifact; use a distinct VGG16 export name when
that later step is explicitly requested.
