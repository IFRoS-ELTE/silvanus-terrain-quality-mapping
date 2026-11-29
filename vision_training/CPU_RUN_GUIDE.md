# Your manual CPU training and results workflow

The setup is ready. You decide when to run each command below.
The assistant-started run was stopped and preserved in `runs/assistant_stopped/`.
These archived checkpoints are not used by the commands below.

## 1. Start your own training

Open a terminal and run:

```bash
cd /home/aritra-das/workspaces/silvanus-terrain-quality-mapping/vision_training
bash scripts/train_cpu.sh
```

The launcher uses the prepared `.venv`, CPU device, four compute threads,
batch size 4, the same public/robot data mix and v1 starting weights.
The v1 checkpoint's release checksum has been verified. The prepared data
contains 490 training images, 64 robot validation images and 70 held-out
robot test images. No downloads or NVIDIA driver changes are needed to start.

Training creates a NEW folder such as
`runs/unet16_finetune_robot_cpu_<timestamp>/` and prints its full path.
It writes `config.yaml`, `train.log`, `history.csv`, `best.pt` and `last.pt`.
At completion it also writes `curves.png` and prints `Finished. Best val Dice`.
The limit is 60 epochs, with early stopping after 20 epochs without improvement.
Keep the laptop powered and awake. The interrupted run suggests approximately
50–60 minutes if all 60 epochs run, though the duration may vary.

## 2. After YOUR training command finishes, generate the results

Use the folder printed by YOUR run, replacing the placeholder below:

```bash
bash scripts/finish_cpu_run.sh runs/<YOUR_NEW_RUN_FOLDER>
```

This command performs the remaining local steps:

1. Checks the test references and their odometry coverage.
2. Exports `crack_unet16_v2.onnx` and `crack_unet16_v2.json` beside `best.pt`.
3. Compares v1 and your v2 on `garden_surfaces_1548` and
   `corridor_groundtruth_1447`, using their saved validation thresholds.
4. Writes Dice, IoU and false-positive observations/metre in a small v1/v2
   table, plus detailed per-bag and per-image files.
5. Appends the comparison and its protocol to `../docs/crack_model.md`.

The script refuses archived assistant-started runs, unfinished training and
existing result files. It starts no new training job.

Your comparison files will be in:

```text
runs/<YOUR_NEW_RUN_FOLDER>/comparison_v1_v2/
  comparison.md           small overall v1/v2 table
  per_bag_comparison.md   results for each test bag
  summary.csv             values for figures
  per_image.csv           false-positive counts and evaluated windows
  metrics.json            thresholds, coverage, hashes and exact protocol
```

## Meaning of false positives per metre

This setup defines FP/m as false **component observations** per metre at up
to 1 evaluated frame/second. It counts 8-connected predicted crack components
of at least 150 pixels with no reference crack within 2 pixels. It counts
repeated observations in different frames; it does not track unique physical
hazards. Pixel Dice/IoU use all thresholded pixels, without the area cutoff.

Only the colour ground ROI is scored. Odometry distance is interpolated over
disjoint windows capped at one second around each evaluated frame; unobserved
gaps are excluded. Windows travelling under 0.01 m are excluded from FP/m.
The same frames, ground ROI, windows and settings are used for v1 and v2.
Raw cumulative XY odometry is used without additional trajectory filtering.
Per-bag Dice/IoU are N/A for the crack-free corridor bag; the overall table
includes both test bags and has positive reference pixels.

These are diagnostic scores against the prepared AI reference masks, which
remain without independent human verification. Preserve that qualification
and the FP counting definition in presentation figures. A count of unique
physical false hazards per metre would require an additional tracking protocol.

The legacy `scripts/evaluate.py` remains available for generic segmentation
evaluation; use `finish_cpu_run.sh` for the complete friend-requested table.
