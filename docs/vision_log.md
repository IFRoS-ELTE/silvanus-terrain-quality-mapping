# Vision work log

Running log of the vision part: what was built, why, what was measured, and what comes next. It is written so the work can be picked up again from this file alone, without any chat history. Newest entries go at the bottom of section 3.

Project context is in `PROJECT_HANDOVER.md` (shared by the team, not in this repo). The parts that matter for vision: sections 4.1 (sensing layers), 4.8 (cracks), 8 (interface contracts), 9.2 and 9.4 (data collection), 10 (evaluation plan), 12 (work split).

## 1. Scope of the vision work

- Depth hazard node: depth image to point cloud, RANSAC ground plane, residuals, holes and bumps with size, unevenness score. Publishes `/ground/hazards`, `/ground/hazard_markers`, `/ground/unevenness`.
- Crack node: colour image to crack mask (ONNX model), crack pixels to 3D through the aligned depth, onto the map.
- RGB terrain classifier on image patches (grass, asphalt, gravel, tiles). Publishes `/ground/rgb_terrain`.
- Spare D435 home experiments: best height, tilt, camera modes, walking speed. Output: recommended arm pose for the robot side of the team.

Topic and JSON formats are fixed in handover section 8. Hazard JSON on `/ground/hazards`: `{id, type: "hole"|"bump"|"crack", x, y, z, frame, length, width, depth, confidence, stamp}`.

## 2. Environment

| Machine | What | Notes |
|---|---|---|
| Own laptop | Windows 11 + WSL, no GPU | Python 3.14, PyTorch 2.12 CPU. Enough for data prep, tests, smoke runs, ONNX export and CPU timing. |
| Private GPU server | Real training runs | Install CUDA PyTorch first, then `pip install -e ".[onnx,dev]"`. Copy `data/raw/` or just rerun the download script there. |
| Robot | GPU unknown (handover section 13, item 8) | Plan is CPU inference with ONNX Runtime unless a GPU shows up. |

ROS 2 Jazzy is not needed for `vision_training/`. It will be needed for the `terrain_vision` nodes (WSL2 with Ubuntu 24.04, handover section 12, week 1).

## 3. Log entries

### 2026-09-30: repository created, crack segmentation pipeline working

**What was built.** `vision_training/`, a Python package (`crackseg`) plus six scripts:

1. `download_data.py`: fetches DeepCrack and CrackForest from GitHub into `data/raw/`. Crack500 is Google Drive only; `--list` prints how to get it by hand.
2. `prepare_data.py`: converts every dataset to `images/` + `masks/` (0/255 PNG), assigns splits, writes `data/processed/index.csv`, prints a table with image count and crack pixel share per split.
3. `train.py`: trains from a YAML config. Every run folder has the config, log, per-epoch CSV, curve plot, `best.pt` and `last.pt`.
4. `evaluate.py`: test set metrics overall and per dataset, per-image Dice, overlays of the worst and best images.
5. `export_onnx.py`: ONNX model plus a JSON with threshold and normalisation for the ROS node; checks ONNX against PyTorch and times CPU inference.
6. `predict.py`: runs a model on a folder of unlabelled frames (our own D435 photos), for choosing what to annotate first.

14 unit tests in `tests/` (metrics, splits, transforms, converter round trip, model shapes, loss). They run without any downloaded data.

**Datasets as downloaded** (checked by opening the files, not taken from the papers):

| Dataset | Source | Images | Size | Mask format | Split |
|---|---|---|---|---|---|
| DeepCrack | github.com/yhlleo/DeepCrack, `dataset/DeepCrack.zip` (68 MB) | 537 | 544x384 | PNG 0/255 | official 300 train / 237 test |
| CrackForest (CFD) | github.com/cuilimeng/CrackForest-dataset (10 MB) | 118 with labels (155 jpg, 37 have no .mat) | 480x320 | `.mat`, `groundTruth.Segmentation`, 1 = background, 2 = crack | none, we split 70/15/15 by seed |
| Crack500 | Google Drive via github.com/fyangneil/pavement-crack-detection | not downloaded yet | 640x360 crops | `name_mask.png` next to `name.jpg` | official train/val/test crop folders |

The expected Crack500 layout (`traincrop/`, `valcrop/`, `testcrop/` with `_mask.png` files) comes from the dataset description. Check it when the download is done; the converter prints a warning if a folder is missing.

Current split table (`python scripts/prepare_data.py`):

```
dataset       split    images  crack %
crackforest   test         18     1.75
crackforest   train        82     1.58
crackforest   val          18     1.63
deepcrack     test        237     4.33
deepcrack     train       260     2.98
deepcrack     unused       12     3.30
deepcrack     val          28     2.34
```

**Decisions and why.**

- *Small U-Net written in the repo, trained from scratch.* Handover allows YOLOv8-seg or a small U-Net. U-Net gives a pixel mask directly, which is what we need to project crack pixels to 3D through depth. No pretrained weights to download, no extra library, and we know the architecture well from medical segmentation. `base_channels` 8 / 16 / 32 gives 0.49M / 1.94M / 7.76M parameters. Default for the real run is 16, small enough for the robot CPU. A pretrained encoder is a possible later experiment; the data code already uses ImageNet normalisation so that swap does not touch it.
- *BCE (pos_weight 5) + soft Dice loss.* Cracks are only 1.5 to 4.5 percent of pixels (table above). Plain BCE learns to predict "no crack".
- *Random 256 px crops, half of them centred near a crack, instead of resizing.* Cracks are a few pixels wide and vanish when a whole image is shrunk. Crack-centred crops fight the class imbalance.
- *Augmentations: flips, 90 degree rotations, brightness/contrast, light blur.* Cracks have no direction; the robot drives through shade; the D435 colour sensor is rolling shutter so frames smear.
- *Validation and test on full images, batch size 1.* Images differ in size between datasets. Padding to a multiple of 16 happens inside the model call and is cropped away after.
- *Two metric families.* Strict pixel Dice/IoU/precision/recall (handover section 10), plus precision/recall/F1 with a 2 px tolerance as in the crack literature, because a one-pixel annotation shift can take strict Dice to zero on a thin crack (a unit test shows exactly this).
- *Threshold chosen on validation, stored in the checkpoint, reused on test and in the ONNX JSON.* Test numbers never use a threshold tuned on test.
- *Splits by group, never by single image.* Same rule as patient-level splits. For our own data the group will be the recording session.
- *Numpy augmentations, no albumentations.* Fewer dependencies, easy to read, enough for this job.
- *Legacy ONNX exporter (`dynamo=False`).* It prints a deprecation warning on torch 2.9+ but is still supported and does not need `onnxscript`.

**Problem found and fixed: data leakage in DeepCrack.** DeepCrack file names like `11134`, `11134-3`, `11134-4` are crops of the same photo. With a per-image split, crops of one photo landed in both train and val. After grouping by the part of the name before the first `-`:
- train/val overlap: gone.
- DeepCrack's own official train/test split still shares 3 photos (`11142`, `11289`, `IMG_6536`). We keep the official test set unchanged (so numbers stay comparable with papers) and mark the 12 train/val crops of those photos as `unused`.
- Effect on the smoke run: validation Dice went from 0.81 (leaky split) to 0.57 (clean split), same config. So the leak inflated the score by a lot. Worth mentioning in the final report.

**Smoke run results** (`configs/smoke_cpu.yaml`: base_channels 8, 128 px crops, 2 epochs of 20 batches, DeepCrack only, laptop CPU, about 6 s per epoch). This only proves the pipeline works; it is not a model result.

```
val (epoch 1, best):  Dice 0.565  IoU 0.394  tolerant F1 0.630  threshold 0.7
test, 237 images:     Dice 0.649  IoU 0.481  P 0.938  R 0.496
                      tolerant (2 px) P 0.946  R 0.658  F1 0.776
ONNX vs PyTorch max difference: 5.4e-07
ONNX Runtime CPU, laptop, 640x480, base_channels 8: 88 ms per frame (11 fps)
```

Low recall and high precision are expected this early: the model finds the obvious wide cracks and misses thin ones. The worst overlays are thin hairline cracks and a few `IMG*` photos that look different from the rest.

### 2026-09-30 (later): README, simulation screenshots, git history

- README rewritten: project summary, Gazebo and RViz screenshots from the simulation (`docs/images/`), and a short "where things stand" section instead of the old per-folder table.
- The screenshots come from the threshold-based crack node on branch `aritra-crack-detection` (ROS 2 Jazzy, subscribes to `/camera/color/image_raw`, publishes JSON boxes on `/crack_detection/detections` and a debug image on `/crack_detection/debug_image`). Several boxes fall on the robot's own bumper and wheels, which confirms that the camera needs a fixed body mask.
- The first commit was amended once to remove an unwanted co-author line; `main` was force-pushed a single time and the `aritra-crack-detection` branch was rebased onto it. Nothing else rewrites history. Normal workflow from now on: one branch per piece of work, `git pull` (with `pull.rebase true`) before pushing, merge into `main` through a pull request, never force-push.

### 2026-09-30: first full training run (baseline)

Setup: GPU server (`/scratch2/yamin/silvanus-terrain-quality-mapping`), own venv inside `vision_training/.venv` with CUDA PyTorch. Config `configs/unet_public.yaml` unchanged: U-Net with base_channels 16 (1.94M parameters), DeepCrack + CrackForest, 256 px crops, batch 16, AdamW lr 1e-3 with cosine schedule, 150 epochs. 2 to 3 s per epoch, about 7 minutes for the whole run.

Run folder on the server: `vision_training/runs/unet16_public_20260930_102903/` (best.pt, eval_test/). Not in git.

Training: best validation Dice 0.797 at epoch 146, threshold 0.7. Early stopping never triggered; the cosine schedule brought the learning rate to zero and the curve flattened by itself. Final train loss about 0.15, val loss about 0.177, so no real overfitting.

Test set, 255 images, threshold 0.7 (chosen on validation):

| Subset | Images | Dice | IoU | Precision | Recall | Tolerant F1 (2 px) |
|---|---|---|---|---|---|---|
| All | 255 | 0.833 | 0.713 | 0.893 | 0.780 | 0.909 (P 0.958, R 0.865) |
| DeepCrack | 237 | 0.836 | 0.718 | | | 0.908 |
| CrackForest | 18 | 0.718 | 0.560 | | | 0.934 |

What the numbers say:
- The chosen threshold was the top of the sweep (0.3 to 0.7), so the real optimum may be higher. The sweep in `unet_public.yaml` now goes to 0.9. The BCE pos_weight pushes probabilities up, which explains a best cut above 0.5.
- CrackForest: strict Dice 0.72 but tolerant F1 0.93. Its cracks are 1 to 2 px wide, so small border disagreements with the annotator cost a lot of strict Dice. The model finds the cracks; it does not match the hand-drawn border to the pixel. This is the reason we report both metric families.
- Test Dice (0.83) is higher than validation Dice (0.80). Validation has only 46 images, so its numbers are noisy. Report test numbers, use validation only for choosing the checkpoint and threshold.
- Recall (0.78) is lower than precision (0.89): the model misses more than it hallucinates. For the robot that is the safer side (fewer false alarms on tile joints), but check the worst overlays in `eval_test/overlays/` for the kind of cracks that are missed.
- Not directly comparable with published DeepCrack numbers: papers usually report ODS/OIS F-scores on thinned predictions with their own tolerance. Ours is a pixel metric with a 2 px dilation.

### 2026-10-14: model choice, v1 handoff, plan review

**Runs compared** (all on the GPU server, same data, `unet_public.yaml`; test set 255 images, threshold chosen on validation):

| Run | Params | Best epoch | Threshold | Test Dice | Test IoU | P | R | Tolerant F1 | CPU, 640x480 ONNX |
|---|---|---|---|---|---|---|---|---|---|
| unet16, 2026-09-30 (sweep to 0.7) | 1.94M | 146 | 0.7 | 0.833 | 0.713 | 0.893 | 0.780 | 0.909 | 205 ms |
| **unet16, 2026-10-06 (sweep to 0.9)** | 1.94M | 108 (early stop 138) | 0.8 | **0.833** | **0.714** | 0.908 | 0.770 | **0.912** | **205 ms (4.9 fps)** |
| unet32, 2026-10-14 | 7.76M | 58 (early stop 88) | 0.7 | 0.831 | 0.711 | 0.891 | 0.779 | 0.913 | 690 ms (1.4 fps) |

CPU timing: laptop, 8 threads, ONNX Runtime. Robot CPU not measured yet.

- The 4x bigger model is not better. The limit is the data (342 training images), not model capacity. **Chosen: unet16 from 2026-10-06**, released as `crack_unet16_v1`.
- The wider threshold sweep picked 0.8 (old range stopped at 0.7): precision up 1.5 points, recall down 1, tolerant F1 up 0.3. Small gain, but the threshold is no longer at the edge of the sweep.
- Worst test images are faint hairline cracks on low-contrast concrete (`IMG24-*`, `11247-*`): found in pieces, gaps where the crack fades.

**v1 handoff** (branch `vision-crack-model-handoff`):
- `vision_training/models/crack_unet16_v1.{pt,onnx,json}`, optimizer state removed from the `.pt` (23 MB to 7.8 MB, CPU tensors). Checksums in `docs/crack_model.md`. Not in git; to be shared as a GitHub release or on the shared drive.
- `vision_training/deploy/crack_onnx.py`: ONNX Runtime wrapper for the ROS node, numpy + onnxruntime only. Handles BGR input from cv_bridge, normalisation, padding to 16, and an optional robot body mask. A test checks it against PyTorch.
- `model.init_from` in the training config and `configs/finetune_robot.yaml`: fine-tune from v1 with public + robot frames in training, robot frames only in val/test, lr 3e-4.
- `robot` dataset converter: `data/raw/robot/<bag>/`, group = bag, frames without a mask are negatives, optional `splits.yaml` to fix bags to splits.
- `predict.py`: optional colour mask, per-frame `summary.csv` with "crack found" (at least 150 crack pixels). Produces the detection-rate and tile false-alarm table from the milestone list.
- `docs/crack_model.md`: model card, how to use it in the node, known limits, measure / annotate / fine-tune steps.

**Facts from the robot branch (`praveen-robot-and-depth`) that change the vision plan:**
- Robot colour stream is 640x480 at 30 Hz (`/camera/camera/color/image_raw`), depth 848x480. Topic prefix is `/camera/camera/`.
- The depth hazard node already exists (`ground_demo/ground_hazard_node.py`), tested against tape-measured objects (mean error 1.7 mm). The depth node item is removed from this list.
- The gripper/body mask exists for **depth only** (848x480, 28 % of the frame). It cannot be resized for colour because the two sensors have different fields of view. A colour mask still has to be drawn.
- The bags have no aligned depth topic. Placing crack pixels in 3D needs the colour and depth `camera_info` plus the colour-to-depth transform from `/tf_static`.
- Camera unevenness (depth) and the IMU 8-50 Hz / 0.5-8 Hz band ratio already separate smooth from rough surfaces (asphalt vs grass 97 % from the camera, 91 % from the IMU). The RGB terrain classifier only has to say what the surface **is**, not how bumpy it is.

**Plan review: HrSegNet** ([repo](https://github.com/CHDyshli/HrSegNet4CrackSegmentation), [paper](https://arxiv.org/abs/2307.00270), Automation in Construction 2023). Decision: **keep our U-Net as the base, do not switch now.**
- It is PaddlePaddle / PaddleSeg, not PyTorch. Fine-tuning it on our frames means a second training framework; deployment needs Paddle2ONNX or their TensorRT engines (built for TensorRT 8.6 on a GPU; the robot has no known GPU).
- Its reported numbers (78-80 % mIoU on CrackSeg9k) are mean IoU over two classes, background and crack. Background IoU is close to 99 %, so the crack IoU behind it is roughly 57-61 %. Our 0.71 is crack-only IoU on different test data. The numbers cannot be compared directly, and neither says anything about our robot frames.
- What it does have that we do not: training on CrackSeg9k (about 9,000 images merged from 10 datasets). That is the useful part. If v1 struggles on our frames even after fine-tuning, the next step is to train our U-Net on CrackSeg9k (Harvard Dataverse; a later paper reports matching problems in the upload, so check counts), not to switch frameworks.
- Fair comparison if needed later: run their released CrackSeg9k weights and our v1 on the same annotated robot test bag.

**Plan review: terrain.** Agreed with the team idea, with two corrections:
- Terrain does **not** go into the crack model. It is a separate small classifier (different output: one label per region, not a pixel mask). Combining them in one network would make both harder to train and to debug.
- "Plain vs bumpy" does **not** come from RGB. Depth unevenness and the IMU band ratio already measure it. RGB adds the surface type (asphalt, red rubber path, wood chips, grass/dirt, tile), which is what lets us say "grass, rough" vs "asphalt, smooth" and compare vision-only, IMU-only and combined classification (evaluation plan).
- First version trains on our own labelled outdoor runs (5 bags, labels in `docs/DATA.md`), not on an online dataset: our surfaces, our camera, our tilt. ImageNet-pretrained small CNN (MobileNetV3-small or ResNet18) on ground-region crops, split by bag (test on a run it never saw). Public terrain datasets (GTOS-mobile, RUGD) only if our data is too small.

### 2026-10-15: crack model handed to Aritra, gripper mask tool

- All branches are merged into `main` (training pipeline, crack node, robot and depth work).
- **Ownership decided:** Aritra owns the crack model from here (measuring v1 on bags, gripper mask, annotation, fine-tuning, the model in the node, cracks in 3D). Yamin keeps the training code and moves to the RGB terrain classifier.
- `docs/crack_model.md` rewritten as one step-by-step handoff: git branch, environments, model files, frames, mask, measurement, node integration (model files inside the ROS package because the Dockerfile only copies `src/`, `onnxruntime` in the image, topic `/camera/camera/color/image_raw`, queue depth 1), annotation, fine-tuning, 3D.
- **Gripper in the colour frames** (small part at the bottom of every frame, see the team screenshot of 2026-10-15). Decision: **mask, do not crop.** Cropping shifts pixel coordinates (the 3D step would need corrected intrinsics) and the gripper is not a full-width band, so a crop wastes good ground. With a mask the model sees the full frame and the probability under the mask is set to zero, so no detection can land on the gripper. The depth mask (848x480) cannot be reused for colour (different field of view).
- New `scripts/make_robot_mask.py`: builds the colour mask from frames of several bags. The gripper is static in the image while the ground changes, so pixels with low variance over time are the robot; only regions touching the bottom edge are kept, then grown by 8 px for arm shake. Writes a preview for checking; `--bottom-rows N` is the simple fallback. One new test (17 in total).

### 2026-11-09: RGB terrain classifier pipeline (week 6)

Request from the team lead: terrain classifier v1 with accuracy per surface on an unseen run and a confusion matrix, `/ground/rgb_terrain` if there is time, plus running Aritra's crack fine-tune on the GPU server.

Built on branch `yamin-terrain-classifier` (details and runbook: `docs/terrain_classifier.md`):
- `configs/terrain_labels.yaml`: the surface time ranges from `docs/DATA.md`, 2 s margin at every boundary. Left out on purpose: kerb, the single concrete patch, door threshold and drain grate, anything after the camera dropped out in 1607.
- `terrainclf.bagframes`: reads colour frames from `.mcap` bags with `rosbags` (pure Python), so frame extraction runs on the GPU server without ROS. Times count from the first colour frame, like `tools/bag_to_images.py`. Tested on a synthetic `.mcap` bag written in the test.
- Six 200x200 ground patches per frame in a 2x3 grid ending at the top of the colour robot mask (row 400). The frame label is the average of its patch probabilities.
- MobileNetV3-small, ImageNet-pretrained, 1.5M parameters; class-balanced sampling (wood chips is the smallest class); 12 epochs fixed in advance. ONNX on a laptop CPU: about 8 ms per frame.
- Two folds by bag: `test_1628_1447` (reported; 1628 has all four outdoor surfaces, 1447 is the indoor test bag the crack model also uses) and `test_1618_1338`. Output: per-surface accuracy and precision table, balanced accuracy, confusion matrix PNG (one blue ramp, row percentages and counts), pooled over folds.
- `src/rgb_terrain/`: ROS 2 node publishing `{"label", "confidence"}` on `/ground/rgb_terrain` at 2 Hz from the newest frame. Not run under ROS yet (no ROS on the development laptop); the classifier wrapper it uses is tested against PyTorch.
- `docs/schema.md`: the label list for `/ground/rgb_terrain` changed from the old placeholder (`tile, concrete, asphalt, grass, gravel, dirt`) to the surfaces we actually have recordings of: `asphalt, red_path, wood_chips, grass_dirt, tile`.
- 23 tests pass (6 new).

Checked: the `crack-model-v1` tag exists on GitHub.

### 2026-11-09 (later): frames extracted, labels checked

- All 10 bags downloaded from the Drive to the laptop (`D:ags`, 33 GB). The Drive zip download splits them: big `.mcap` files arrive loose as `<bag>_0-00N.mcap`, the rest in zips. Rebuilt one folder per bag.
- `terrain_extract.py` on the laptop: reading the bags is fast (about 4 s per bag, 76 s for all), 788 labelled frames, 271 MB. Frame counts per surface in `docs/terrain_classifier.md`.
- Label check by eye: three ranges in `docs/DATA.md` are off by a few seconds (1548 starts on a mossy concrete patch, not asphalt; in 1607 the red path starts at 36 s, not 31 s; in 1628 grass/dirt ends at 62.5 s, then a concrete patch). Corrected in `configs/terrain_labels.yaml`, with what the frames show next to each line. Without the fix, about 20 frames would have been trained with the wrong surface.
- Laptop CPU training speed: about 5 min per epoch over all patches, so both folds and the final model take about 2.5 to 3 hours. On the GPU server it is minutes; only `data/terrain/` (271 MB) needs to go there, not the bags.

### 2026-11-09 (evening): terrain classifier v1 results

Trained on the GPU server (`runs/terrain_mnv3s_20261109_105815`, 15 s per epoch), final model `runs/terrain_mnv3s_final_20261109_110457`, both copied to `D:\ifros_labrom_server`. Full write-up with figures: `docs/terrain_classifier.md`.

- Held-out runs 1628 + 1447: 99.0 % of 195 frames (wood chips 92.9 %, everything else 100 %). Held-out runs 1618 + 1338: 100 % of 192 frames. Pooled: 99.5 % of 387, balanced 99.1 %.
- The only 2 mistakes are wood-chip frames in 1628 at 42-43 s. The frames show the chips thinning into dirt there, so the label boundary is probably late. Not relabelled: that would be tuning on the test set.
- Honest reading: the five surfaces look very different, the 2 s margins remove the hard transition frames, and all outdoor runs come from one afternoon. The score shows the classifier works on our recordings, not on other days or unseen surfaces.
- New `scripts/terrain_timeline.py`: classifies every frame of a held-out run including boundaries. 1628: 96.1 % on every labelled frame, 1618: 97.0 %. Surface changes are found within 1-3 s of the hand-written times, with a confidence dip at each.
- Unseen surfaces (`garden_surfaces_1536`, never in training): door tiles correct, metal drain grate gets confidence 0.31, smooth concrete is called asphalt with confidence 0.92. So the node now publishes `unknown` below `min_confidence` 0.5 (schema updated); concrete needs its own class and labelled frames.
- Export checked: ONNX logits match PyTorch to 5e-5; with the node's OpenCV resize, probabilities match training within 0.008 on 1628 (90/90 same label). 28 ms per frame on one laptop CPU thread.
- Model files in `src/rgb_terrain/models/` (JSON in git, ONNX to the `terrain-model-v1` release). README section 3 and the progress table updated.

### 2026-11-09 (night): IMU roughness node and roughness per surface

Requested by the team lead: the IMU roughness node on bag replay, and the box plots per surface plus camera unevenness against IMU roughness per 0.25 m, with the checked surface labels. Write-up: `docs/surface_roughness.md`.

- `src/terrain_imu/`: node publishing the 8-50 Hz / 0.5-8 Hz power ratio of `/filter/free_acceleration` on `/terrain/imu_roughness` at 4 Hz, NaN outside 0.25-0.50 m/s, plus a JSON debug topic. The maths is in `terrain_imu/roughness.py` (numpy only), the same formula as `tools/analysis/outdoor_figures.py`; 5 tests without ROS. Not run under ROS yet.
- `tools/analysis/surface_roughness.py`: replays six bags (1548, 1607, 1618, 1628, 1447, 1652) through the node's class at 4 Hz, computes camera unevenness as in `outdoor_figures.py`, and writes one record per 0.25 m (camera frames shifted 0.85 m for the look-ahead). 640 pieces, 410 labelled. 11 minutes on the laptop, no ROS.
- Medians per surface reproduce PROGRESS.md: camera within 0.3 mm; IMU equal for wood chips and grass/dirt, asphalt 2.55 vs 2.2 and red path 0.31 vs 0.51 (per-distance vs per-time sampling, corrected labels, few red-path pieces).
- Camera unevenness against IMU roughness: Spearman rho = -0.54 over 239 pieces, and no positive relation inside any surface. The camera measures shape, the band ratio measures hardness. Reported as complementary signals, not as "the camera predicts the IMU". For the team lead: the bump-check figure should use crossing jolts instead.

### 2026-11-11: terrain class mask for the Nav2 costmap

Requested by the team lead: a class per pixel for the semantic segmentation costmap layer (kiwicampus/semantic_segmentation_layer), so Nav2 can treat grass and wood chips as costly. The team lead does the ROS side (mask, confidence and LabelInfo topics, point cloud, costmap on bag 1628).

- `deploy/terrain_onnx.py`: new `patch_probs()` (softmax per patch) used by both `predict()` and the new `predict_mask()`, which fills each patch box with its class id (255 outside the boxes and below 0.5 confidence) and a uint8 confidence image. Copied into `src/rgb_terrain/rgb_terrain/`.
- `tests/test_terrain.py`: four mask tests; the small ONNX model is now a shared fixture. 10 tests pass.
- `scripts/terrain_mask_examples.py`: overlays on 1628 at 10, 35, 55, 75 s and the most mixed frame near 45 s (`docs/media/terrain_mask_1628_*.png`). Section "Class mask for the costmap" in `docs/terrain_classifier.md`.
- The team lead ran `terrain_imu` and `rgb_terrain` under ROS on bag 1628. Red path came out 0.74 in that run against 0.35 here: to check.

### 2026-11-11 (later): red path check, crossings height against jolt

- Red path on 1628: the team lead's ROS run gave 0.74, the replay 0.35. Same values: median 0.35, mean 0.75. On 1628 the red path is in the speed range for only 7 s, and the last 3.5 s are covered in loose wood chips (ratio 1-3). Note in `docs/surface_roughness.md`.
- `tools/analysis/crossing_jolts.py` (rosbags, no ROS): per pass over each tape-measured object in 1652 and 1703, the camera height (the method of `score_groundtruth.py`), which wheels ran over it (robot-frame position when each axle passes) and the jolt (`hazard_map.py`). The first version required both wheels of an axle on the object and found only the long ones; fixed.
- Result: heights within 4 mm of the tape; jolt not related to height (rho 0.00, 17 passes), related to speed (rho 0.87, rigid objects). Foam strips felt on some passes at 0.26-0.42 m/s. Straddled objects not felt. The 1703 return pass has no camera and drifts 0.4 m sideways, so it is left out of the figure.
- Advice for the new runs: rigid objects of several heights in a wheel track, a few passes per speed.
### 2026-11-11: first local AI-assisted crack training labels

Aritra requested annotation without working in CVAT. The assistant
screened all 30 selected RGB frames from `garden_surfaces_1618`
(0.000–35.081 s) against the v1 drafts and refined overlays. The masks use
v1 seeds at 0.80, connected regions down to probability 0.35, component
minimum 8 pixels, and the existing colour robot mask. Original images and
pixel coordinates are unchanged. Thin crack branches remain imperfect.

Saved 30 image/mask pairs in
`vision_training/data/raw/robot/garden_surfaces_1618/`, with timestamps,
checksums and explicit AI-label provenance. `splits.yaml` retains the
seven-bag plan from `docs/crack_model.md`. Backup:
`frames/annotation_batch_01_1618/garden_surfaces_1618_ai_training.zip`.
The helpers are `tools/auto_annotate_cracks.py` and
`tools/package_crack_training_labels.py`; the latter only accepts training
bags. No human verification or independent validation/test annotation is
claimed. No v2 training or new Dice/IoU/FP-per-metre result has been run.
Next bag for training negatives: `corridor_book_1434_indoor_books`.

### 2026-11-11: indoor tile negatives from the books run

Processed the downloaded `corridor_book_1434_indoor_books` recording
(1,000 colour images, about 33 s). Extracted 34 original 640x480 PNG frames
at 1 fps, 0.000–33.082 s, keeping the bag timestamps in `index.csv`.
The assistant inspected all 34 sampled images: intact tile and grout,
scuffs, shadows, books and the robot; no visible genuine cracks. Assigned
explicit all-black crack masks. No crack-model predictions were used to
generate these negative labels; no independent human verification is claimed.
The final seconds include similar stationary views.

Saved 34 training image/mask pairs under
`vision_training/data/raw/robot/corridor_book_1434_indoor_books/`, with
checksums, a manifest and visual-label provenance. The packager now accepts
visually screened background labels, checks that their masks are empty,
and continues to reject non-training bags. Backup:
`frames/annotation_batch_02_1434/corridor_book_1434_indoor_books_ai_training.zip`.
There are now 30 crack-positive and 34 negative robot training frames.
Next training bag: `garden_surfaces_1628`. Fine-tuning and validation/test
annotation remain pending; no new model-accuracy numbers are claimed.

### 2026-11-11: garden 1628 mixed crack/negative training batch

Extracted 178 original 640x480 RGB PNGs at 2 fps from the downloaded
`garden_surfaces_1628` recording (2,674 colour messages), 0.000–88.836 s.
The Drive download renamed its MCAP to `garden_surfaces_1628_0-001.mcap`;
a temporary symlink view matched the metadata filename, avoiding a second
copy of the 4.4 GiB recording and leaving the source unchanged.

The assistant screened 44 asphalt and 51 negative candidates, reviewed
all positive draft overlays, and retained 33 crack-positive asphalt frames
(68.754–86.834 s) plus 51 background frames. The negatives cover the red
rubber path, wood chips and grass/dirt at about 1 fps. The concrete/asphalt
boundary, obscured tail, and four poor drafts around 83–85 s were excluded.
Positive masks use v1 seeds at 0.80, connected growth to 0.35, minimum
component 8 pixels, and the colour robot mask. On this grey-asphalt subset,
an optional colour-component rule removes 9,143 candidate pixels on
coloured vegetation. This is a label-processing aid, not a deployment
change or validated segmentation method. Thin cracks and borders remain
imperfect. Negative masks are all black from visual inspection, without
model predictions. No human verification or independent test labels are
claimed.

Saved 84 image/mask pairs under
`vision_training/data/raw/robot/garden_surfaces_1628/`, retaining exact
image hashes, timestamps and per-frame label methods. The packager now
supports mixed annotation sources while requiring background masks to be
empty and keeping validation/test bags excluded. Backup:
`frames/annotation_batch_03_1628/garden_surfaces_1628_ai_training.zip`.
The initial robot training set now has 148 frames: 63 positive and 85
negative. Next bag is `garden_surfaces_1607` for validation; independent
validation/test annotation and v2 training remain pending. No new
Dice/IoU/FP-per-metre measurements are reported.

### 2026-11-11: garden 1607 provisional validation references

Extracted 88 original 640x480 colour PNGs at 2 fps, 0.000–43.658 s, from
`garden_surfaces_1607`. The colour stream stops before the recording ends.
Drive renamed its MCAP with a `-001` suffix; a temporary symlink matched
the metadata filename without copying or changing the source recording.

Retained five clear positive asphalt frames (0.000 and 4.529–6.030 s) and
27 negatives covering grass/dirt (10.033–32.083 s) and the rubber path
(36.152–39.154 s). Duplicate stationary views, motion blur and transitions
were excluded. The assistant traced crack branches on the original RGB
images without running v1 or v2. `tools/annotate_crack_references.py`
refines supplied waypoints with local grayscale contrast in a 5-pixel
corridor and rasterises approximate trace widths. Leaf/twig exclusions
and the existing colour robot ROI keep foreground objects out of masks.
All originals and positive overlays were visually screened; negative
masks are explicitly empty.

Saved 32 image/mask pairs, timestamps, vector traces, hashes and provenance
under `vision_training/data/raw/robot/garden_surfaces_1607/`, explicitly
assigned to validation. These are provisional AI references independent
of crack-model predictions, **not independently human-verified ground
truth**. Fine branches and exact borders may remain imperfect. Disclose
their origin in diagnostic scores; human verification remains needed for
definitive ground-truth claims.

Backup: `frames/annotation_batch_04_1607/garden_surfaces_1607_ai_reference.zip`
(17.5 MiB), verified by CRC and all archived PNG hashes. The real converter
and split assignment preserve 148 training frames (63 positive/85 negative)
and 32 validation frames (5 positive/27 negative). All earlier training
image/mask hashes still match. The new helper rejects model-sourced and
unreviewed references; the training helper still refuses validation bags.
No v2 training or new Dice/IoU/FP-per-metre measurements have been run.
Next bag: `corridor_book_1338_indoor` for indoor validation negatives.

### 2026-11-11: corridor 1338 indoor validation negatives

Extracted 34 original 640x480 colour PNGs at 1 fps, 0.000–33.148 s, from
`corridor_book_1338_indoor` (1,000 colour messages, approximately 33 s).
The assistant visually inspected all 34 sampled originals and found intact
tile/grout, small floor marks, shadows and the robot, with no visible
genuine cracks. Excluded blurred frames at 31.146 and 32.147 s; retained
32 negatives with explicit all-black crack masks. No crack-model predictions
were used. These are provisional AI visual references without independent
human verification.

Saved 32 image/mask pairs, timestamps, checksums, a manifest and reference
provenance under `vision_training/data/raw/robot/corridor_book_1338_indoor/`,
assigned to validation. The reference helper now records background-only
annotation without claiming crack tracing/path refinement was performed.
Review sheets and all extracted originals are retained. Backup:
`frames/annotation_batch_05_1338/corridor_book_1338_indoor_ai_reference.zip`
(8.2 MiB), checked by CRC and archived PNG hashes.

The real converter/split assignment retains 148 training frames (63 positive,
85 negative) and now 64 validation frames (5 positive, 59 negative). All
earlier image/mask hashes still match their provenance. The downloaded raw
bag is unchanged. No v2 training or new Dice/IoU/FP-per-metre results have
been run. Next bag: `garden_surfaces_1548`, reserved for test references
independent of the crack models being evaluated.

### 2026-11-11: garden 1548 provisional test reference subset

Extracted 174 original 640x480 RGB PNGs at 2 fps, 0.000–86.736 s, from
`garden_surfaces_1548` (2,604 colour messages). A temporary symlink view
matched the downloaded `garden_surfaces_1548_0-001.mcap` to its metadata
filename without duplicating or changing the raw recording. Preserved
all 4,344 `/odom` samples as CSV, with timestamps, poses, velocities,
raw cumulative planar distance and source provenance, plus bag metadata.

The first test reference subset has ten positive asphalt frames at 0.000,
57.114, 58.115, 60.117, 62.118, 64.119, 65.131, 66.154, 68.156 and 70.157 s,
and 20 grass/dirt negatives at about 2-second intervals from 14.050 to
52.111 s. Inspection found cracks near the start and on late asphalt too;
the documented 57–72 s interval is not a complete absence/presence label.
Two late positive candidates (78.163 and 80.164 s) were excluded for motion
blur. Unselected frames are not implicitly assigned negative masks.

The assistant traced visible branches from original RGB images without
running v1 or v2 and reviewed all selected originals and positive overlays.
Nine positive masks retain dense visual anchors with the existing 5-pixel
image-contrast search. A corrected 66.154 s view uses the new optional
continuous trace corridor with per-trace radii and local endpoint snapping;
the guide no longer fixes each intermediate point. Leaf/twig exclusions
and the colour ground ROI are applied. Negatives have explicit empty masks.
These are provisional AI visual references, not independently human-verified
ground truth. Exact borders and fine branches remain approximate.

Saved 30 image/mask pairs under
`vision_training/data/raw/robot/garden_surfaces_1548/`, explicitly in test.
Backup: `frames/annotation_batch_06_1548/garden_surfaces_1548_ai_reference.zip`
(16.7 MiB), including final traces, label/source provenance, frame timestamps,
all raw odometry samples and source metadata. Final review pairs and
negative contact sheets are under `frames/annotation_batch_06_1548/review/`;
superseded drafts are separate. Every archived dataset file and ZIP CRC
were verified. All 174 extracted originals remain available.

The actual converter/split assignment preserves 148 train, 64 validation
and 30 test samples, with this complete selected bag group in test. All
1,814 previously retained artifact files remain unchanged. The updated
helper reproduces all 32 earlier garden 1607 masks exactly in its original
mode and rejects odometry context from a different bag before creating output.

No v2 training or new Dice/IoU/FP-per-metre measurements have been run.
This is selected-frame reference coverage; future distance-based scores
must use matching detection/trajectory coverage, not the full recording
distance as a denominator for subset detections. The raw 1548 bag remains
locally. Next bag: `corridor_groundtruth_1447` for indoor test references.

### 2026-11-11: corridor 1447 indoor test negatives

Extracted 40 original 640x480 RGB PNGs at 1 fps, 0.000–39.048 s, from
`corridor_groundtruth_1447` (1,178 colour messages). The assistant visually
inspected all 40 sampled originals and found intact tile/grout, foam
blocks/strips, wooden blocks, small marks, object edges, shadows and the
robot, with no visible pavement cracks. Retained every sampled frame with
an explicit all-black crack mask. No crack-model predictions or path
refinement were used. These remain provisional AI visual references
without independent human verification; the `groundtruth` bag name refers
to measured obstacles, not verified crack segmentation.

Saved 40 image/mask pairs, frame timestamps, checksums, a manifest and label
provenance under `vision_training/data/raw/robot/corridor_groundtruth_1447/`,
explicitly in test. Preserved all 2,000 raw `/odom` samples and source
metadata for later distance-based evaluation. Odometry timestamps cover
the sampled frame interval, and stored cumulative XY distance is unfiltered.
Review sheets are in `frames/annotation_batch_07_1447/review/`.
Backup: `frames/annotation_batch_07_1447/corridor_groundtruth_1447_ai_reference.zip`
(9.2 MiB), including all annotation and odometry context files; every
archived dataset file and the ZIP CRC were verified.

The actual converter/split assignment now retains 148 training (63 positive,
85 negative), 64 validation (5 positive, 59 negative) and 70 test frames
(10 positive, 60 negative), with all seven bags in their planned splits.
All earlier image/mask hashes still match provenance. The downloaded raw
recording remains unchanged and locally available.

All seven planned bags have an initial annotation batch. The training
subset remains below the original approximate target of 120 positive and
150 negative frames. Next: review mask quality and expand training-bag
selection before fine-tuning. No v2 training/export or new Dice, IoU or
FP-per-metre results have been run. Future distance-based reporting needs
a defined false-positive counting protocol and matching detection/trajectory
coverage, with AI reference origin and sampling scope disclosed.

### 2026-11-11: local CPU setup; assistant-started training stopped

Correction: Aritra intended setup so he could train and generate results
himself. The assistant had started training prematurely. On clarification
the run was stopped after ten completed epochs and part of the next epoch.
Its checkpoints and the two setup runs were preserved under
`vision_training/runs/assistant_stopped/`. They are not adopted as Aritra's
v2 results. The starting checkpoint, datasets and environment remain ready
for his own fresh run.

Aritra chose CPU training on the Core i5-13420H laptop. Found the released
v1 checkpoint in `/home/aritra-das/Desktop/model_crack/`, verified SHA256
`cf4b60381f7ea9fcd7850a587c14fe1a8965fb447f01adb79aa18c0b5ba4f608`, and
copied it into `vision_training/models/`. Installed CPU PyTorch 2.12.1,
torchvision 0.27.1 and the training dependencies into the project `.venv`.
The isolated environment passes `pip check`; frozen versions and setup
reports are under `vision_training/runs/cpu_setup/`.

Added `configs/finetune_robot_cpu.yaml`: same model, public/robot mix,
256-pixel crops, learning rate and 60-epoch limit as the GPU configuration,
with CPU device, batch size 4, two data workers and AMP disabled.
`scripts/train_cpu.sh` defaults to four compute threads and keeps ROS
Python overlays out of the child environment. It also puts Matplotlib's
cache under the ignored run directory.

Downloaded DeepCrack and CrackForest from the configured URLs and prepared
937 samples: 342 public + 148 robot training images, 64 robot validation
images, and 70 held-out robot test images, plus public validation/test and
12 unused overlapping DeepCrack crops. Every robot bag retains its planned
split. The source archives and hashes are kept in `data/raw/_archives/`.

A synthetic CPU forward/backward check loaded the v1 weights and passed
(about 0.31 s per batch of four 256-pixel crops after warm-up, about 932 MiB
peak process RSS). Fourteen model/data/metric tests passed. The first
two-batch pipeline check hit sandbox restrictions on PyTorch worker
communication; rerunning with approved host access passed. No GPU driver
changes were made.

The assistant-started full run was moved to:
`vision_training/runs/assistant_stopped/unet16_finetune_robot_cpu_20261111_200529/`.
The training dataset contains 490 images and validation covers all 64 robot
validation images. The loader uses 122 full training batches per epoch,
dropping two samples after shuffling. The run has a 60-epoch cap and early
stopping after 20 epochs without validation
Dice improvement. Initial full epochs took 48–50 s, suggesting about
50 minutes at the current pace if all 60 epochs run. Follow `train.log`
and `history.csv`; checkpoints `best.pt` and `last.pt` have been written.
`runs/cpu_setup/active_run.json` now records the stopped state and archived
path. No training is active. No v2 export or held-out test comparison was
run. Validation uses the provisional AI references described above.

Added the missing manual results workflow: `scripts/compare_robot_models.py`
and `scripts/finish_cpu_run.sh`. After Aritra completes his own training,
the finish command exports v2, compares both checkpoints on both test bags,
writes Dice/IoU/FP-observation-per-metre tables and CSVs, and appends the
comparison/protocol to `docs/crack_model.md`. It refuses archived assistant
runs, unfinished training and existing output files.

The FP protocol counts 8-connected component observations (minimum 150
pixels, no reference crack within 2 pixels) at up to 1 Hz, using matching
disjoint one-second-capped odometry windows and excluding windows with
under 0.01 m travel. It does not deduplicate physical hazards. Ground ROI,
sampling coverage, reference origin and checkpoint thresholds are recorded.
Six pure calculation tests passed, covering sparse/overlapping windows,
stationary frames, trajectory coverage, ROI and component matching. The
data-only check also passed with `model_execution: false`; no actual model
inference or further training was run after the stop. Manual instructions
are in `vision_training/CPU_RUN_GUIDE.md`.

### 2026-11-17: separate pretrained crack U-Net VGG16 CPU setup

Aritra requested a pretrained alternative and asked to receive a training
command after setup. Downloaded the author's 117,241,281-byte VGG16 crack
checkpoint from the link in `khanhha/crack_segmentation`; pinned source commit
`e924b6a3632134848b993c68e7295b1aae92ce28`. Original local SHA-256:
`b37880c241dc516f486f75d9aa63fe55f8f6c80b1d212b324eaf6bda7450d293`.
The existing CPU PyTorch environment was reused, adding only the downloader
and its dependencies. Original/imported weights, source provenance and exact
package versions are preserved under `vision_training/models/` and
`vision_training/runs/vgg16_setup/`.

Added `unet_vgg16` support and `configs/finetune_vgg16_cpu.yaml`: pretrained
encoder frozen, decoder trainable, CPU batch 2, 256 crops, learning rate 0.00005,
maximum 30 epochs, patience 10, existing 148 robot training/64 validation
frames. This config excludes the robot region from validation loss and metrics.
The original config's full-frame scoring remains available. Neither bag splits
nor masks were changed; the AI references still require independent checking.

All 76 weight tensors loaded strictly; outputs matched the pinned upstream
architecture exactly on synthetic input. Full-resolution synthetic CPU output
and 23 model/ROI/data tests passed; dependency check passed. No optimizer steps,
dataset inference, training, comparison or export was launched. Aritra starts
the experiment himself using `bash scripts/train_vgg16_cpu.sh` from
`vision_training/`. See `vision_training/VGG16_CPU_GUIDE.md`. No improvement in
Dice or tile-grout rejection is claimed by these setup checks.

Later on 17 November, Aritra requested stopping the slow CPU run and deleting
its fine-tuned weights. Host-process checks found no project trainer still
running. Deleted only `best.pt` and `last.pt` from
`runs/unet_vgg16_robot_cpu_20261117_125520/`, freeing 467,994,390 bytes
(446.3 MiB). The run's configuration/history/log and a new `stop_cleanup.json`
remain. Both pretrained VGG16 checkpoints were preserved and their SHA-256
values rechecked; the dataset, annotations and earlier U-Net results were kept.
The next run starts from the downloaded pretrained model, without resuming this
deleted checkpoint. GPU checks identify an RTX 4060 Mobile, but `nvidia-smi`
fails, the current 7.0.0-38 kernel has no NVIDIA module, and the environment is
CPU-only PyTorch. Driver/CUDA installation and new training were not started.

### 2026-11-17: GPU environment prepared; NVIDIA driver step pending

Aritra subsequently requested GPU training. Ubuntu detects the RTX 4060 Mobile
and recommends `nvidia-driver-595-open`; Secure Boot is enabled. The running
7.0.0-38 kernel still has no NVIDIA module. Administrator access was checked,
but `sudo -n true` requires Aritra's password, so no system driver installation
or reboot was performed. The remaining user command is
`sudo ubuntu-drivers install`, followed by a reboot and successful `nvidia-smi`.

Upgraded the existing project `.venv` in place to official PyTorch
`2.12.1+cu126`, torchvision `0.27.1+cu126` and their CUDA 12.6 runtime
dependencies, without creating a second environment. Added
`configs/finetune_vgg16_gpu.yaml`, `scripts/check_vgg16_gpu.py` and
`scripts/train_vgg16_gpu.sh`. The GPU config keeps the existing data, model,
ground ROI and objective, using CUDA, batch 4, AMP, two workers, 30 epochs
maximum and patience 10. The launcher checks GPU readiness before creating a
training run and provides `--check-only`; CUDA failure never falls back to CPU.

Dependency consistency and 23 CPU compatibility/model/ROI/data tests passed
after the package change. The GPU check correctly exits with status 2 because
the system driver is unavailable. No GPU model forward or optimizer step has
been validated on this hardware yet, and no new training was launched. Reports
and frozen package versions are in `runs/vgg16_gpu_setup/`; remaining steps are
in `vision_training/VGG16_GPU_GUIDE.md`.

### 2026-11-17: user GPU training completed and inspected

Aritra's `runs/unet_vgg16_robot_gpu_20261117_172338/` completed on CUDA after
15 epochs, early stopping after 10 without a new best validation Dice. Average
epoch time was 15.0 seconds (about four minutes total). GPU readiness and a
subsequent host check show RTX 4060 Laptop GPU with driver 595.99.02, resolving
the prior driver blocker.

Saved `best.pt` is from epoch 5: validation Dice 0.4171, IoU 0.2635,
tolerant F1 0.6038, precision 0.3938, recall 0.4433 at threshold 0.60. SHA-256:
`58ee427fc6c4ef74b743b327a0bec01ea24df89aa3d78a1568d6cff1de817f63`.
These are saved validation metrics on the existing 64 AI-referenced robot
frames, with ground ROI. They are not test-bag results or FP-per-metre scores.
Dice plateaued early despite falling loss. The assistant inspected logs,
checkpoint metadata and curves; no new training, model inference, export or
test comparison was launched. Results and limits are recorded in
`docs/crack_model.md`.

### 2026-11-17: validation reference revision 2 applied

Aritra requested more careful annotations. Re-reviewed the five crack-positive
garden validation originals at native pixel coordinates, with enlarged boundary
comparisons; screened all 59 validation negatives again. Revised only the five
positive masks: corrected fork routing, restored missing visible branches and
replaced uniform strokes with contrast-supported widths/gaps. Intact grout,
vegetation and the kerb joint remain background.

Active raw/processed masks, batch previews and metadata were synchronized.
Across 1,130 fingerprinted robot data files, exactly ten mask files changed
(five raw plus their five processed copies); all other robot image/mask and
split/index hashes are unchanged. Four reference-rendering checks passed;
binary shape/ROI, manifest hashes and archive CRC checks passed. The trained
checkpoint's SHA-256 is unchanged. Old labels/previews are backed up under
`frames/annotation_batch_04_1607/revision_20261117_v2/`; the same folder contains
`review_final/`, `README.md`, the application audit and the revised 17.5 MiB ZIP.

Reference version: `garden_surfaces_1607_val_ref_v2_20261117`. Labels are still
AI-reviewed references with recorded uncertainty, not human-verified ground
truth. No prediction maps were used for edits; the reviewer was not blinded to
earlier results. The existing GPU Dice 0.4171 belongs to revision 1. A label
correction does not change model weights or establish better accuracy. No new
training, inference, threshold selection or metric calculation was performed.

### 2026-11-17: user re-evaluation on revised validation references

Aritra ran `evaluate.py --split val` on the unchanged epoch-5 GPU checkpoint
at threshold 0.60 with the ground ROI. Saved results against reference revision
2: Dice 0.5497, IoU 0.3790, pixel precision 0.5809, recall 0.5217 and tolerant
F1 0.6997. The earlier 0.4171 Dice used revision 1; the change reflects revised
labels, not new training or different weights. Checkpoint hash is unchanged.

All 32 indoor validation frames have empty predictions in the ROI. Garden
negatives: 21/27 empty predictions, six with any predicted pixel. These frame
counts are not 150-pixel alarms or FP per metre. The five positive overlays
show many missed fine branches. Labels remain provisional AI references.
The assistant inspected saved files/overlays and added an audit/interpretation
note under `eval_val/`; no additional training or inference was launched.
`docs/crack_model.md` records the reference-version table. Test-bag comparisons
remain pending, with test references to be checked before final interpretation.

### 2026-11-17: test reference review and GPU comparison prepared

Rechecked all ten positive garden 1548 test references against original RGB;
corrected guide routing/branches, occlusions and image-supported widths. Revision
`garden_surfaces_1548_test_ref_v2_20261117` changes 47,404 positive pixels to
67,235. Screened all 60 test negatives again; their masks stay empty. No model
outputs or new test scores were used for editing; prior model results were
known to the reviewer. These remain provisional AI labels, not human ground
truth. Old labels, final previews, trace specs and a new portable ZIP are in
`frames/annotation_batch_06_1548/revision_20261117_v2/`.

The audit checked 1,136 dataset/telemetry hashes: only ten raw positive masks
and their processed copies changed. Images, training/validation data, splits,
odometry and model weights are unchanged. Ten helper tests pass. Prepared
`bash scripts/compare_v1_vgg16_gpu.sh runs/unet_vgg16_robot_gpu_20261117_172338`
from `vision_training/` for Aritra to run. The input-only check passed on both
bags (70 frames, 19.9108 m of eligible sampled windows); no model inference,
training or export was launched. The eventual comparison will write tables
beside the checkpoint and append the overall results to `docs/crack_model.md`.

### 2026-11-17: completed user-run v1/VGG16 test comparison

Aritra completed the prepared comparison on 30 garden 1548 and 40 corridor
1447 frames. Overall v1 -> VGG16 candidate: Dice 0.0585 -> 0.3540, IoU
0.0301 -> 0.2151, FP observations/m 5.3740 -> 0.5525. Indoor alarm suppression
drives the overall gain: corridor FP/m 12.1663 -> 0.0000 under the 150-pixel
component rule. V2 has 17 false-positive pixels there, with no qualifying
alarm components. Garden improvement is modest: Dice 0.3175 -> 0.3540, IoU
0.1887 -> 0.2151; FP/m worsens slightly, 0.8377 -> 0.9214 (10 -> 11 observations).
Garden v2 recall is 0.3177 against provisional AI references.

The same saved thresholds (v1 0.80, v2 0.60), fixed test references and
19.9108 m of eligible sampled odometry windows were used. The saved report's
checkpoint, ROI, 70 mask, provenance and odometry hashes match current files;
all 140 frame records and metric/count arithmetic agree. Tables and the
per-bag interpretation are in `docs/crack_model.md`; raw results are under
the GPU run's `comparison_v1_vgg16_test_ref_v2/`. The assistant read saved
outputs only and launched no new training, inference or export. Keep the
checkpoint; inspect garden errors before deciding on further training.

### 2026-11-17: saved garden predictions inspected

Aritra generated 30 garden test prediction maps at threshold 0.60. Inspection
of saved files reproduces the comparison's exact TP/FP/FN counts and Dice
0.3540; reference-pixel recall is 0.3177. All ten positives pass a 150-total-
pixel frame presence check. All 20 grass/dirt negatives stay below that
cutoff: 18 are empty and two have 14 pixels each. This is a frame-presence
check, not the component-based FP/m metric or complete segmentation accuracy.

Visually reviewed all ten positive original/reference/error triptychs and
all 20 negatives. Broad cracks are partly captured, with missed/fragmented
fine branches. Some reference paths are still shifted/incomplete, including
66.15 s right-hand branches; extra predictions sometimes follow visible
fissures not covered by a reference. Test references remain unchanged after
viewing predictions. Review images, counts and hashes are in the GPU run's
`garden_test_predictions/error_review/`. No model was loaded and no new
training, inference or export was launched for this inspection.

Robot training has 63 positives / 85 negatives. Three positive training-mask
spot-checks reveal incomplete/fragmented v1-assisted labels. Next priority:
source-based review of a representative small batch of garden 1628 training
masks before another fine-tune. Existing original images suffice; preserve
the current test references/results and use training/validation for changes.

### 2026-11-17: all positive training annotations revised and applied

Corrected all 63 positive training masks (30 garden 1618, 33 garden 1628)
using legacy v1 seeds, registered source-image views, bounded image-supported
widths, occlusion/ROI exclusions and accepted source-coordinate additions.
All original/candidate pairs were reviewed; broad preliminary drafts were
rejected. Final labels are under
`frames/training_annotation_revision_20261117_v2/reviewed_final/` and are
synchronized to raw and processed datasets. Positive pixels changed from
297,655 to 425,472 (162,333 added / 34,516 removed); this is a label change,
not a model-performance result. Labels remain provisional AI-assisted.

The 1,139-file hash audit verifies only 126 intended mask-copy changes.
All training negatives, validation/test data, images, splits, telemetry and
weights are unchanged. All 114 pairs in the revised bags and their manifest
hashes match; original-label and portable-dataset ZIPs pass CRC checks.
Prepared `bash scripts/train_corrected_annotations_gpu.sh` for Aritra to run
from `vision_training/`. Its offline label checks passed; it will use a new
run name, record the annotation revision and preserve the old checkpoint.
No training or test inference was started by the assistant. A six-frame
public-pretrained training-image probe was inspected and discarded during
annotation work, with no resulting prediction masks used in the final labels.

### 2026-11-17: crack-model presentation videos

Rendered the newly downloaded held-out `garden_surfaces_1548` bag with the
user-trained `unet_vgg16_robot_gpu_labels_v2_20261117_194634/best.pt` (epoch 22),
saved threshold 0.95 and fixed robot ROI. Original RGB and red predictions
appear side by side in an 86.87-second video and a 20-second 55–75 s excerpt.
Both are H.264 MP4, 1280 x 576, 15 fps, with playback following bag time.
They are under the run's `presentation_garden_1548/` directory with previews,
source-frame timestamps, checkpoint/ROI hashes and verification records.
Both complete files decode successfully; an encoded preview was inspected.

Added `scripts/render_crack_video.py` to stream directly from MCAP into FFmpeg,
including single MCAPs renamed by Google Drive, without extracted-image storage.
This is qualitative inference only; no new accuracy scores, training, label edits,
weight edits or bag deletions were performed.

### 2026-11-17: latest checkpoint tested against indoor tile/grout

Ran the corrected-label epoch-22 checkpoint on all 40 held-out corridor 1447
reference frames at its unchanged saved threshold 0.95 and fixed robot ROI.
39 frames had no predicted crack pixels; one frame at 17.03 s had 57 pixels,
visually on a black mark on a blue floor object, away from grout. No grout-line
predictions were observed in the four reviewed contact sheets. There were
zero components meeting the 150-pixel FP criterion and zero sampled moving
FP observations/metre over 7.9729 m (38 moving windows). These sampled,
provisional-reference results do not establish perfect grout rejection.

Saved exact predictions, overlays, counts, hashes and verification under the
run's `indoor_tile_grout_test/`. Added `scripts/evaluate_tile_grout.py`. Also
created an explicitly labeled 1-fps sampled indoor preview from the 40 saved
predictions; no original bag or further inference was needed for that video.
No training or annotation changes were performed for this test.

### 2026-11-17: smooth indoor grout-test video

Rendered the downloaded corridor 1447 source bag into a 39.27-second,
1280 x 576 H.264 MP4 at 15 fps (589 video frames across 1,178 source colour
messages). Used the same epoch-22 checkpoint, saved threshold 0.95 and ROI.
Saved in the run's `presentation_corridor_1447/`, with exact prediction masks,
CSV diagnostics, hashes and verification records. Full video decoding and
timing/mask checks passed; source RGB matches the retained test bag.

575 frames have no predicted pixels; 14 have small marks on the blue floor
object, with peak 111 pixels/frame and largest component 109 pixels. All
nonempty pairs were inspected, with no grout-line predictions observed.
No component reaches the 150-pixel criterion. These are 15-fps video diagnostics,
not a replacement for the fixed 1-Hz test metrics or a claim of perfect
generalization. No new training, label changes or bag deletion was performed.

### 2026-11-17: current-checkpoint quantitative test results

Evaluated the corrected-label epoch-22 checkpoint at saved threshold 0.95
on the fixed 70-frame test set (30 garden 1548, 40 corridor 1447; 10 positive,
60 negative frames). Overall Dice 0.3711, IoU 0.2278, precision 39.63%, recall
34.89%. Sampled FP component observations/metre: overall 0.8036, garden 1.3403,
corridor 0.0000. There are 16 moving-window FP observations over 19.9108 m.
Indoor has zero components reaching the 150-pixel cutoff and 57 predicted
pixels in one frame. Dice/IoU are N/A for the negative-only indoor subset.
Pixel-level outdoor crack segmentation remains limited.

Used the established fixed ROI, up-to-1-Hz cadence, 150-pixel components,
2-pixel reference tolerance and disjoint moving odometry windows. References
remain provisional AI-assisted annotations without independent human validation.
This run evaluated one checkpoint and did not start training or edit labels.

Saved metrics, CSVs, exact prediction masks, caption and verification under
the run's `current_model_test_results/`; presentation PNG/PDF copies are
`docs/figures/current_crack_model_results.*`. All 70 mask/count records and
metric formulas passed checks; 40 indoor predictions match the earlier test;
149 protected inputs/checkpoint hashes are unchanged. Added the repeatable
`scripts/evaluate_current_robot.py` evaluator.

### 2026-11-17: additional unseen indoor recording: crossing 1652

Rendered `crossing_slow_1652` with the current epoch-22 checkpoint, fixed
threshold 0.95 and ROI. This recording is absent from current crack-model
training/validation. Video: 88.53 s, 15 fps, 1,328 frames selected across 2,654
colour messages. All 1,328 exact prediction masks are empty, before any
150-pixel component filter. Full decoding, masks, timing and unchanged
checkpoint/ROI hashes passed checks.

Reviewed all 89 source/prediction samples across 8 sheets; intact tile/grout,
foam, wood, book and turning views, with no floor cracks observed. Sampled
candidate/assumed-negative false-alarm observations: 0 over 20.7191 m in 79
moving windows, hence 0.0000/m. Up-to-1-Hz sampling and disjoint one-second
odometry windows match the established observation-rate definition. This is
provisional AI review with no human-verified pixel references; Dice/IoU are
N/A, and the earlier 70-frame test remains separate. It supports rejection on
another recording, potentially the same floor, not accuracy on all floors.

Outputs: run `presentation_crossing_1652/`, with the standalone MP4, masks
and `indoor_inspection/` reports/CSVs/odometry/review images. Summary PNG/PDF:
`docs/figures/crossing_slow_1652_results.*`. Added the non-inference
`scripts/inspect_indoor_video.py` postprocessor. Original bag and training
data/weights are preserved; no training or annotation changes were performed.


## 4. Next steps

Crack model (Aritra, steps in `docs/crack_model.md`):
1. Annotate (about 120 crack frames, 150 negatives with indoor tile among them), so grout lines stop being detected as cracks.
2. Fine-tune on the GPU server with `finetune_robot.yaml` (Yamin runs it), export v2.
3. Test v1 and v2 on `garden_surfaces_1548` + `corridor_groundtruth_1447`: Dice, IoU, false positives per metre, in one table in `docs/crack_model.md`.
4. Cracks in 3D as `Detection3DArray` on `/crack_detection/hazards`.

Terrain (Yamin):
5. ~~Train and evaluate the terrain classifier~~ Done, see above. Publish `rgb_terrain_v1.onnx` as the GitHub release `terrain-model-v1`.
6. ~~Run the `rgb_terrain` node on a bag under ROS~~ Done by the team lead. Class mask for the costmap: done 11 Nov.
7. Run Aritra's fine-tune when his annotations are ready.
8. Optional: a `concrete` class from the concrete in `garden_surfaces_1536`; terrain on another day or in other light.

Dropped: the spare D435 home experiments (real robot bags exist and the arm pose is chosen, `docs/robot/arm_pose.md`), and our own depth hazard node (exists in `ground_demo/`).

## 5. Open questions

- Does the robot computer have a GPU? Decides whether the crack node runs on the robot CPU (about 5 fps measured on a laptop) or on a laptop on the robot network.
- No aligned depth in the bags. Either ask for `align_depth` in the lab bring-up or project colour pixels to depth ourselves (both `camera_info` + `/tf_static`).
- Licences of the public datasets for a public repo: we do not redistribute them, the scripts download them from the original source. Cite them in the report (citations are in `src/crackseg/data/sources.py`).

## 6. How to resume from scratch

```bash
git clone https://github.com/IFRoS-ELTE/silvanus-terrain-quality-mapping.git
cd silvanus-terrain-quality-mapping/vision_training
pip install -e ".[onnx,dev]"
python -m pytest
python scripts/download_data.py && python scripts/prepare_data.py
python scripts/train.py --config configs/smoke_cpu.yaml
```

Data and runs are not in git. Everything under `data/` is recreated by the two data scripts. Trained models should be copied to the shared drive; write the path here next to the results.
