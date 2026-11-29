# Crack model handoff (for Aritra)

Everything you need to take over the crack model, in the order you will need it. You own the crack model from here: measuring it on our bags, the gripper mask, annotation, fine-tuning, and running it in the ROS node. Yamin trained the first version (v1) and can answer questions about the training code; the history of how v1 was made is in `docs/vision_log.md`, but you do not need it to follow this page.

**Goal** (from the milestone list):

| Task | Done when |
|---|---|
| Model on our frames | Overlays from the cracked asphalt (`garden_surfaces_1548` 57-72 s, `_1618` 0-36 s) pushed, plus a short table: on how many frames it finds the cracks, and how many false alarms it gives on the indoor tile |
| Colour gripper mask | A mask PNG in the same style as `ground_demo/robot_mask_d435_gripper.png` (white = ground, black = robot), applied in the node; no boxes on the gripper in our bags |
| Annotation | A first set of our own frames labelled with crack masks, split by recording run |
| Fine-tune and export | The model retrained on our frames, exported to ONNX |
| Use the model in the node | The dark-pixel threshold replaced by the ONNX U-Net |
| Cracks in 3D | Each crack placed in 3D using the depth image, published as type `crack` in the format of `docs/schema.md` (step 8) |

---

## Step 0. Get the latest code and make your branch

Everything is merged into `main`, including your old branch. Start from a fresh `main`:

```bash
cd silvanus-terrain-quality-mapping
git switch main
git pull
git switch -c aritra-crack-model
```

Work and commit on `aritra-crack-model`, push it with `git push -u origin aritra-crack-model` (after the first time just `git push`), and open a pull request into `main` when a step is done. If `main` moves while you work and you want the new changes: `git fetch origin && git merge origin/main`. Never `--force`.

Your old branch `aritra-crack-detection` is merged and can be deleted on GitHub; do not continue on it.

## Step 1. Two environments

You need two separate setups, because ROS and the training code have different dependencies.

**A. ROS 2 Jazzy** (what you already use for the node). Needed for extracting frames from bags and for running the node.

**B. Python for the model** (`vision_training/`, plain Python + PyTorch, no ROS):

```bash
cd vision_training
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[onnx,dev]"
python -m pytest            # should end with "17 passed"
```

Measuring the model (step 4), making the mask (step 3), and fine-tuning
(step 7) can run on a laptop CPU. A GPU is faster. Step 7 also includes
the CPU configuration and launcher used on Aritra's laptop.

## Step 2. Get the model files and the frames

**Model v1.** Download from the GitHub release `crack-model-v1` (repository page, Releases on the right; if it is not there yet, ask Yamin) and put the files in `vision_training/models/`:

| File | Use | sha256 |
|---|---|---|
| `crack_unet16_v1.onnx` | the ROS node | `f79243ee83f28d0842fa4ae0093a0028caa608eab2c09b296ba68d89c318e540` |
| `crack_unet16_v1.pt` | PyTorch weights, for measuring and fine-tuning | `cf4b60381f7ea9fcd7850a587c14fe1a8965fb447f01adb79aa18c0b5ba4f608` |
| `crack_unet16_v1.json` | threshold and input normalisation; already in git | |

Check with `sha256sum vision_training/models/*.onnx vision_training/models/*.pt`.

**Frames.** Bags are on the shared drive (link in `docs/DATA.md`). Extract colour frames in your ROS environment, 2 per second, into `frames/` at the repo root (ignored by git):

```bash
source /opt/ros/jazzy/setup.bash
python3 tools/bag_to_images.py <bags>/garden_surfaces_1618 --out frames/garden_surfaces_1618 --fps 2
python3 tools/bag_to_images.py <bags>/garden_surfaces_1548 --out frames/garden_surfaces_1548 --fps 2
python3 tools/bag_to_images.py <bags>/garden_surfaces_1628 --out frames/garden_surfaces_1628 --fps 2
python3 tools/bag_to_images.py <bags>/corridor_book_1338_indoor --out frames/corridor_book_1338_indoor --fps 2
```

File names are `<bag>_<index>_<seconds>.png`, so the bag time of every frame is in its name. Keep `index.csv` from each folder.

## Step 3. The gripper mask

A bit of the gripper is visible at the bottom of every colour frame. **Mask it, do not crop it.**

- Cropping changes pixel coordinates, so the 3D step (step 8) would need corrected camera intrinsics, and the gripper is not a full-width band, so a crop throws away ground that is fine.
- With a mask the model runs on the full 640x480 frame and the crack probability is set to zero under the mask. No box can ever appear on the gripper, and pixel coordinates stay valid for 3D.

The existing `ground_demo/robot_mask_d435_gripper.png` is for the **depth** image (848x480). It cannot be resized for colour: the D435 colour and depth sensors have different fields of view, so the gripper sits in a different place. Make a colour mask with:

```bash
cd vision_training
python scripts/make_robot_mask.py \
    --frames ../frames/garden_surfaces_1618 ../frames/garden_surfaces_1628 ../frames/corridor_book_1338_indoor \
    --out models/robot_mask_color.png
```

It finds the pixels that stay the same across many frames from different bags (the gripper does not move in the image, the ground does), keeps only the regions touching the bottom edge, and adds an 8 px safety margin because the arm shakes while driving. **Look at `models/robot_mask_color_preview.png`**: the red area must cover all of the gripper and not much more. Use frames from at least three bags with different ground; frames that all show plain asphalt make the mask too big.

If the automatic result looks wrong, block a strip instead, for example the bottom 60 rows:

```bash
python scripts/make_robot_mask.py --frames ../frames/garden_surfaces_1618 --out models/robot_mask_color.png --bottom-rows 60
```

The mask is a normal PNG; touch it up in any paint program if needed (white = ground, black = robot). Commit it (`git add vision_training/models/robot_mask_color.png`, it is small). If the arm pose ever changes, the mask has to be made again.

## Step 4. Measure v1 on our frames (no training)

This answers "how good is the public-data model on our robot?" and gives the first table.

Copy the frames inside the cracked asphalt time ranges (`1618` 0-36 s, `1548` 57-72 s) into `frames/cracked/`, and plain tile frames from `corridor_book_1338_indoor` into `frames/tile/`. Then:

```bash
cd vision_training
python scripts/predict.py --checkpoint models/crack_unet16_v1.pt --images ../frames/cracked --mask models/robot_mask_color.png
python scripts/predict.py --checkpoint models/crack_unet16_v1.pt --images ../frames/tile    --mask models/robot_mask_color.png
```

Each run prints `N frames, crack found in M`, and writes `frames/<folder>_pred/` with an overlay per frame (crack pixels in red, robot area darkened) and `summary.csv`. A frame counts as "crack found" with at least 150 crack pixels (`--min-pixels` to change).

- Cracked folder: M / N = **detection rate**.
- Tile folder: every frame with a crack found is a **false alarm**.

Put the two numbers and 4 to 6 overlays (good ones and bad ones) into a short section in `docs/PROGRESS.md`.

What to expect: v1 was trained only on close-up public photos of cracks. On our camera (0.7 to 0.9 m high, tilted, 640x480) wide asphalt cracks near the robot should be found; thin and far cracks will be missed, and tile grout lines, painted lines and sharp shadows may give false alarms. These failures are exactly what the annotation in step 6 fixes.

## Step 5. Put the model in the ROS node

Changes in `src/crack_detection/`:

1. **Wrapper.** Copy `vision_training/deploy/crack_onnx.py` to `src/crack_detection/crack_detection/crack_onnx.py`. It only needs numpy and onnxruntime, and already handles the three things that are easy to get wrong: BGR input from cv_bridge (the model wants RGB), the input normalisation, and padding the size to a multiple of 16.
2. **Model files in the package.** The Dockerfile only copies `src/`, so the model must live inside the package. Copy `crack_unet16_v1.onnx`, `crack_unet16_v1.json` and `robot_mask_color.png` to `src/crack_detection/models/`, and install them in `setup.py`:
   ```python
   ('share/' + package_name + '/models', glob('models/*')),
   ```
   The `.onnx` is ignored by git, which is fine: it is in the Docker build context as long as the file is on disk when you build.
3. **Dependency.** In the Dockerfile, after the apt install: `RUN pip3 install --break-system-packages onnxruntime` (Ubuntu 24.04 needs that flag; the robot has no internet, so it must be in the image).
4. **Topic.** On the robot the colour topic is `/camera/camera/color/image_raw`, not `/camera/color/image_raw`. Change the default in the node and the launch file.
5. **Inference in the callback**, replacing `detect_cracks`:
   ```python
   from ament_index_python.packages import get_package_share_directory
   from crack_detection.crack_onnx import CrackSegmenter, load_ground_mask

   models = Path(get_package_share_directory('crack_detection')) / 'models'
   self.seg = CrackSegmenter(models / 'crack_unet16_v1.onnx', num_threads=2)
   self.ground = load_ground_mask(models / 'robot_mask_color.png', 640, 480)

   # in on_image:
   frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
   prob, mask = self.seg.predict(frame, bgr=True, ground_mask=self.ground)

   n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
   boxes = []
   for i in range(1, n):
       x, y, w, h, area = stats[i]
       if area < 150:      # same minimum as predict.py; tune on the bags
           continue
       boxes.append({'x': int(x), 'y': int(y), 'width': int(w), 'height': int(h),
                     'area': float(area), 'score': round(float(prob[labels == i].mean()), 3)})
   ```
   Keep the JSON on `/crack_detection/detections` and the debug image exactly as they are now (`docs/schema.md`).
6. **Rate.** One inference takes about 0.2 s on a laptop CPU, so the node cannot keep up with 30 Hz. Subscribe with queue depth 1 so old frames are dropped, and process whatever frame is newest. At 0.3 m/s the robot moves about 7 cm between inferences; the camera sees each spot for about 4 s before the wheels reach it, so every crack is still seen many times. Add the measured inference time to the log output once per few seconds.

Test with `ros2 bag play <bags>/garden_surfaces_1618` and RViz on `/crack_detection/debug_image`: boxes on the cracks, none on the gripper.

## Step 6. Annotate

**Which frames.** From the extracted folders: frames with cracks (the cracked asphalt ranges, plus any other cracks you see), and on purpose frames that look like cracks but are not (tile grout, painted lines, drains, kerb edges, leaves, shadows). Target: about 120 frames with cracks and about 150 without. The step 4 overlays show where v1 fails; label those first.

**How.** CVAT or Label Studio, one class `crack`, brush. Paint the crack as you see it, a few pixels wide; do not paint the whole dark area around it. Never paint anything on the gripper. Export as segmentation masks: one PNG per frame, same size as the frame, white (255) on crack pixels, black elsewhere, named `<frame>_mask.png`. Rename if the tool uses other names. Frames without cracks need **no** mask file; a frame without a mask is counted as "no crack".

**Automatic drafts.** To avoid painting every crack from scratch, use the
released ONNX model to create editable masks, then correct them in CVAT.
From the repository root, with a Python environment containing numpy,
Pillow and onnxruntime:

```bash
python tools/auto_annotate_cracks.py \
    --images frames/annotation_batch_01_1618/images \
    --model vision_training/models/crack_unet16_v1.onnx \
    --out frames/annotation_batch_01_1618/auto_drafts
```

The output includes `cvat_auto_annotations.zip`, binary PNG masks, red
overlays, a preview, and model/settings provenance. In the existing task
with the same image filenames and a `crack` label, choose **Actions → Upload
annotations → CVAT 1.1** and select the annotation ZIP. Export any existing
manual annotations first: importing can replace them. Correct missed cracks
and false marks, save, and export the corrected segmentation masks. The
script uses the colour robot mask and the model's released threshold; it
does not apply the straight-line or height-step filters. It requires a new
output directory to avoid overwriting corrections.

These are **unreviewed model predictions**, kept under `frames/`, outside
the training dataset. Review every draft before accepting it as a label;
do not score a model against its own predictions as test ground truth.

**Local AI-assisted workflow (11 November 2026).** Aritra requested that
the assistant handle annotation locally, without CVAT. The first batch is
30 full-size frames from `garden_surfaces_1618`, 0.000–35.081 s, assigned
to training. All original/draft and original/refined pairs were visually
screened by the assistant. The labels use v1 predictions with 0.80 seed
probability, connected growth to 0.35, and removal of components under 8
pixels; the colour robot mask remains applied. This recovers some weaker
pixels but still misses parts of thin cracks. These are AI-assisted labels
for training experiments, not independently human-verified ground truth.

`tools/auto_annotate_cracks.py --low-threshold 0.35 --min-component-pixels 8`
enables this optional refinement. After screening every original/overlay
pair, `tools/package_crack_training_labels.py` puts the selected images and
matching binary masks into `vision_training/data/raw/robot/<bag>/`, retains
the source index, and writes `annotation_manifest.csv` and
`label_provenance.json`. It requires a bag explicitly assigned to `train`
in `splits.yaml` and preserves any existing output. No CVAT export or
upload is required for this workflow.

The first batch's self-contained backup is
`frames/annotation_batch_01_1618/garden_surfaces_1618_ai_training.zip`.
It contains `robot/splits.yaml` and the 30 image/mask pairs with provenance.
Keep this backup, the extracted frames, and access to the original shared
recording before removing the large local bag.

The second batch is `corridor_book_1434_indoor_books`: all 34 colour frames
sampled at 1 fps from 0.000–33.082 s. The assistant inspected every original
image and found no visible cracks. Explicit all-black masks keep tile grout,
scuffs, shadows, books and the gripper as background. These negative labels
were made from visual inspection, without using the crack model's predictions.
The packager accepts this separate provenance type, verifies that every
background mask is empty, and still restricts the output to training bags.
The backup is
`frames/annotation_batch_02_1434/corridor_book_1434_indoor_books_ai_training.zip`.

The third batch is `garden_surfaces_1628`: 178 colour frames extracted at
2 fps, with 84 accepted for training. It contains 33 positive asphalt frames
from 68.754–86.834 s and 51 visually screened negatives from the rubber
path, wood chips and grass/dirt, sampled at about 1 fps. Concrete/asphalt
transition views, the obscured tail and four poor positive drafts around
83–85 s were excluded. Positive masks use the same seeded v1 refinement
as batch 1; an asphalt-specific colour rule removes candidate pixels on
leaves and vegetation. The rule is recorded in the provenance and is not
enabled in the model's normal inference. Negative masks are explicitly
empty, with their per-frame source distinguished from the model-assisted
positives. Fine crack detail remains approximate.

Drive renamed this recording's MCAP to `garden_surfaces_1628_0-001.mcap`,
while its metadata expects `garden_surfaces_1628_0.mcap`. Extraction used
a temporary symlink view to read it, without modifying or duplicating the
4.4 GiB source. The batch backup is
`frames/annotation_batch_03_1628/garden_surfaces_1628_ai_training.zip`.

| Training bag | Crack-positive frames | Negative frames | Label source |
|---|---:|---:|---|
| `garden_surfaces_1618` | 30 | 0 | Refined v1 predictions, AI visual screening |
| `corridor_book_1434_indoor_books` | 0 | 34 | AI visual background annotation, explicit empty masks |
| `garden_surfaces_1628` | 33 | 51 | Model-assisted positives and AI visual background masks |
| Total so far | 63 | 85 | No independent human verification claimed |

All three planned training bags now have an initial batch. More selected
training frames are still needed to reach the original annotation target.
Validation and test references must be assembled independently of the
predictions being scored; the training-label packager rejects those bags.

The fourth batch is `garden_surfaces_1607`, assigned to **validation**.
Extracted 88 original colour PNGs at 2 fps, 0.000–43.658 s; colour recording
stops before the end of the bag. Selected five clear positive asphalt
frames (0.000 and 4.529–6.030 s) and 27 negative grass/dirt and rubber-path
frames (10.033–32.083 and 36.152–39.154 s). Near-stationary duplicate
positive views, blurred frames and surface transitions were excluded.

For this bag the assistant supplied crack-branch waypoints directly from
the original RGB images, without loading v1 or v2. The new helper
`tools/annotate_crack_references.py` follows local grayscale contrast within
5 pixels of each supplied segment and rasterises approximate per-trace
widths. Foreground leaf/twig exclusions and the colour robot ROI are
applied. All selected originals and positive overlays were visually
screened; negatives have explicit empty masks. Waypoints, settings,
timestamps and hashes are retained alongside the image/mask pairs in
`vision_training/data/raw/robot/garden_surfaces_1607/`.

These are **provisional AI reference labels**, independent of crack-model
predictions but not independently human-verified ground truth. Fine
branches and exact borders may remain imperfect. Any diagnostic scores
against them must disclose the AI reference source; human verification is
still needed for definitive ground-truth claims. The reference helper
only packages explicitly assigned validation/test bags, requires a visual
review declaration, and rejects model-sourced labels. The training helper
continues to reject validation/test bags.

| Validation bag | Crack-positive frames | Negative frames | Label source |
|---|---:|---:|---|
| `garden_surfaces_1607` | 5 | 27 | AI visual traces and empty background masks; no crack-model predictions |
| `corridor_book_1338_indoor` | 0 | 32 | AI visual tile/grout background annotation; explicit empty masks |
| Total so far | 5 | 59 | Provisional AI references; no human verification claimed |

Backup: `frames/annotation_batch_04_1607/garden_surfaces_1607_ai_reference.zip`
(17.5 MiB).

The fifth batch is `corridor_book_1338_indoor`, also assigned to validation.
Extracted 34 original 640x480 colour PNGs at 1 fps, 0.000–33.148 s. The
assistant visually inspected every sampled original: intact tile and
grout, small marks, shadows and the robot; no visible genuine cracks.
Two blurred views at 31.146 and 32.147 s were excluded, leaving 32 explicit
all-black masks. No crack-model predictions or crack-path refinement were
used for these background labels. The reference helper records this
background-only method separately from the positive tracing method.
These remain provisional AI references without human verification.

Saved the pairs and provenance in
`vision_training/data/raw/robot/corridor_book_1338_indoor/`. Review sheets
and selected originals are in `frames/annotation_batch_05_1338/`; backup:
`frames/annotation_batch_05_1338/corridor_book_1338_indoor_ai_reference.zip`
(8.2 MiB). All 34 extracted frames, including the two excluded views, are
retained separately. The raw downloaded recording is unchanged.

The real robot converter and split assignment were checked: 148 training
frames and 64 validation frames, with every bag kept in its planned split.
Existing training and garden 1607 image/mask hashes still match their
provenance. No v2 training or new accuracy measurements have been run.
The sixth batch is `garden_surfaces_1548`, explicitly assigned to **test**.
Extracted 174 original 640x480 colour PNGs at 2 fps, 0.000–86.736 s. The
first reference subset contains ten crack-positive asphalt views at
0.000, 57.114, 58.115, 60.117, 62.118, 64.119, 65.131, 66.154, 68.156 and
70.157 s, plus 20 grass/dirt negatives sampled about every 2 s from
14.050–52.111 s. Inspection also found cracks outside the documented
57–72 s range. Late asphalt candidates at 78.163 and 80.164 s were too
blurred for reliable tracing and were excluded, rather than labelled
negative. All unselected originals remain outside the reference dataset.

No v1/v2 predictions were used for selection or annotation. The assistant
supplied visual branch paths and reviewed every selected original and
positive overlay. Nine positives retain dense waypoints with 5-pixel
image-contrast search corridors. The corrected 66.154 s view uses an
optional continuous path corridor: coarse guide points constrain the
search without pinning every intermediate pixel, with per-trace radii
recorded in the specification and endpoints snapped within 7 pixels.
Foreground leaf/twig exclusions and the colour ground ROI remain applied.
Exact widths and fine branches are approximate. These are provisional AI
test references, without independent human verification, and cover the
selected frames rather than the entire bag.

Saved 30 image/mask pairs and provenance in
`vision_training/data/raw/robot/garden_surfaces_1548/`. Final original/red
overlay review pairs are `frames/annotation_batch_06_1548/review/positive_01.jpg`
through `positive_10.jpg`; negatives have explicit empty masks. Superseded
drafts are kept separately. Backup:
`frames/annotation_batch_06_1548/garden_surfaces_1548_ai_reference.zip`
(16.7 MiB), verified against every packaged file and by ZIP CRC.

The backup also retains all 4,344 `/odom` samples, their provenance and
the source bag metadata for later distance-based evaluation. The stored
cumulative XY distance is raw and unfiltered. Future FP-per-metre
calculations must use detections and trajectory intervals with matching
evaluation coverage; dividing subset detections by the full recording's
distance would be incorrect. No new Dice, IoU or FP-per-metre measurement
has been computed.

| Test reference bag | Crack-positive frames | Negative frames | Label source |
|---|---:|---:|---|
| `garden_surfaces_1548` | 10 | 20 | Provisional AI visual traces/background labels; no crack-model predictions |
| `corridor_groundtruth_1447` | 0 | 40 | AI visual tile/object background annotation; explicit empty masks |
| Total so far | 10 | 60 | Provisional AI references; no human verification claimed |

The seventh batch is `corridor_groundtruth_1447`, also assigned to test.
Extracted 40 original 640x480 colour PNGs at 1 fps, 0.000–39.048 s, from
1,178 colour messages. The assistant inspected all 40 sampled originals:
intact tile and grout, foam blocks/strips, wooden blocks, small floor marks,
object edges, shadows and the robot; no visible pavement cracks. All 40
samples are retained with explicit all-black crack masks. No crack-model
predictions, crack tracing or image-path refinement were used. The
`groundtruth` bag name refers to measured obstacles described in
`docs/DATA.md`; these crack references remain AI visual labels without
independent human verification.

Saved the image/mask pairs and provenance in
`vision_training/data/raw/robot/corridor_groundtruth_1447/`. Review sheets
are `frames/annotation_batch_07_1447/review/negative_01.jpg` through
`negative_07.jpg`. Backup:
`frames/annotation_batch_07_1447/corridor_groundtruth_1447_ai_reference.zip`
(9.2 MiB), with frame timestamps, reference specification, manifest,
provenance, all 2,000 `/odom` samples and source metadata. ZIP CRC and every
archived dataset file were verified. Odometry timestamps cover the full
sampled-frame interval; raw cumulative XY distance remains unfiltered.
Future FP-per-metre reporting still needs a defined counting protocol and
matching detection/trajectory coverage. No model-accuracy result has been
computed during annotation.

The real converter now retains 148 training, 64 validation and 70 test
frames, with every bag in its planned split. All earlier image/mask hashes
still match; the updated helper also reproduces all 32 garden 1607 masks
exactly in its original tracing mode. The raw 1548 and 1447 recordings are
unchanged and remain locally.

All seven planned bags now have an **initial** annotation batch. The
training subset is still 63 positive and 85 negative frames, below the
original approximate target of 120 positive and 150 negative training
frames. Next: review mask quality and expand the training selection within
the training bags before fine-tuning; validation/test bags retain their
fixed roles. CPU setup is ready for Aritra to launch his own run. The
assistant-started run was stopped and archived; it is not used for results.
User-run training, export and the v1/v2 comparison remain pending.

**Where.** One folder per bag:

```
vision_training/data/raw/robot/
  garden_surfaces_1618/        garden_surfaces_1618_0012_6.0.png
                               garden_surfaces_1618_0012_6.0_mask.png
                               garden_surfaces_1618_0013_6.5.png      (no mask = no crack)
  garden_surfaces_1548/        ...
  corridor_book_1338_indoor/   ...
  splits.yaml
```

`data/` is not in git, so also upload the annotated folders to the shared drive.

**Split by bag, never by frame.** Two frames half a second apart show the same crack, so a frame-level split puts the same crack in train and test and the score comes out far too high. `splits.yaml` says which bag goes where:

```yaml
garden_surfaces_1618: train
garden_surfaces_1628: train
corridor_book_1434_indoor_books: train
garden_surfaces_1607: val
corridor_book_1338_indoor: val
garden_surfaces_1548: test       # cracked asphalt the model never trains on
corridor_groundtruth_1447: test  # tile, for false alarms
```

## Step 7. Fine-tune, evaluate, export (on the GPU)

```bash
cd vision_training
python scripts/download_data.py && python scripts/prepare_data.py   # public data + data/raw/robot, prints a split table
python scripts/train.py --config configs/finetune_robot.yaml
python scripts/evaluate.py --checkpoint runs/<run>/best.pt --split test --sources robot
python scripts/export_onnx.py --checkpoint runs/<run>/best.pt --name crack_unet16_v2
```

Check the split table that `prepare_data.py` prints: every bag must be in the split you put it in, and the test split must have both crack frames and tile frames.

`configs/finetune_robot.yaml` starts from `models/crack_unet16_v1.pt`, keeps the public images in the training mix so the model does not forget them, and validates and tests on robot frames only.

**Local CPU setup (11 November 2026).** Aritra chose CPU training on the
Core i5-13420H laptop. `configs/finetune_robot_cpu.yaml` preserves the
model, public/robot mix, 256-pixel crops, learning rate and 60-epoch limit;
it sets `device: cpu`, batch size 4, two data-loading workers and AMP off.
The launcher uses the project virtual environment, defaults to four
compute threads, and removes ROS Python overlays from the child environment:

```bash
cd vision_training
bash scripts/train_cpu.sh
```

CPU PyTorch 2.12.1 and torchvision 0.27.1 were installed from the official
CPU wheel index. The existing v1 checkpoint was found at
`/home/aritra-das/Desktop/model_crack/crack_unet16_v1.pt`, verified against
the recorded SHA256 above and copied to `models/`. DeepCrack and CrackForest
were downloaded from the configured source URLs. The prepared mix contains
490 training images (342 public, 148 robot), with 64 robot validation
images; all 70 robot test images remain held out. There are 937 processed
samples in total, including public validation/test and 12 unused DeepCrack
crops excluded for overlap with public test groups.

A synthetic compatibility check, 14 model/data/metric tests and a two-batch
pipeline check passed during setup. The assistant also started a full run
when Aritra intended setup only. On clarification it was stopped after ten
completed epochs and archived with the setup runs under
`vision_training/runs/assistant_stopped/`. Those checkpoints are not the
user's training results and are not used by the manual workflow. The v1
starting checkpoint and all image/mask datasets remain unchanged.

**Aritra starts training himself** with the command above. It creates a
fresh run from v1. Once that command finishes, he runs:

```bash
bash scripts/finish_cpu_run.sh runs/<YOUR_NEW_RUN_FOLDER>
```

The second command exports v2 ONNX/JSON, compares v1 and the user-trained
v2 on both test bags, and writes a small overall comparison table,
per-bag table, CSVs for figures and complete protocol/hashes under the
user run's `comparison_v1_v2/`. It appends the comparison to this document.
It rejects archived assistant-started checkpoints, unfinished training and
existing result outputs. No training, export or model comparison is started
automatically by setup.

The comparison counts **FP component observations per evaluated metre**:
8-connected components of at least 150 pixels, with no reference crack
within 2 pixels, at up to 1 evaluated frame/second. Repeated frame
observations are counted; unique physical hazards are not tracked. Raw XY
odometry is integrated over disjoint windows capped at one second around
selected frames; unobserved gaps and windows travelling under 0.01 m are
excluded from FP/m. Both models use the same frames, ROI and coverage and
retain their validation-selected thresholds. Dice/IoU use all thresholded
ground pixels; per-bag overlap scores are N/A when no positive reference
pixels exist. AI reference origin and this counting definition are included
in generated reports. Six synthetic calculation tests and a data-only
coverage check passed; no model inference was run for those new checks.

Full manual instructions: `vision_training/CPU_RUN_GUIDE.md`. Setup and
frozen dependency versions are under `vision_training/runs/cpu_setup/`.
Training remains stopped until Aritra runs the launch command himself.

Then rerun step 4 with `runs/<run>/best.pt` on the test bag frames, and put the v1 and v2 numbers side by side in `docs/PROGRESS.md`. The difference is what our annotation bought. Swap `crack_unet16_v2.onnx` and its `.json` into the node (step 5.2) and share both files the same way as v1.

### Pretrained VGG16 alternative prepared on 17 November 2026

At Aritra's request, a separate crack-trained U-Net VGG16 checkpoint from
[khanhha/crack_segmentation](https://github.com/khanhha/crack_segmentation)
was downloaded and imported for CPU fine-tuning. Source commit:
`e924b6a3632134848b993c68e7295b1aae92ce28`; original checkpoint 117,241,281
bytes, SHA-256 `b37880c241dc516f486f75d9aa63fe55f8f6c80b1d212b324eaf6bda7450d293`.
Files are in `vision_training/models/khanhha_unet_vgg16_{original,pretrained}.pt`.
The imported checkpoint preserves every learned tensor. No source Dice is
supplied by that checkpoint, so none is reported as an initialization metric.

The separate `configs/finetune_vgg16_cpu.yaml` uses only the existing 148 robot
training frames, with the same 64 robot validation frames and test bags held out.
Its 29.3M-parameter model freezes the encoder and fine-tunes the 14.6M-parameter
decoder: CPU, batch 2, crop 256, learning rate 0.00005, maximum 30 epochs,
early stopping after 10 non-improving validation epochs. The new experiment
applies the colour ground ROI to validation metrics and loss; configs without
that setting retain the old full-frame behavior. Existing masks and prior
training results were not modified. The references remain provisional AI labels,
including the known imperfect validation traces; switching models does not
correct annotations or establish grout rejection on this camera.

Start manually from `vision_training/`:

```bash
bash scripts/train_vgg16_cpu.sh
```

Setup strictly loaded all 76 weight tensors, verified output equality with the
pinned upstream model on a synthetic tensor, checked full 640x480 synthetic CPU
output and passed 23 model/ROI/data tests. No optimizer step, dataset model
evaluation, training or export was run. Reports and frozen package versions are
under `runs/vgg16_setup/`; see [VGG16_CPU_GUIDE.md](../vision_training/VGG16_CPU_GUIDE.md).
This is an additional candidate, not a measured improvement over v1/v2.

The subsequent GPU setup upgraded the same environment to CUDA-enabled
PyTorch 2.12.1 / torchvision 0.27.1 and added
`bash scripts/train_vgg16_gpu.sh` (CUDA, batch 4, AMP; same data and 30-epoch
limit). Its readiness check currently stops before training because the NVIDIA
kernel driver is unavailable. Aritra must finish the administrator driver
installation and reboot first; see
[VGG16_GPU_GUIDE.md](../vision_training/VGG16_GPU_GUIDE.md). No GPU training or
accuracy comparison was run during setup.

### Completed user GPU run: 17 November 2026 (validation only)

Aritra completed `unet_vgg16_robot_gpu_20261117_172338` on CUDA. The saved
GPU readiness report and a host GPU check identify the RTX 4060 Laptop GPU
with driver 595.99.02. Training finished normally after 15 epochs, with early
stopping after 10 epochs without improving validation Dice. Mean epoch time
was 15.0 seconds; the complete run took approximately four minutes.

The best checkpoint is
`vision_training/runs/unet_vgg16_robot_gpu_20261117_172338/best.pt`, epoch 5,
SHA-256 `58ee427fc6c4ef74b743b327a0bec01ea24df89aa3d78a1568d6cff1de817f63`.

| Validation checkpoint | Dice | IoU | F1, 2 px tolerance | Precision | Recall | Threshold |
|---|---:|---:|---:|---:|---:|---:|
| Fine-tuned VGG16, epoch 5 | 0.4171 | 0.2635 | 0.6038 | 0.3938 | 0.4433 | 0.60 |

These are the checkpoint's saved metrics, checked against the training history;
no new model evaluation was launched for this inspection. They cover 64 robot
validation frames (5 positive, 59 negative), use the colour ground ROI and rely
on the existing provisional AI references. Loss decreased while validation
Dice stayed around 0.40–0.42. Further training alone is not established as a
remedy. The earlier small-U-Net score used different ROI conditions and must
not be treated as a directly comparable baseline. This table does not establish
tile-grout rejection and is not the requested held-out v1/v2 Dice/IoU/FP-per-metre
comparison; the GPU run folder has no saved test comparison yet.

### Validation annotation revision 2: 17 November 2026

At Aritra's request, the five positive `garden_surfaces_1607` validation masks
were rechecked against original RGB pixels and enlarged source/boundary figures.
The review corrected misplaced fork paths, separated an incorrectly connected
right-hand branch, added missing visible segments and used local image contrast
to determine supported widths/gaps. All 59 validation negatives (27 garden,
32 indoor tile) were screened again and remain empty; intact grout, vegetation
and the kerb joint remain background.

The five raw masks and five processed counterparts were replaced. Matching
batch masks, overlays, manifests and provenance were synchronized. Fingerprints
of 1,130 original robot dataset files confirmed that only those ten mask files
changed; robot training/test images and masks, source RGB images and split/index
files are unchanged. Four reference-rendering tests passed; all masks are binary
0/255 at 640x480 and respect the ground ROI. The trained VGG16 checkpoint hash
is unchanged.

Final visual comparison:
`frames/annotation_batch_04_1607/revision_20261117_v2/review_final/`.
The revision folder contains its guide, per-image changes, old-label backup
`before_revision_masks_and_metadata.zip`, and a portable updated dataset
`garden_surfaces_1607_ai_reference_v2_20261117.zip` (17.5 MiB).
The raw bag's `annotation_revision.json` and
`data/processed/annotation_revisions/garden_surfaces_1607_20261117_v2.json`
identify the active references as `garden_surfaces_1607_val_ref_v2_20261117`.

These remain provisional AI-reviewed labels, with faint/occluded regions
explicitly listed in the trace specification. No crack-model outputs were used
to draw this revision; the reviewer had seen earlier predictions/results and
was not blinded. They are not independently human-verified ground truth.
The saved validation table above (Dice 0.4171) used revision 1, whose masks are
preserved in the backup. It must not be compared with revised-label scores as
evidence of a model improvement. A reference-version notice was added beside
the existing checkpoint. No new training, model inference or score calculation
was launched for this annotation revision.

### Re-evaluation against validation reference revision 2

Aritra re-evaluated the existing epoch-5 GPU VGG16 checkpoint on the same 64
validation frames, with the same ground ROI and saved threshold 0.60. The
checkpoint SHA-256 remains
`58ee427fc6c4ef74b743b327a0bec01ea24df89aa3d78a1568d6cff1de817f63`.
Only the validation-reference version differs from the original training score.

| Validation metric | Reference revision 1 | Reference revision 2 |
|---|---:|---:|
| Dice | 0.4171 | 0.5497 |
| IoU | 0.2635 | 0.3790 |
| Pixel precision | 0.3938 | 0.5809 |
| Pixel recall | 0.4433 | 0.5217 |
| F1, 2 px tolerance | 0.6038 | 0.6997 |

This is a reference-version comparison for one unchanged model, not a v1/v2
model improvement table. Scores still rely on provisional AI references.

All 32 indoor validation frames have zero predicted crack pixels inside the
ground ROI at threshold 0.60. Of 27 garden negatives, 21 have zero and six have
some predicted pixels. These are any-pixel frame checks, not 150-pixel alarms,
component observations or FP per metre. Positive overlays show main cracks
detected with many fine branches partly or entirely missed.

The saved results are in
`vision_training/runs/unet_vgg16_robot_gpu_20261117_172338/eval_val/`.
`reference_revision_inspection.json` records checkpoint/mask hashes and bag
counts; `SCORING_NOTES.md` explains the empty-mask convention and misleading
`worst_0.000_*corridor*` preview filenames. No new model execution or training
was launched during inspection. The held-out test-bag comparison remains
pending, including checking the test reference masks before interpreting it.

### Test references rechecked before the VGG16 comparison (17 November 2026)

The ten positive `garden_surfaces_1548` test masks were rechecked using original
RGB pixels, enlarged coordinate figures and local intensity profiles. Changes
correct shifted guide paths and fork routing, add visible branches, narrow
leaf/foreground exclusions and replace fixed pen strokes with contrast-supported
widths. Positive pixels changed from 47,404 to 67,235. The 20 garden and 40
corridor negatives were visually screened again and retained as background;
grout, objects and vegetation remain background.

Reference revision: `garden_surfaces_1548_test_ref_v2_20261117`. These are still
provisional AI references with uncertain borders, not human-verified ground
truth. No learned predictions or new test comparison scores were used to edit
the labels; the reviewer had seen earlier model results and was not blinded.
Uncertain regions and occlusions are recorded in `trace_spec.json`.

The revision directory is
`frames/annotation_batch_06_1548/revision_20261117_v2/`. It retains the original
masks/metadata ZIP, final source/reference review figures, source trace spec,
updated portable dataset ZIP and application audit. Raw/processed masks and
manifests match. Hash checks cover 1,136 dataset/telemetry files: only the ten
positive raw masks and their ten processed copies changed. Training/validation
data, splits, original images and odometry are unchanged. Both model checkpoint
hashes are unchanged; previous results remain tied to their original references.

The next user-run command is:

```bash
cd /home/aritra-das/workspaces/silvanus-terrain-quality-mapping/vision_training
bash scripts/compare_v1_vgg16_gpu.sh runs/unet_vgg16_robot_gpu_20261117_172338
```

It compares original v1 with the epoch-5 VGG16 candidate on CUDA, preserving
each checkpoint's saved threshold. This is a comparison of systems with
different architectures/initialization. It saves tables, CSVs, hashes and the
FP observation protocol under the run's `comparison_v1_vgg16_test_ref_v2/`
folder, then appends the overall table here. Both models use the same frozen
test references. The input-only check passed: 30 garden frames / 11.9379 m and
40 corridor frames / 7.9729 m of eligible sampled windows. Corridor Dice/IoU
will be N/A because its references have no positive pixels. Ten annotation and
odometry/metric helper tests passed. The assistant has not executed the model
comparison, started training or exported a model during this revision.

## Step 8. Cracks in 3D

The bags have **no aligned depth** topic, so a colour pixel cannot simply be looked up in the depth image. For each crack component:

1. Take its pixels in the colour image.
2. Map them to the depth image: back-project candidate depths through the colour `camera_info`, transform with the colour-to-depth transform from `/tf_static`, project with the depth `camera_info`. Simpler alternative: project every valid depth pixel into the colour image once per frame (depth → 3D → colour frame → colour pixel) and keep, for each colour pixel, the 3D point that lands there.
3. Use the median 3D point of the crack pixels as its position and the extent of the points as length and width.
4. Publish the same way the depth node publishes bumps and holes, so the fusion side can treat all hazards alike: a `vision_msgs/Detection3DArray`, one `Detection3D` per crack, `class_id` `"crack"`, centre and size in metres, header frame = the camera frame the points are in, stamp = the image stamp. Fusion transforms it to `map` and writes it to `hazards.json` with type `crack`. Use a new topic `/crack_detection/hazards`, keep `/crack_detection/detections` (2D boxes) as it is, and add the new topic to the table in `docs/schema.md` (tell Praveen, the fusion side reads that file).

Praveen's `ground_demo/ground_hazard_node.py` already turns depth pixels into 3D points with `camera_info` and fills `Detection3DArray`; copy its approach. Note from it: camera topics are BEST_EFFORT, subscribe with `qos_profile_sensor_data` or you silently receive nothing.

If the lab can enable `align_depth` in the camera driver, step 2 becomes a plain lookup. Ask.

## Model facts (v1)

| | |
|---|---|
| Architecture | U-Net, 4 levels, base width 16, 1.94M parameters |
| Trained on | DeepCrack + CrackForest (public close-up photos), 342 training images, no robot frames |
| Input | RGB uint8, any size; the wrapper normalises and pads |
| Output | crack probability per pixel; threshold 0.80 (in the JSON, chosen on validation) |
| Public test set (255 images) | Dice 0.833, IoU 0.714, precision 0.908, recall 0.770, F1 with 2 px tolerance 0.912 |
| Speed | 205 ms per 640x480 frame, ONNX Runtime, laptop CPU (robot CPU not measured) |

The public test numbers say nothing about our robot frames; step 4 is the first real measurement.

## If something is unclear

Training code, configs, `predict.py`, `make_robot_mask.py`: ask Yamin. Bags, topics, arm pose, depth node: ask Praveen. Write decisions and results in `docs/PROGRESS.md` so nothing lives only in chat.


## User-run v1/v2 results: unet_vgg16_robot_gpu_20261117_172338

| Model | Dice | IoU | FP observations/m |
|---|---|---|---|
| v1 | 0.0585 | 0.0301 | 5.3740 |
| v2 | 0.3540 | 0.2151 | 0.5525 |

Diagnostic results against provisional AI reference masks. Thresholds are taken unchanged from each checkpoint's validation setting. FP observations are 8-connected predicted components of at least 150 pixels with no reference crack within 2 pixels, sampled at up to 1 Hz. They are repeated frame observations, not unique physical hazards. Distance uses disjoint windows capped at 1 s around selected frames and raw XY odometry; windows travelling less than 0.01 m are excluded from FP/m. Unobserved gaps and robot pixels are excluded. Dice/IoU are micro-averaged raw pixel overlaps; per-bag Dice/IoU are N/A when that bag has no positive reference pixels.

Detailed results: `/home/aritra-das/workspaces/silvanus-terrain-quality-mapping/vision_training/runs/unet_vgg16_robot_gpu_20261117_172338/comparison_v1_vgg16_test_ref_v2`.

### Per-bag interpretation of the completed comparison

| Test bag | Model | Dice | IoU | FP observations/m |
|---|---|---:|---:|---:|
| garden_surfaces_1548 | v1 | 0.3175 | 0.1887 | 0.8377 |
| garden_surfaces_1548 | VGG16 candidate (v2) | 0.3540 | 0.2151 | 0.9214 |
| corridor_groundtruth_1447 | v1 | N/A | N/A | 12.1663 |
| corridor_groundtruth_1447 | VGG16 candidate (v2) | N/A | N/A | 0.0000 |

The large overall improvement is mainly indoor false-alarm suppression. V1
has qualifying false components in all 40 corridor frames; the VGG16 candidate
has none. Of those frames, 38 have eligible moving odometry windows: 97 v1
component observations versus zero v2. V2 still predicts 17 false-positive
pixels across the corridor frames; these do not form a qualifying component
of at least 150 pixels. Zero qualifying alarms does not mean zero predicted
pixels or guaranteed performance on other tile footage.

Outdoor overlap improves modestly. Garden precision changes from 0.4176 to
0.3998 and recall from 0.2561 to 0.3177; v2 still misses about 68% of reference
crack pixels. Garden false component observations increase from 10 to 11,
although frames with qualifying false components fall from seven to six.
The overall FP/m reduction is about 89.7%, over the same 19.9108 m of eligible
sampled windows. These are repeated component observations, not unique hazards.

The comparison used the intended unchanged checkpoints (v1 U-Net16 versus
the epoch-5 VGG16 candidate), saved thresholds 0.80/0.60, and the recorded
garden test reference revision 2. Checkpoint, ROI, all 70 mask, provenance and
odometry hashes match the current files. The 140 per-model frame records,
pixel metric arithmetic and distance-normalized counts agree with the report.
The assistant inspected saved results only; no further inference or training
was launched. Results remain diagnostic against provisional AI references.
Retain this checkpoint and inspect outdoor prediction errors before choosing
another training change or promoting an exported model.

### Saved garden prediction inspection

Aritra generated the 30 garden prediction overlays using the same checkpoint,
ROI and threshold 0.60. The saved maps reproduce garden TP 21,359 / FP 32,067 /
FN 45,876 exactly, with Dice 0.3540 and reference-pixel recall 0.3177. All ten
positive frames contain at least 150 total predicted pixels; all 20 negatives
fall below that frame cutoff. Eighteen negatives are empty; the 20.05 s and
22.06 s frames each have 14 predicted pixels. This frame-presence check is
different from component FP/m and does not imply complete crack segmentation.

The ten positive original/reference/error triptychs and all 20 negative frames
were visually reviewed. Broad cracks are partly followed, while fine branches
and junctions are often missed or fragmented. The 64.12 s frame has Dice
0.5306; 60.12 s has recall 0.1564. Some extra predicted segments follow visible
fissures missing from the AI references, and reference routing/borders still
have inaccuracies, notably near the 66.15 s right-hand branches. Thus the
disagreement includes model errors and reference errors. Test references and
scores were not edited or tuned after viewing these predictions.

Review artifacts are in the run's
`garden_test_predictions/error_review/`: ten colour-coded triptychs, two
negative contact sheets, `per_image.csv`, `inspection.json` with hashes, and
an interpretation README. Green indicates reference/prediction overlap, red
extra prediction, blue missed reference. Reconstruction from the saved solid
red overlay pixels agrees with the saved probability PNGs, summary and prior
comparison. No additional model execution or training was performed by the
assistant during inspection.

The robot training split has 63 positive and 85 negative frames; the positive
masks originated from model-assisted v1 predictions. A spot-check of garden
1618 frame 0000 and garden 1628 frames 0137/0165 shows incomplete branches and
fragmented training labels. This may contribute to poor fine-crack recall;
its causal impact has not been isolated. The next priority is source-based
review/correction of positive training masks, beginning with a representative
small garden 1628 batch, before repeating fine-tuning. The original training
RGB frames are retained locally. Keep this test reference/version and baseline
checkpoint fixed; choose later model settings using training/validation data.

### Applied positive training annotation revision 2

All 63 positive robot training masks were corrected and synchronized with
the processed dataset. Source-image registration combines complementary
nearby views, with bounded crack widths, contrast support, occlusion/ROI
exclusions and source-coordinate additions on verified thin branches.
All original/candidate image pairs were visually reviewed. Initial broad
guide/union drafts were rejected and were not installed. Final annotations
are under `frames/training_annotation_revision_20261117_v2/reviewed_final/`.

| Training bag | Positive frames revised | Old crack pixels | New crack pixels |
|---|---:|---:|---:|
| garden_surfaces_1618 | 30 | 112,817 | 175,057 |
| garden_surfaces_1628 | 33 | 184,838 | 250,415 |
| Total | 63 | 297,655 | 425,472 |

The change adds 162,333 pixels and removes 34,516; pixel counts are not an
accuracy measurement. Masks remain AI-assisted: legacy v1 labels supply seed
regions, with original RGB and adjacent training views supplying corrections.
The current fine-tuned VGG16 predictions were not used in the mask generator.
A public-pretrained six-training-frame annotation probe was inspected and
discarded; it did not supply the final labels. Fine branches and exact borders
remain uncertain; no human-verified ground-truth claim is made.

Revision `robot_training_annotations_v2_20261117` preserves all 85 training
negatives, 64 validation frames, 70 test frames, source images, split index,
odometry and weights. A 1,139-file hash audit verifies exactly 126 intended
raw/processed mask replacements and no other protected changes. All 114 pairs
in the two revised bags match their manifests/provenance and processed copies;
the old-label backup and two new portable dataset ZIPs pass CRC checks. Original
batch masks and dataset archives are preserved. The processed annotation
sidecar records the new mask hashes and source/review method.

The user-run retraining command is:

```bash
cd /home/aritra-das/workspaces/silvanus-terrain-quality-mapping/vision_training
bash scripts/train_corrected_annotations_gpu.sh
```

The launcher verifies the new label hashes and starts a separate CUDA run
`unet_vgg16_robot_gpu_labels_v2_<timestamp>`. It retains the baseline public
pretrained initialization and training settings and records the annotation
revision in the run configuration. Its file-check-only mode passed. Training
has not been started by the assistant, and no new validation/test scores are
available. Assess the new checkpoint first on the unchanged validation set,
then compare systems against the same fixed test reference versions.

### Presentation video from garden 1548 (17 November 2026)

The user completed the corrected-label GPU run
`unet_vgg16_robot_gpu_labels_v2_20261117_194634`. Its best checkpoint (epoch 22)
was used for an offline video of the held-out `garden_surfaces_1548` bag,
using the saved threshold 0.95 and unchanged robot exclusion ROI. The video
shows original RGB on the left and predictions in red on the right; there
is no mask dilation or test-specific threshold adjustment.

Local artifacts are in
`vision_training/runs/unet_vgg16_robot_gpu_labels_v2_20261117_194634/presentation_garden_1548/`:

- `garden_surfaces_1548_crack_demo.mp4`: full 86.87-second sequence.
- `garden_surfaces_1548_cracks_55-75s.mp4`: 20-second presentation excerpt.
- `preview_encoded_64s.jpg`: still extracted from the encoded excerpt.
- `provenance.json`, `frame_summary.csv`, `verification.json`: model/ROI hashes,
  threshold, source timestamps, frame correspondence and playback checks.

Both H.264 MP4s are 1280 x 576 at 15 fps, with playback following bag time.
All 2,604 source colour messages were scanned; the full video has 1,303 frames.
Full decoding of both videos passed, and frame times agree with source times
within 44 ms. The renderer streams from MCAP without writing extracted frames
and supports the Google Drive-renamed single MCAP directly.
`vision_training/scripts/render_crack_video.py --help` lists its options.

This is a qualitative prediction demonstration, not ground truth or a real-time
throughput measurement. No new Dice/IoU/FP-per-metre scores were computed;
earlier comparison tables refer to the earlier checkpoint. No training,
annotation changes, weight changes or bag deletions were performed for the video.

### Latest checkpoint: held-out tile/grout rejection check

Tested the corrected-label checkpoint
`unet_vgg16_robot_gpu_labels_v2_20261117_194634/best.pt` (epoch 22; SHA256
`2cce1b7504b53fd9617f35f43577cdc421327cae0be9ec626ecc3d5e477c2054`)
on all 40 retained `corridor_groundtruth_1447` test frames. The saved threshold
0.95, fixed ROI and existing sampled evaluation protocol were unchanged.

| Measure | Result |
|---|---:|
| Frames with no predicted crack pixels | 39 / 40 |
| Frames with any predicted crack pixels | 1 / 40 |
| Total predicted crack pixels | 57 |
| Frames with a false component of at least 150 pixels | 0 / 40 |
| Moving-window FP component observations/metre | 0.0000 |
| Evaluated moving distance | 7.9729 m across 38 eligible windows |
| Dice / IoU | N/A: negative-only reference bag |

All four source/prediction contact sheets were inspected. The 57-pixel
prediction at 17.03 s appears on a black mark on a blue floor object, away
from the tile joints. No grout-line predictions were observed in these
reviewed samples. This is a visual assessment, not a separate pixel-labeled
grout benchmark or a guarantee for other floors/lighting. References remain
provisional AI-reviewed negatives; the 150-pixel component cutoff must be
stated when describing zero false-alarm components.

Artifacts are in the run's `indoor_tile_grout_test/`: exact binary predictions,
source/prediction overlays, four review sheets, `per_image.csv`, `metrics.json`,
`verification.json`, and `corridor_groundtruth_1447_sampled_tile_test.mp4`.
The video holds each of the 40 existing samples for one second, explicitly
labeled **Sampled 1 fps**; it is not a continuous full-frame-rate bag video.
All saved masks were checked against reported counts and the video fully
decoded successfully. No new bag download, training or label changes were
needed. `scripts/evaluate_tile_grout.py` provides the repeatable test command.

### Smooth indoor presentation video

Rendered the newly downloaded `corridor_groundtruth_1447` source bag at
15 fps with the same corrected-label epoch-22 checkpoint, saved threshold
0.95 and fixed ROI. The first source RGB frame exactly matches the retained
test image. The 39.27-second H.264 video is 1280 x 576 and contains 589 frames,
selected across all 1,178 source colour messages. It is stored in the run's
`presentation_corridor_1447/corridor_groundtruth_1447_crack_demo.mp4`.

575 video frames have no predicted crack pixels. The other 14 contain small
predictions (620 pixels summed over repeated views, at most 111 in one frame;
largest connected component 109 pixels). All 14 nonempty source/prediction
pairs were visually inspected: predictions appear on a black mark on the blue
floor object, away from the tile joints. No grout-line detections were observed
in these reviewed predictions. There are zero components meeting the 150-pixel
criterion. This is specific to this rendered sequence, threshold and ROI, and
does not establish perfect rejection on other floors or lighting.

These are video diagnostics at 15 fps, separate from the fixed 1-Hz benchmark
above; no new Dice, IoU or FP/metre score is inferred from the video counts.
Exact binary masks, per-frame diagnostics, nonempty-frame review sheets and
checkpoint/ROI hashes are retained beside the video. Complete decoding, frame
counts, source/video timing and mask/count agreement passed verification.
The original bag, annotations and weights were preserved.

### Current model quantitative results (70 held-out frames)

Evaluated `unet_vgg16_robot_gpu_labels_v2_20261117_194634/best.pt` (epoch 22)
at its unchanged validation-selected threshold 0.95, with the fixed robot ROI.
The two held-out recordings provide 10 crack-positive and 60 negative reference
frames: garden 1548 has 10 positives and 20 negatives; corridor 1447 has 40
negatives. Pixel metrics use micro-averaged TP/FP/FN counts over all raw
thresholded pixels inside the ROI, without component filtering.

| Test set | Frames | Dice | IoU | FP observations/m |
|---|---:|---:|---:|---:|
| Outdoor: garden_surfaces_1548 | 30 | 0.3712 | 0.2279 | 1.3403 |
| Indoor: corridor_groundtruth_1447 | 40 | N/A | N/A | 0.0000 |
| Overall | 70 | 0.3711 | 0.2278 | 0.8036 |

Overall pixel precision is **39.63%** and recall is **34.89%**. Counts are
23,458 TP, 35,739 FP and 43,777 FN pixels. The indoor subset contributes 57 FP
pixels in one frame, with zero components meeting the 150-pixel alarm criterion;
its positive-class pixel overlap/precision/recall metrics are N/A because it
has no positive reference pixels. The outdoor overlap scores indicate that
pixel-level crack segmentation remains limited.

FP observations are 8-connected components of at least 150 pixels, with no
reference crack within Euclidean distance 2 pixels, sampled at up to 1 Hz.
There are 16 eligible observations, all outdoors, over 19.9108 evaluated metres
(11.9379 m outdoors; 7.9729 m indoors). Distances come from disjoint odometry
windows capped at one second; movement below 0.01 m/window and unobserved gaps
are excluded. These are repeated sampled component observations, not counts
of unique physical hazards. The 15-fps video counts are a separate diagnostic.

**References are provisional AI-assisted annotations, not independently
human-validated ground truth.** These diagnostic scores describe selected
frames from two recordings and do not establish performance across all floors.

Presentation figures: [PNG](figures/current_crack_model_results.png) and
[PDF](figures/current_crack_model_results.pdf). Exact results, CSVs, a copyable
caption, prediction masks and provenance are in the run's
`current_model_test_results/`. The repeatable evaluator is
`vision_training/scripts/evaluate_current_robot.py`.

Verification re-counted all 70 saved masks and checked Dice/IoU/precision/recall
formulas, component observation totals, distances and rates. All 40 indoor
predictions exactly match the earlier current-checkpoint test. All 149 protected
input/weight files retain their hashes. No training or annotation edits were
performed during evaluation.

### Additional indoor test: crossing_slow_1652

Tested the downloaded `crossing_slow_1652` recording, which is absent from
this crack model's training and validation data, using the same epoch-22
checkpoint, saved threshold 0.95 and fixed ROI. The 2,654 source colour messages
produce an 88.53-second, 15-fps side-by-side video with 1,328 evaluated frames.
**All 1,328 prediction masks contain zero predicted crack pixels**, before
applying any component-area criterion.

| Measure | Result |
|---|---:|
| Video frames with any crack prediction | 0 / 1,328 |
| Components reaching the 150-pixel criterion | 0 |
| Source frames sampled at up to 1 Hz for review/rate | 89 |
| Eligible moving odometry windows | 79 |
| Evaluated moving distance | 20.7191 m |
| Provisional sampled false-alarm observations/metre | 0.0000 |
| Dice / IoU | N/A: no pixel-level references |

All 89 sampled original/prediction pairs were visually reviewed across eight
contact sheets. They show intact tile/grout, foam, wood, a book, and turns,
with no floor cracks observed. The false-alarm interpretation is provisional
AI visual review, not independently human-verified ground truth. This is
another recording and may show the same corridor; it supports grout rejection
in this recording without establishing generalization to different floors or
recall on real cracks. These results are separate from the fixed 70-frame test.

The rate uses 8-connected components of at least 150 pixels, up-to-1-Hz source
samples chosen from the video predictions, and disjoint one-second-capped
odometry windows, excluding movement below 0.01 m/window. It counts repeated
frame observations, not unique physical hazards. Full video decoding, all saved
masks, timing, sampled counts/distances, and checkpoint/ROI hashes were checked.

Artifacts are under the run's `presentation_crossing_1652/`: the standalone
`crossing_slow_1652_crack_demo.mp4`, exact masks, and `indoor_inspection/`
containing results, source review images, CSVs, odometry and provenance.
Presentation summary: [PNG](figures/crossing_slow_1652_results.png) and
[PDF](figures/crossing_slow_1652_results.pdf). The reusable postprocessor is
`vision_training/scripts/inspect_indoor_video.py`; it performs no inference.
The original bag, datasets and checkpoint are preserved.
