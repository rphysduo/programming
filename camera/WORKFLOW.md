# RPhys camera workflow: setup to wave analysis

This is the canonical operating guide for this repository. Start with a small
static reference and a short wave pilot, then proceed to larger experiments.
Implemented analysis stages do not by themselves establish physical accuracy.

## Choose where to begin

| Your task | Start here |
|---|---|
| First installation | [1. Environment](#1-environment-and-command-conventions) |
| New cameras, changed focus or changed resolution | [2. Calibration](#2-establish-or-update-calibration) |
| Same cameras moved as a rigid rig | Redo world alignment; preserve stereo only if the relative geometry stayed fixed |
| Either camera moved relative to the other | Redo stereo and world; keep intrinsics only if lens/focus/resolution are unchanged |
| Record waves with working calibration | [4. Recording](#4-record-a-new-wave-trial) |
| Already have videos | [5. Inspect](#5-inspect-the-recording-phase-0), then [6. Annotate](#6-label-all-frames-phase-1) |
| Already have manually captured still pairs | [3. Static validation](#3-check-static-3-d-measurements) |
| Already have annotations | [7. Geometry/profile extraction](#7-export-geometry-and-measured-profiles-phase-2) |
| Want height, steepness, shape or velocity | [8. Features](#8-measure-wave-shape-phase-3), then [9. Tracks](#9-review-wave-identities-and-speeds-phase-4) |
| Want automatic suggestions | [10. Suggestions](#10-optional-image-suggestions-phase-5) |
| Want breaking prediction | [11. Dataset](#11-build-a-complete-trial-dataset-phase-6), then [12. Prediction](#12-train-and-apply-simple-predictors-phase-7) |
| No hardware/data yet | [13. Synthetic demonstrations](#13-hardware-free-demonstrations-and-tests) |

The phase numbers describe the wave-analysis software. Calibration and metric
validation are prerequisites. Optional image suggestions can be used while
annotating; they need not wait until tracking is complete.

## 1. Environment and command conventions

Every shell command in this guide runs from the **repository root containing
`camera/`**, typically `~/programming` on the lab machine. Run one server at a
time when it needs camera hardware. Stop it with Ctrl+C before starting another.

Run `python -m camera --help` to find the tools. Add `--help` to any
command for its options, for example `python -m camera analyze annotate --help`.

For an existing working camera environment, activate it and keep its compatible
OpenCV installation. For a fresh laptop/Linux environment:

```bash
cd ~/programming
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r camera/requirements.txt
python -m pip install pytest
python -c "import cv2; print(cv2.__version__); assert hasattr(cv2.aruco, 'CharucoDetector')"
```

Use Python 3.10 or newer for the current code. The removed Python 3.6 virtual
environments were machine-specific copies, not supported installation methods.
Install only one OpenCV distribution in the environment.
See [CALIBRATION_REFERENCE.md](CALIBRATION_REFERENCE.md) for matrix schemas
and implementation details. Node.js is unnecessary
for calibration, recording, annotations, profiles and prediction. On an older
Jetson OS, retain the working camera environment; run optional web/CAD development
on a laptop instead of upgrading the Jetson merely to run the viewer.

Use **new output names** for each calibration or derived analysis. These tools
refuse to replace existing candidates/reports. A new annotation save appends a
revision. Keep raw files and their session calibration snapshots together.

| Browser service | Default port | Needs cameras? |
|---|---:|---|
| Board viewer · `python -m camera preview` | 5000 | Yes |
| [Calibration](#2-establish-or-update-calibration) · `python -m camera calibrate` | 5001 | Yes |
| [Still-pair capture](#3-check-static-3-d-measurements) · `python -m camera validate capture` | 5002 | Yes |
| [Still-pair labeling and results](#3-check-static-3-d-measurements) · `python -m camera validate label` | 5003 | No |
| [Wave recording](#4-record-a-new-wave-trial) · `python -m camera record web` | 5004 | Yes |
| [Wave annotation](#6-label-all-frames-phase-1) · `python -m camera analyze annotate` | 5005 | No |

On the server computer open `http://127.0.0.1:PORT`. On a laptop on the same
lab network open `http://JETSON_IP:PORT`. Wave annotation needs `--host 0.0.0.0`
for access from another computer. Camera index `0` or `1` is a device identifier,
not a guarantee that USB numbering stayed the same: verify the two views.

For a live board and camera-order check, run
`python -m camera preview --board long --cam0 0 --cam1 1` and open port 5000.
Use `--board small` when checking the small pattern. The analysis commands for
inspection, reconstruction, measurement, tracking and prediction run in the
terminal and save reports to their selected output folders.

## 2. Establish or update calibration

### 2.1 Fix the physical arrangement first

Lock the camera mounts, manual focus and acquisition resolution. Record camera
order, lighting and exposure settings. The board specifications in
`camera/common/charuco_common.py` are:

| Board | Squares | Square / marker side | Dictionary |
|---|---|---|---|
| Small | 6 × 8 | 28 / 21 mm | `DICT_5X5_250` |
| Long | 4 × 35 | 44 / 33 mm | `DICT_5X5_250` |

Measure the actual printed spacing and identify surviving corner IDs. Printed
paper dimensions and internal-corner spans differ; do not rescale reconstructed
points to make a ruler agree. Exclude reflections and other copies of the board.

Do not recalibrate solely because a measurement failed. First check the active
snapshot and [static diagnostic](#3-check-static-3-d-measurements). A physical
change may justify a new generation; it never changes an old recording's snapshot.

### 2.2 Create one new calibration directory

```bash
CAL=outputs/calibration_run01
mkdir -p "$CAL"
```

If the cameras merely moved and lens settings are unchanged, copy the **two
known corresponding intrinsic files** from the relevant older generation into
this new directory using `cp -n`. Do not copy an old stereo/world solution after
changing the relative camera geometry. For a first setup, fit intrinsics below.

### 2.3 Intrinsics: small board, one camera at a time

The following full-frame option is appropriate only when a single direct board
is physically isolated, with no reflected/other board visible. Otherwise use an
inspected ROI with key `camera` for individual mode.

```bash
python -m camera calibrate --mode individual --board small --camera 0 \
  --allow-full-frame --samples 20 --focus 30 \
  --output "$CAL/cam0_intrinsics.npz" --port 5001
```

Open port 5001. Capture distinct stationary poses: center/edges, nearer/farther,
and visibly different tilts about both board axes. A collection of head-on poses
at one distance is poorly conditioned. Keep useful corners clear and sharp; wait
for the board to settle before each capture. Click **Finish & Calibrate** after
the required captures. Stop that server, then repeat for camera 1:

```bash
python -m camera calibrate --mode individual --board small --camera 1 \
  --allow-full-frame --samples 20 --focus 30 \
  --output "$CAL/cam1_intrinsics.npz" --port 5001
```

### 2.4 Stereo: small board visible to both fixed cameras

```bash
python -m camera calibrate --mode stereo --board small --cam0 0 --cam1 1 \
  --allow-full-frame --samples 20 --focus 30 \
  --param0 "$CAL/cam0_intrinsics.npz" --param1 "$CAL/cam1_intrinsics.npz" \
  --output "$CAL/stereo_params.npz" --port 5001
```

Use diverse board positions/depths/tilts within the shared field of view. Stop
the board for each capture because the cameras are not exposure synchronized.
Move the **board between poses**, never the cameras. Full-frame detection has
the same isolation requirement as above; use `--roi-file` otherwise.

Finish, stop the server, and confirm all three files actually exist:

```bash
ls -l "$CAL/cam0_intrinsics.npz" "$CAL/cam1_intrinsics.npz" "$CAL/stereo_params.npz"
```

### 2.5 Direct-board ROI: obtain your actual outline coordinates

World fitting needs the direct long board, excluding its reflections. The JSON
contains keys `cam0` and `cam1`; each value is a convex polygon of original-image
`[x,y]` pixel pairs around that board. Four outline points per camera are enough
for a quadrilateral. They are **image coordinates, not board millimeters**.

To capture raw ROI reference images without requiring a world solution, stop
camera servers and run this block on the capture machine:

```bash
python - <<'PY'
from pathlib import Path
import cv2
from camera.common.charuco_common import open_camera

out = Path('outputs/roi_reference_run01')
out.mkdir(parents=True, exist_ok=False)
for i in (0, 1):
    cap, size = open_camera(str(i), focus_val=30)
    try:
        for _ in range(15):
            ok, frame = cap.read()
        if not ok or not cv2.imwrite(str(out / f'cam{i}.png'), frame):
            raise RuntimeError(f'Could not save camera {i}')
    finally:
        cap.release()
print(out)
PY
```

Keep the long board stationary. Copy those two PNGs to a computer with a display
and the camera Python environment. This picker displays scaled copies while
saving coordinates in the **original** image space:

```bash
python - <<'PY'
from pathlib import Path
import json
import cv2
from camera.calibration_tools.calibration_capture import validate_roi

folder = Path('outputs/roi_reference_run01')
destination = Path('outputs/direct_board_roi_run01.json')
result = {}
for camera in ('cam0', 'cam1'):
    image = cv2.imread(str(folder / f'{camera}.png'))
    if image is None:
        raise RuntimeError(f'Missing original image for {camera}')
    scale = min(1.0, 1100 / image.shape[1], 650 / image.shape[0])
    preview = cv2.resize(image, None, fx=scale, fy=scale)
    points = []
    def click(event, x, y, flags, parameter):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append([round(x / scale), round(y / scale)])
    cv2.namedWindow(camera)
    cv2.setMouseCallback(camera, click)
    print(camera, ': click 4 perimeter corners in order; R resets; Enter accepts; Escape aborts')
    while True:
        display = preview.copy()
        for x, y in points:
            cv2.circle(display, (round(x * scale), round(y * scale)), 5, (0, 255, 255), -1)
        cv2.imshow(camera, display)
        key = cv2.waitKey(20) & 255
        if key == 27:
            raise SystemExit('Cancelled without saving')
        if key in (ord('r'), ord('R')):
            points.clear()
        if key in (10, 13) and len(points) == 4:
            validate_roi(points, image.shape[:2])
            result[camera] = points
            break
    cv2.destroyWindow(camera)
with destination.open('x') as stream:
    json.dump(result, stream, indent=2)
print(destination)
PY
python -m json.tool outputs/direct_board_roi_run01.json
```

This requires an OpenCV GUI/display; it is not an SSH-only web page. An image
editor displaying original-image cursor X/Y is an alternative. Select perimeter
points consistently clockwise/counterclockwise, include the whole direct board,
and exclude reflected boards. Copy the resulting JSON back to the capture
machine if necessary. Inspect the polygon in calibration previews. Camera/board
movement can invalidate it; old polygons are not transferable by assumption.

### 2.6 World pose: fixed long board

Lay the printed face at the documented reference plane. Keep it fixed throughout
the world captures and later reference checks.

```bash
python -m camera calibrate --mode world --board long --cam0 0 --cam1 1 \
  --param0 "$CAL/cam0_intrinsics.npz" --param1 "$CAL/cam1_intrinsics.npz" \
  --roi-file outputs/direct_board_roi_run01.json --samples 10 --focus 30 \
  --world-output "$CAL/tank_alignment.npz" --port 5001
```

World captures can repeat the stationary pose. Both cameras must reach the
required valid-image count before finishing. Confirm all four files exist.
The default board-to-tank placement is an identity placeholder; a world pose
alone does not survey physical tank axes, still water, the floor or the ramp.

## 3. Check static 3-D measurements

Keep an independently measured ruler/target completely stationary. Capture a new
session with the intended four calibration files, then stop the capture server:

```bash
STATIC=outputs/static_validation_run01
python -m camera validate capture --calib-dir "$CAL" \
  --session "$STATIC" --cam0 0 --cam1 1 --focus 30 \
  --preview-origin-y-rows 0 --port 5002

python -m camera validate label --session "$STATIC" --port 5003
```

The label command follows **after** capture exits. Match identifiable physical
features, save, and examine actual rejection reasons and loaded calibration hashes.
A small read gap is not proof of simultaneous exposures. One point correspondence
does not validate an instrument: repeat known lengths/heights near, midway and far
along the tank, including off-plane and applicable wet optical paths.

For known long-board chess corners, use the captured pair folder and an inspected
direct-board ROI for that same pose:

```bash
PAIR=outputs/static_validation_run01/pairs/ACTUAL_PAIR_DIRECTORY
python -m camera diagnose --board long --pair-dir "$PAIR" \
  --roi-file outputs/direct_board_roi_run01.json \
  --param0 "$CAL/cam0_intrinsics.npz" --param1 "$CAL/cam1_intrinsics.npz" \
  --stereo "$CAL/stereo_params.npz" --tank "$CAL/tank_alignment.npz" \
  --output-dir outputs/diagnostics/known_board_run01
```

Replace `ACTUAL_PAIR_DIRECTORY` with the real name from `ls "$STATIC/pairs"`.
Compare known-board projections, separate ray/plane intersections, unconstrained
stereo errors, and full stereo versus world-implied R/T. See
[diagnostic interpretation](diagnostics/README.md). For numerical static
measurements, `python -m camera validate plan --session "$STATIC"` writes a truth-plan
template; enter independently measured truth/units before running its `measure`
subcommand. Use each command's `--help` for that schema's optional controls.

**Validity and coordinates:** negative board Z is allowed; camera depth must be
positive in each view. The static labeler's `Z↑` display uses its documented
board-normal convention, whereas wave-analysis exports retain raw board XYZ
until an explicit tank transform is supplied. The preview crosshair offset does
not move saved coordinates. A yellow curve is an epipolar constraint at unknown
depth; the cyan diamond additionally assumes the saved board plane. Neither is
observed ground truth. Never snap clicks to the curve, clamp heights or rescale
points just to make the result pass.

## 4. Record a new wave trial

Stop other camera servers. Use the calibration for this unchanged camera rig:

```bash
python -m camera record web --calib-dir "$CAL" \
  --output-dir outputs/wave_trials --cam0 0 --cam1 1 \
  --fps 30 --focus 30 --port 5004
```

Open port 5004. **Start recording** creates a new timestamped run directory;
**Stop recording** saves it and leaves previews available for the next run.
Copy the exact saved path into the variable below:

```bash
SESSION=outputs/wave_trials/YOUR_ACTUAL_RUN_DIRECTORY
```

For a timed run, use this alternative:

```bash
python -m camera record record --calib-dir "$CAL" \
  --output-dir outputs/wave_trials --cam0 0 --cam1 1 --fps 30 --focus 30 --seconds 15
```

The requested 30 fps is not a guaranteed delivered/exposure rate. Read actual
CSV timestamps and observed rates. Historical runs delivered about 8 fps. The
C920 streams are not hardware synchronized. Record a shared timing reference
and document exposure limitations before quantitative motion work.

Keep a trial log with actual depth, measured/commanded paddle settings and units,
cycle count, ramp/bottom geometry, camera settings, settling/reflections and
repeat identity. Wave videos belong under `video/`, timestamp logs beside them,
with session calibration under `calibration/`. Move/copy the **whole session**.

## 5. Inspect the recording (phase 0)

Set a distinct analysis location for the session:

```bash
RUN=outputs/analysis/YOUR_RUN_review01
ANN="$RUN/annotations"
python -m camera analyze inspect --session "$SESSION" \
  --output-dir "$RUN/inspection"
```

Read `feasibility_report.md`, `quality_report.json` and `review/contact_sheet.jpg`.
Check full decoding, actual sizes/rates, timestamp continuity, frame reuse,
calibration hashes and physical visibility. Every frame is accessible through
canonical timestamp pairs; reused frames are not independent observations.

## 6. Label all frames (phase 1)

```bash
python -m camera analyze annotate --session "$SESSION" \
  --output-dir "$ANN" --host 0.0.0.0 --port 5005
```

Open port 5005. This reads the videos directly: PNG export is unnecessary.

1. Choose any pair and inspect nearby frames to understand what is moving.
2. In the default **Stereo point** mode, click a feature in either view and
   then the same physical feature in the other. Use the cursor magnifier,
   independent wheel zoom, and right/Shift-drag pan. **Fit views** resets display.
3. The second manual click completes the match. Save it after labeling the
   landmark. Use **Keep unmatched point** when only one view is clear.
   Machine suggestions still require **Accept suggestion**. Previously saved
   unreviewed pairs show **Use saved match** when you select the point.
   In **Selected observation**, set **Wave feature** to **Peak**, **Front trough**
   or **Back trough**. The front trough is the adjacent trough ahead of the peak
   in the direction of travel. The back trough is the adjacent trough behind it.
   Use **Unclassified** for other points. The revision and
   `surface_observations.csv` record the classification as `wave_feature`.
4. In **Image trace**, click ordered vertices along one visible boundary and
   finish the trace. Trace each camera separately. Traces alone do not establish
   stereo identity or automatically become a wave profile.
5. Draw reflection, glare and occlusion masks. Use Select / edit to correct
   items. Review machine suggestions again after moving them. Record
   along-profile order.
6. At the first visible spill or crest overturning, select **Mark breaking
   frame** in the camera that shows it. The label uses that camera's original
   frame and recorded elapsed time. Add notes or a wave ID as
   needed. **No** requires a complete visible outcome. Use **Unknown** if the
   outcome leaves view or to withdraw an onset. For location studies, the
   optional **Breaking location** tool records a raw image pixel. **Delete
   breaking point** removes that pixel and keeps the onset time.
7. **Save revision**, navigate away and return to confirm persistence. Earlier
   revisions remain on disk; a stale concurrent save is rejected.

The toolbar starts at **Wave 1**. All points on a pair share its wave number.
Save **Yes, first visible onset here** once per wave. The onset pair and its
points belong to that wave. The following pair starts the next wave. Numbers
follow the latest saved onset labels in recording order. Correct or withdraw an
onset to update the numbers on later pairs, including previously labeled pairs.
Use the `wave_number` column in `surface_observations.csv` and
`breaking_events.csv` to group the extracted rows. The optional manual Wave ID
still links reviewed breaking labels to tracks.

Use the actual physical feature, including when it disagrees with a guide.
Glare/reflections or different wall contours can be incompatible correspondences.
Reviewer verification, geometry acceptance and physical accuracy are distinct.

Use this annotator for all new wave-video labels. To open older
`correspondences.json` labels on already saved image pairs, follow
[the saved-pair labeler instructions](#3-check-static-3-d-measurements).

### Estimate asymmetry from three landmarks

For each wave, mark and verify the **Back trough**, **Peak**, and **Front
trough** in the same frame pair. Choose adjacent troughs in the direction of
propagation. The midline is the measured average water-surface
elevation for the trial in tank Z, in millimeters.

New configs created with **init-config** start with
`"wave_measurement": "landmarks"` and `"mean_water_z_mm": 67.5` for the lab's
6.75 cm mean water elevation. In an existing physical config, set those
fields explicitly. Update the value for a trial with a different mean level. Keep
`still_water_z_mm` as the datum for exported η. Use the same value for both
when a measured calm level represents the mean level for your trial.

Restart the annotator with that configuration to see the estimate after
**Save revision** or when reopening a saved pair:

```bash
python -m camera analyze annotate --session "$SESSION" --output-dir "$ANN" \
  --config "$RUN/physical_config.json" --host 0.0.0.0 --port 5005
```

The program estimates both midline crossings along straight lines from the
peak to each adjacent trough. With a peak height (A), trough depth (D),
and peak-to-trough distance (L), the estimated width is `L * A / (A + D)`.
The estimate is `front_width / rear_width - 1`. The peak must be above the
mean level and both troughs below it. The three points supply landmark
positions. Curvature and maximum face slopes remain unresolved.

Use the same config with **extract**, then run **measure**. Re-extract old
annotations to a fresh profile folder to carry over the landmark labels.
`wave_features.csv` stores the result in `asymmetry_estimated` with method
`crest_trough_linear`. The existing `asymmetry` column continues to hold
crossing-based results from sampled profiles.

## 7. Export geometry and measured profiles (phase 2)

First export diagnostics without a physical configuration:

```bash
python -m camera analyze extract --session "$SESSION" \
  --from-annotations "$ANN" --output-dir "$RUN/geometry01"
```

`surface_observations.csv` and `reconstruction.json` preserve statuses/pixels and
geometry flags; uncertain points have no default exported XYZ. Physical height
and η remain null without a measured configuration. `breaking_events.csv` keeps
outcomes. Null/unavailable/unreviewed is not a license to substitute guessed values.

Create the session-bound physical template:

```bash
python -m camera analyze init-config --session "$SESSION" \
  --output "$RUN/physical_config.json"
```

Fill it from lab evidence. It is intentionally incomplete:

| Field(s) | Required meaning |
|---|---|
| `trial_id`, `calibration_hashes` | Keep session identity and its four hashes |
| `board_to_tank_mm` | Measured 4×4 transform: tank = R board + t, mm; proper rotation, determinant +1 |
| `frame_verified`, `frame_evidence` | Evidence that tank +Z is up, Y longitudinal and X transverse |
| `still_water_z_mm`, `still_water_sigma_mm` | Measured still-water datum and known uncertainty |
| `wave_measurement`, `mean_water_z_mm` | New configs start with `landmarks` and 67.5 mm. Existing configs without a measurement mode use `profile`. Use your trial's measured mean elevation in landmark mode. |
| `slice_x_mm`, `slice_halfwidth_mm`, `y_range_mm` | Intended longitudinal slice/observed interval |
| `max_gap_mm`, `max_host_gap_ms`, `max_track_gap_s` | Documented support policies; host gap is not exposure uncertainty |
| `propagation_direction` | +1 or −1 along tank Y |
| `min_wave_height_mm`, `min_samples_per_wave`, `smoothing_window` | Resolution-based choices; defaults 9 samples and no smoothing are not proof of adequacy |
| `shape_reference` | In profile mode, `local_wave_mean` or explicitly chosen `still_water` |
| `bottom_profile_yz_mm` / depth fields | Measured local bottom; constant depth is not extended over an unmeasured ramp |
| uncertainty fields and `uncertainty_evidence` | Measured assumptions; unknown exposure/metric uncertainty stays null |
| paddle/depth/frequency fields | Actual settings, amplitude units and commanded versus measured kind |
| `experimental_validation` | Keep false until independent wet-path lengths/heights justify true, with evidence |

Flipping only Z is a reflection, not an allowed rigid transform. Establish all
axes. Board-plane Z=0 and still-water η=0 are different references. Keep X to
verify the slice. Do not change saved NPZs to match a desired result.

After completing those measurements:

```bash
python -m camera analyze extract --session "$SESSION" \
  --from-annotations "$ANN" --config "$RUN/physical_config.json" \
  --output-dir "$RUN/profiles01"
```

Inspect `profiles.csv`, `profiles.json`, `profile_quality.json` and `plots/`.
Profiles use meters, sort actual Y, retain the transverse slice and split gaps.
Missing stretches are not filled. Sparse/invalid observations may legitimately
produce no measurable wave. A physical configuration is a researcher declaration,
not an automatic certificate of accuracy.

## 8. Measure wave shape (phase 3)

```bash
python -m camera analyze measure --analysis-dir "$RUN/profiles01"
MEASURED="$RUN/profiles01/measurements"
```

Read `wave_features.csv`, `slopes.csv`, `measurements.json`, `wave_tracks.csv`
and `plots/` in `$MEASURED`. A supported crest/trough interval permits
height and shape measurements. Wavelength and steepness require a next
supported crest. Profile-mode asymmetry requires sampled crossings.

- `eta_m = (tank_Z_mm - still_water_Z_mm)/1000`; Y and time are meters/seconds.
- H uses crest elevation minus mean adjacent-trough elevation. Wavelength is
  next-supported-crest separation; ε = πH/λ, while H/λ is a different ratio.
- Geometric Sk = a1/a2 − 1; As = b_front/b_rear − 1. Forward leaning is negative
  As under the declared propagation direction. These are not statistical moments.
- Shape defaults to a local trough-to-trough mean; unequal troughs use their
  mean depth. These implementation conventions must accompany comparisons.
- For a fixed midline, measure the calm water height before the trial in tank
  coordinates, enter it as `still_water_z_mm`, and set `shape_reference` to
  `still_water`. The measurement step uses the sampled profile to locate extrema
  and interpolate the reference-level crossings. Annotate enough stereo points
  along both slopes to bracket those crossings. The three landmark labels alone
  leave the crossing positions unresolved.
- Slopes are sampled derivatives; smoothing and uncertainty are conditional.
- Linear finite-depth cp/cg are theoretical reference columns, not measured
  speeds. Sk/As uncertainty remains unavailable. A single-valued surface cannot
  represent overturning, spray or air entrainment.

## 9. Review wave identities and speeds (phase 4)

Start with automatic proposals, using gates you have justified for your tank:

```bash
python -m camera analyze track --measurements "$MEASURED" \
  --kind crest --max-speed-m-s 1.0 --position-gate-m 0.01 \
  --output-dir "$RUN/crest_proposals01"
```

The numerical gates above are examples, not calibrated physical thresholds.
Inspect `trajectories.svg`, `tracking_report.json` and `track_links.json` with
the footage. Copy the links to `$RUN/reviewed_tracks.json`; delete incorrect
associations, split lost/merged/broken identities, assign the same wave ID used
for outcomes, and set `reviewed: true` with actual evidence. At least three
non-reused observations are needed for speed. A template is not an accepted track.

```bash
python -m camera analyze measure --analysis-dir "$RUN/profiles01" \
  --tracks "$RUN/reviewed_tracks.json" --output-dir "$RUN/measurements_reviewed01"
```

For group speed, `track --kind packet` needs a distinct supported envelope: at
least five crests with an interior height maximum and lower flanks. Review the
packet landmark and set `distinct_envelope: true` with observation evidence.
Uniform trains may have no measurable envelope speed. Packet membership is not
assigned to individual crests. Reused frames and timing gaps are reported;
regression scatter is separate from unknown exposure/systematic uncertainty.

## 10. Optional image suggestions (phase 5)

While annotating, draw one rough Image trace per view and exclusion masks.
**Suggest from rough traces** searches an image band for isolated edges and
patch matches. Review, correct or delete proposals; accepted traces still do not
become stereo points. Scores are not calibrated physical error/probability.

For a separate reviewable batch, choose real pair indices:

```bash
python -m camera analyze suggest --session "$SESSION" \
  --annotations "$ANN" --pairs 0 5 10 --band-px 12 \
  --output-dir "$RUN/proposals01"
python -m camera analyze annotate --session "$SESSION" \
  --output-dir "$RUN/proposals01" --host 0.0.0.0 --port 5005
```

The example band is a tuning choice. Ambiguous edges and matching failures
should remain missing. To evaluate detection, reserve independent human reference
traces and **untouched** proposals before accepting/editing them. Tuning and held-out
pairs must not share either camera frame:

```bash
python -m camera analyze evaluate-suggestions --session "$SESSION" \
  --reference "$RUN/reference_annotations" --suggestions "$RUN/untouched_proposals" \
  --tuning-pairs 0 5 --pairs 10 15 --tolerance-px 3 \
  --output-dir "$RUN/detection_eval01"
```

These paths must contain real saved stores, not empty folders. Read
`heldout_errors.csv` and `evaluation.json`. Contour agreement within a chosen
pixel tolerance does not validate stereo metric accuracy.

## 11. Build a complete-trial dataset (phase 6)

Repeat the preceding workflow for independently repeated trials. Use reviewed
wave IDs to join features and yes/no/unknown outcomes. A trial-wide event is not
automatically the outcome of every crest. Document observation completeness.

Create `outputs/analysis/split_policy.json` assigning **each whole trial** to
`train`, `validation` or `test`, with keys `splits`, `min_trials_per_split` and
`rationale`. Record a justified study design; do not split neighboring frames
or multiple copies of one recording between sets.

For example, replace every ID and the rationale in this structural template:

```json
{
  "splits": {
    "TRAIN_01": "train", "TRAIN_02": "train",
    "VALIDATION_01": "validation", "VALIDATION_02": "validation",
    "TEST_01": "test", "TEST_02": "test"
  },
  "min_trials_per_split": 2,
  "rationale": "Replace with the actual independently repeated trial design"
}
```

This illustrates syntax, not an adequate experimental sample size or a supplied
dataset. The IDs must equal the actual `trial_id` fields in measured configurations.

```bash
python -m camera analyze dataset \
  --analyses outputs/analysis/TRIAL_A/measurements_reviewed01 \
             outputs/analysis/TRIAL_B/measurements_reviewed01 \
             outputs/analysis/TRIAL_C/measurements_reviewed01 \
  --split-policy outputs/analysis/split_policy.json \
  --output-dir outputs/analysis/study_dataset01
```

Replace the demonstration paths with your actual independent trials. Read
`readiness.json`, the joined tables and plots. Dataset assembly does not train
a model. Unknown outcomes, missing validation and absent uncertainty matter even
when files were exported successfully.

## 12. Train and apply simple predictors (phase 7)

Real training requires independently validated measurements, reviewed outcomes
of both classes, documented timing and a fixed early cutoff/lead. The structural
minimum of two eligible trials per split is not a claim of adequate sample size.

```bash
python -m camera analyze train-predictor \
  --dataset outputs/analysis/study_dataset01 --observation-time-s 1.0 \
  --lead-time-s 0.2 --output-dir outputs/analysis/study_model01
```

Choose the times before examining held-out results. Fit only pre-cutoff features;
full-track speed may include future information and is diagnostic unless made
causal. Training preprocessing and validation selection precede untouched test
evaluation. Read `evaluation.json`: baseline comparisons, Brier score,
discrimination/class-aware metrics and trial-based uncertainty. Do not equate
a successful training command or a probability with proven predictive skill.

For location, add `--locations outputs/analysis/measured_onset_locations.json`.
It must be a JSON list with real `trial_id`, `wave_id`, `y_m`, `verified: true`
and measurement `evidence`. Raw onset pixels are insufficient. Location is
conditional on breaking; it is not clamped to the ramp.

```bash
python -m camera analyze predict --model-dir outputs/analysis/study_model01 \
  --features outputs/analysis/new_early_features.csv \
  --output-dir outputs/analysis/new_predictions01
```

Input rows need matching model features/units, `trial_id`, `wave_id`,
`latest_frame_time_s` and supported `exposure_time_sigma_s`. They must satisfy
the saved early cutoff. `--synthetic-demo` belongs only to explicitly synthetic
datasets; it does not override missing physical validation.

## 13. Hardware-free demonstrations and tests

Use new demo output names. These demonstrate numerical/software behavior and
do not simulate validated tank breaking:

```bash
python -m camera demo --output-dir outputs/demos/automation_run01
python -m pytest camera/tests
python -m camera validate selftest
node --test camera/tests/annotate.test.mjs
```

Node is optional for the JavaScript tests. The explicit `camera/tests` path avoids collecting manual hardware scripts
and external trees. Live hardware, physical accuracy and Jetson performance
require separate lab validation.

## 14. Related programs outside the camera directory

The root repository README documents the optional CAD viewer, paddle firmware,
serial sender and point-graph client. Those programs are separate from this
camera workflow. No Node server, motor firmware or external point backend is
required to inspect videos and annotate/reconstruct points.

## 15. Troubleshooting and preservation

| Symptom | Check/action |
|---|---|
| No saved pairs | Use the exact capture session. Video-native `annotate` reads videos; legacy `label` needs `pairs/` from capture/export |
| ROI file missing | Finish §2.5, validate JSON, and use its actual path; never type a quoted pathname as a shell command |
| Stereo file missing after calibration | Finish the capture/solve, stop the server, and `ls` the explicit output path before world/recording |
| Point needs review or coordinates are unavailable | Complete both clicks for a manual match. Accept machine suggestions or use a saved match after checking both clicks. η needs a measured configuration |
| Cannot click second view | Confirm Stereo point mode and current code; inspect browser console. The editor supports plain HTTP and either click order |
| Output already exists | Choose a new analysis/calibration output; reopen an existing annotation store to append revisions |
| Old calibration still appears | Existing sessions deliberately retain their snapshots. Start a new session for a new rig; do not overwrite an old one |
| Negative Z / origin at unexpected end | Inspect board frame, physical placement and preview offset. Set measured tank axes/datum; do not cosmetically force points to zero |
| High epipolar/reprojection residual | Independently identify the feature, check camera order/settings/path/timing and known-board diagnostics; do not relax gates to accept it |
| Requested 30 fps but slow video | Inspect actual timestamp CSVs, delivery rates and camera/USB/exposure settings; use logged time, not frame/30 |
| Empty profiles/features | Read quality exclusions; check verified unmasked geometry, physical frame, slice, gaps and complete crest/trough coverage |
| Missing speed | Need reviewed identity, ≥3 non-reused observations and acceptable gaps; packet speed additionally needs a distinct envelope |
| Training refuses data | Read readiness/outcome/validation/split reports; collect missing evidence rather than fabricating labels |

Keep originals: videos, frame logs, session metadata, four NPZ snapshots/manifests,
saved pairs, annotation revisions and independent lab references. Back up the
whole session plus annotation/config/review directories. Disposable caches,
editor backups and machine-specific virtual environments do not belong in Git.
Ignore rules do not untrack historical experimental files: preserve their history.
