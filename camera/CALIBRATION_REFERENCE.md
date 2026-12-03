# Calibration and geometry reference

**Operating instructions:** use the [complete camera workflow](WORKFLOW.md). This page is the calibration/tool reference.

**Capture guards:** see [calibration capture fixes](CALIBRATION_FIXES.md).
New calibration runs require inspected `--roi-file` polygons, or explicit
`--allow-full-frame` for a physically isolated target. Existing NPZ files cannot
be overwritten: choose new candidate outputs. No candidate becomes active
automatically. Diagnose the preserved files before deciding to recalibrate.

A small Python/OpenCV toolbox for calibrating and validating a **two-camera
(stereo) vision rig** built around a long **ChArUco calibration board**. It
covers the whole lifecycle: detect the board, recover each camera's internals,
solve the rig's stereo geometry, then independently check it by measuring
a real object in 3D and comparing it to a tape measure. It ships with live
browser viewers and a browser-based calibration assistant on top of the same
core.

These calibration tools provide the camera model consumed by the recorded-wave
annotation and analysis pipeline. Its operating stages are in [WORKFLOW.md](WORKFLOW.md);
its modules are indexed in [wave_analysis/README.md](wave_analysis/README.md).

---

## Recorded-wave analysis

See [WORKFLOW.md](WORKFLOW.md#5-inspect-the-recording-phase-0) for the complete
recording-to-analysis sequence. The [wave package index](wave_analysis/README.md)
identifies implementation modules. Session snapshots remain the source of geometry.

## Cross-camera point guide (saved stereo pairs)

Start the updated labeler from `~/programming`, using your existing
camera Python environment; no Node.js or camera hardware is required:

```bash
python -m camera validate label --session outputs/small_board_check01 --port 5003
```

Open `http://JETSON_IP:5003` on your laptop (or `http://localhost:5003` on the
same computer). Substitute your actual capture-session folder when needed.
The existing session's calibration snapshots remain active; check their hashes
in the banner. This feature does not install a different calibration candidate.

1. Click a recognizable physical feature in **either** camera. A yellow curve
   appears in the other view, with a yellow ring around the source click.
2. Zoom with the wheel and inspect the magnifier. Hover near the actual feature
   to see its distance from the curve in original raw pixels. Click the same
   physical feature to complete the pair, then **Save** for the usual errors.
3. For existing points, **Guide 0→1** or **Guide 1→0** displays that prediction;
   **Edit cam0/cam1** guides the edit from the unchanged opposite-camera click.
4. Only for points on the saved **long-board plane**, enable **Assume saved
   board plane Z=0**. The cyan diamond predicts one pixel using the independent
   saved world poses. Its readout includes the assumed board-plane X, Y and
   Z↑=0. Use the guide on the printed face in its saved calibration position.

The label table shows **Board X, Y, Z↑ (mm)**. X and Y follow the pattern and
Z↑ is positive above the saved printed surface. A flat long board in its saved
pose defines the zero reference over its entire face. Stereo measurements of
that face should be near zero within measurement error. The guide's exact zero
comes from the plane assumption. The table keeps the measured stereo height so
you can see any deviation. If the board sits on the tank floor, set
`board_thickness_mm` in the measurement plan to the measured thickness for
the separate `height_above_tank_floor_mm` output.

A single pixel supplies a viewing ray, not its depth. Its corresponding point
can be anywhere along the epipolar curve; lens distortion makes this curve
non-straight in raw images. The optional diamond adds an explicit plane
assumption. It can disagree with the stereo curve when world and stereo poses
are inconsistent. Both remain visible; neither is a measured correspondence.

**Use the actual feature as the truth.** Clicking an arbitrary location on the
curve can reduce epipolar/reprojection error without improving 3-D accuracy.
For an unbiased calibration check, hide the guide, label identifiable ChArUco
corners independently, then show it to inspect their residuals. A systematic
offset across known matching corners still points to a geometry problem.

All clicks remain raw full-resolution pixels; no snapping, automatic second
click, height clamp, rescaling or validity-threshold changes occur. Guide
requests are read-only, and image-size mismatches are rejected. The cursor's
distance is an approximate shortest distance to the displayed raw-pixel curve;
it is different from the table's Sampson error in ideal undistorted pixels.
Zoom/pan affect display only. The `+176 mm` preview origin does not enter this
calculation. **Clear guide**, Cancel, Escape or changing pairs clears overlays.

Implementation uses `X1 = R @ X0 + T`, `E = [T]x R`, and undistorts the source
pixel before computing `E ray0` or `E.T ray1`; it then reapplies target lens
distortion for display. The plane marker reuses the diagnostic's shared ray/
plane math. See [OpenCV camera geometry](https://docs.opencv.org/4.12.0/d9/d0c/group__calib3d.html).

Read-only API: `POST /api/pair/PAIR_NAME/guide`, JSON
`{"source_camera": 0, "source_px": [985.28, 522.36], "board_plane": false}`.
The response contains raw-pixel curve segments, optional board-plane prediction,
and warnings. Run focused regressions with
`python -m pytest camera/tests/test_correspondence_guide.py` from the repository
root, and the hardware-free CLI example with
`python -m camera validate selftest`.

---

## Record waves and label video frames

The [canonical workflow](WORKFLOW.md#4-record-a-new-wave-trial) covers
recording, all-frame manual annotation, physical profiles, wave features,
reviewed velocities, suggestions, datasets and prediction in one sequence.
It also distinguishes video-native annotations from the legacy still-pair labeler.

---

## 1. The physical setup

| Thing | Value | Where it is defined |
|---|---|---|
| Cameras | 2× Logitech C920-class USB webcams (`/dev/video0`, `/dev/video1`) | CLI args |
| Capture | 1920×1080 @ 30 fps, MJPEG (Linux/V4L2) | `charuco_common.open_camera` |
| Focus | **Manual, locked** (default `30`) | `--focus` |
| Exposure / WB | Optional manual lock | `--exposure` |
| Board type | ChArUco | [`charuco_common.py`](common/charuco_common.py) |
| ArUco dictionary | `DICT_5X5_250` (both boards) | [`charuco_common.py`](common/charuco_common.py) |
| Long board grid | **4 × 35 squares** (extremely elongated) | [`charuco_common.py`](common/charuco_common.py) |
| Long board square / marker | 44.0 mm / 33.0 mm | [`charuco_common.py`](common/charuco_common.py) |
| Long board marker IDs | `0 … 69` (70 markers) | `charuco_common.BOARDS` |
| Long board ChArUco corners | 102 | derived |
| Long board size (measured) | **144.78 cm × ~17.5 cm** (1447.8 mm × 175 mm) | tape measure |
| Long board internal-corner bounding span | 88 mm × 1452 mm; coordinates X=44…132, Y=44…1496 mm | OpenCV board definition |
| Small board grid | **6 × 8 squares** (9 in × 7 in target) | [`charuco_common.py`](common/charuco_common.py) |
| Small board tile / tag | 28.0 mm / 21.0 mm (2.8 cm / 2.1 cm) | [`charuco_common.py`](common/charuco_common.py) |
| Small board marker IDs | `0 … 23` (24 markers) | `charuco_common.BOARDS` |
| Small board ChArUco corners | 35 | derived |
| Small board size (measured) | **228.6 mm × 177.8 mm** (22.86 cm × 17.78 cm) | tape measure |

Both boards live in the `charuco_common.BOARDS` registry and are selected
everywhere with one shared flag, `--board {long,small}` (default `long`), so a
physical board swap is a one-flag change in every script.

### Why a long 4×35 board?

The board is a ~9 mm-thick, 144.78 cm-long (≈1.45 m) strip, not a normal A4
grid. A long strip lets a single capture span the *whole* horizontal field of
view of a camera that is aimed at a long, thin work area, so the corners reach
the image edges where lens distortion is worst and needs the most constraints.
The trade-off is that any single view is geometrically extreme (all points
nearly collinear), which is why the code has extra guards — see
`is_usable_view` below.

### Why a second, small board?

Every view of a 1.45 m strip is close to collinear, so intrinsics fitted from
the strip alone leave the focal length weakly constrained — that is exactly
what the tilt/`fx` warnings in Stage 1 are about. The **small 6×8 board**
(228.6 × 177.8 mm measured, 28 mm squares, 21 mm tags) is the *additional*
intrinsic-calibration target: it is quick to move through genuinely varied
poses, its corners fill a two-dimensional region, and the resulting `K`/`D`
are far better conditioned. The long strip stays the board of choice for
wide-FOV coverage, stereo capture and flatness checks.


Follow the [small-board capture instructions](WORKFLOW.md#23-intrinsics-small-board-one-camera-at-a-time).

---

## 2. Core CV concepts used here

- **Intrinsics** (`camera_matrix` = K, `dist_coeffs` = D): the lens+sensor
  model — focal length (`fx`, `fy`), principal point (`cx`, `cy`), and the 5
  radial/tangential distortion coefficients. They depend on the lens, sensor
  size, resolution, and focus setting — **not** on where the camera is
  mounted.
- **Extrinsics** (stereo `R`, `T`): the rigid rotation and translation from
  camera 0's frame to camera 1's. They are *relative* — the rig's absolute
  height or position is irrelevant to them.
- **World extrinsics** (camera → tank): each camera's pose in a fixed external
  frame defined by the long floor board (`tank_alignment.npz`). Unlike stereo
  extrinsics these *do* encode absolute placement, so they change if the rig is
  moved in the tank.
- **Reprojection error (RMS)**: how far detected corners land from where the
  model predicts. The headline quality number, in pixels.
- **Triangulation**: intersecting the two cameras' rays for the same board
  corner to get a 3D point in millimetres. This is what actually gets
  validated.
- **ChArUco**: a chessboard with ArUco markers in the white squares. Markers
  give robust, unambiguous IDs; the chessboard corners in between give
  sub-pixel-accurate points. Best of both.
- **Stereo rectification** (downstream consumer): uses K/D/R/T to warp both
  images so matching points share a row, enabling disparity/depth.

---


## 3. Calibration implementation

| Module | Role |
|---|---|
| [`charuco_common.py`](common/charuco_common.py) | Board definitions, detector setup and camera settings. |
| [`calibration_capture.py`](calibration_tools/calibration_capture.py) | Direct-board masks, unique IDs, capture acceptance and candidate file writes. |
| [`world_pose.py`](calibration_tools/world_pose.py) | Board-to-tank transforms, per-camera pose fitting and alignment file construction. |
| [`web_calibrate.py`](calibration_tools/web_calibrate.py) | Browser capture and fit for individual, stereo and world modes. |
| [`charuco_geometry_diagnostic.py`](diagnostics/charuco_geometry_diagnostic.py) | Known-corner comparison from saved camera pairs. |
| [`validate_stereo_3d.py`](static_validation/validate_stereo_3d.py) | Static reference capture, manual correspondence labeling and measured truth checks. |
| [`check_flatness.py`](diagnostics/check_flatness.py) | Per-corner residual patterns for locating board defects. |
| [`web_tags.py`](calibration_tools/web_tags.py) | Live board preview and shared browser stream helpers. |

In individual mode, OpenCV fits intrinsics from varied board poses. Each view
needs at least ten corners spanning two rows and two columns. In stereo mode,
each pose needs at least ten shared corner IDs. The stereo solve holds both
intrinsic models fixed and estimates the relative camera transform.

In world mode, place the long board at the measured reference and keep it fixed.
The planar pose solver uses at least six distinct corners for each camera.
Observations from repeated stationary captures are pooled independently for each
camera. The optional `--world-t` and `--world-rpy` flags describe measured board
placement in the tank. The rotation uses fixed-axis XYZ in degrees, composed as
`Rz @ Ry @ Rx`. The file records raw board-to-camera poses, the board-to-tank
placement, and derived camera centers in millimeters.

Follow [the workflow](WORKFLOW.md) for capture, sample counts and validation.
The known-board diagnostic reports expected corner positions, projections and
unconstrained stereo errors. Test measured heights and lengths before relying
on a calibration for surface measurements.

## 6. Output file schemas

**`cam0_intrinsics.npz` / `cam1_intrinsics.npz`**

| Key | Shape | Meaning |
|---|---|---|
| `camera_matrix` | (3, 3) | K = `[[fx,0,cx],[0,fy,cy],[0,0,1]]` |
| `dist_coeffs` | (1, 5) | `[k1, k2, p1, p2, k3]` |
| `image_size` | (2,) | `[width, height]` the intrinsics are valid at |

**`stereo_params.npz`**

| Key | Shape | Meaning |
|---|---|---|
| `K0`, `D0` | (3,3), (1,5) | cam0 intrinsics (echoed) |
| `K1`, `D1` | (3,3), (1,5) | cam1 intrinsics (echoed) |
| `R` | (3,3) | rotation cam0 → cam1 |
| `T` | (3,1) | translation cam0 → cam1, **mm** (`‖T‖` = baseline) |
| `E` | (3,3) | essential matrix |
| `F` | (3,3) | fundamental matrix |

**`tank_alignment.npz`** (board → cameras + board → tank)

| Key | Shape | Meaning |
|---|---|---|
| `R_board_to_cam0`, `t_board_to_cam0` | (3,3), (3,1) | `X_cam0 = R @ X_board + t` from `solvePnP` |
| `R_board_to_cam1`, `t_board_to_cam1` | (3,3), (3,1) | same for cam1 |
| `R_board_to_tank`, `t_board_to_tank` | (3,3), (3,1) | measured board placement: `X_tank = R @ X_board + t` |
| `square_length_mm`, `marker_length_mm` | (,) | board geometry used (44.0, 33.0) |
| `board_size` | (2,) | `[squaresX, squaresY]` = `[4, 35]` |
| `T_world_board` | (4,4) | board→tank transform used (`--tank-t` / `--tank-rpy`) |
| `stereo_scale` | (,) | `provisional` or `validated` |
| `stereo_scale_provisional` | (,) | boolean convenience flag |
| `R_cam0_world`, `t_cam0_world` | (3,3), (3,1) | derived `X_cam0 = R @ X_world + t` |
| `cam0_center_world` | (3,) | cam0 centre in the tank frame, **mm** |
| `R_cam1_world`, `t_cam1_world`, `cam1_center_world` | | same for cam1 |
| `cam0_frames`, `cam1_frames` | (,) | number of pictures combined per camera |
| `board` | (,) | board name (`long`) |
| `image_size` | (2,) | `[width, height]` |

---

## 7. Design decisions & invariants

These are the non-obvious choices baked into the code. Breaking them silently
degrades accuracy.

1. **Everything is locked at capture time.** Autofocus off, manual focus,
   optional manual exposure + white balance. Auto-gain/exposure pulsing moves
   every detected corner uniformly and looks exactly like board motion, which
   also breaks the stillness gate. (`charuco_common.open_camera`)

2. **`StabilizedGrabber` is a stillness gate + sub-pixel averager**
   ([`charuco_common.py`](common/charuco_common.py)). It captures only after the board is still for
   `settle = 6` consecutive frames (median corner motion ≤ `motion_px = 1.5`
   px), averages the last ≤16 frames to cancel detection jitter, and refuses to
   re-capture the *same* pose (`new_pose_px = 4 × motion`). Comparing corner
   **positions** (not just which tag IDs are visible) is what lets a board be
   tilted in place and still count as a new pose — otherwise only in-plane
   translations are seen and focal length stays unconstrained.

3. **Resolution must match everywhere.** `fx`, `fy`, `cx`, `cy` scale with
   pixels; `image_size` is stored and reused by `stereoCalibrate`. Calibrate
   and run at the same width/height.

4. **Focus and working distance must match operation.** Focus changes the
   effective focal length and distortion, so calibrate with the `--focus` value
   you will run with, at roughly the distance you will run at. Distortion
   needs independent validation over the intended working-distance range; a good
   fit at one plane does not establish off-plane or wet-path accuracy.

5. **Separate rigid-rig motion from relative camera motion.** Moving a rigid
   camera pair changes world alignment while potentially preserving stereo R/T.
   Moving either camera relative to the other changes stereo geometry as well.
   Focus/resolution changes require a lens-model check. Validate the applicable
   generation before measurements; keep earlier snapshots unchanged.

6. **Trust `CALIB_FIX_INTRINSIC`.** Stereo only solves geometry; intrinsics come
   from Stage 1. That is why `stereo_params.npz` should echo the same `K0/K1`
   as the individual files.

7. **Measure printed corner spacing; `--board` selects the corresponding model.**
   `charuco_common.BOARDS` holds each board's `square_mm` and its measured
   `size_mm`; every millimetre the pipeline reports is scaled by `square_mm`, so
   the board named on the command line must be the board physically in view —
   and `square_mm` must match the printed tiles, not the nominal layout.

8. **World mode independently fits each camera, while the board and camera
   measurement poses stay fixed.** Repeated stationary observations are allowed.
   The default board-to-tank placement is a placeholder. Survey any physical
   offset/orientation explicitly. Compare full stereo versus world-implied R/T,
   not baseline lengths alone. Disagreement can arise from multiple causes and
   does not prove that a camera or board moved. Keep metric scale provisional
   until independent physical validation.

---

## 8. Diagnostics & troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| Very few false negatives / missed corners | Lighting, focus, or motion blur | Improve lighting, set `--focus`, hold still |
| `WARNING: RMS high` in Stage 1 | Under-constrained solve | Tilt the board 20–45° about **both** axes, many poses |
| `WARNING: implausible fx` | Too little out-of-plane rotation | More tilted poses; ensure the board fills the frame |
| `WARNING: fx/fy` far from 1.0 | Bad detection / degenerate board | Re-check board printing and detection |
| Known-corner or reference-length errors | Camera order, settings, geometry, board scale or reflections | Check the saved-pair report and reference measurements |
| Localized residue on a few corners ([`check_flatness.py`](diagnostics/check_flatness.py)) | Board is bowed/wrinkled/printed wrong | Flatten or reprint the board — **cannot be calibrated away** |
| Uniformly high residue (flatness) | Focus/sharpness/optimisation, not flatness | Fix lighting/focus |

[`check_flatness.py`](diagnostics/check_flatness.py) distinguishes **localized** error (physical board defect,
recurring on the same corners across poses) from **uniform** error (sharpness
or solver precision) — a defect you must fix physically versus one you can tune.

### Historical calibration generations

The repository contains several calibration generations. Inspect the four files
bound to the actual session and their hashes. Historical stereo baselines include
approximately 35.91, 34.24, 33.33 and 103.30 mm; they are not interchangeable.
An old README's focal-length assessment is not evidence about a newer snapshot.
Use the known-board diagnostic and independent length/height controls rather than
recalibrating solely because an earlier document called parameters suspect.

---

## 9. Dependencies and environment

See [the setup section](WORKFLOW.md#1-environment-and-command-conventions).
Use Python 3.10 or newer, one OpenCV contrib distribution with
`aruco.CharucoDetector`, NumPy and Flask. Offline analysis additionally uses
Matplotlib and scikit-learn. `requirements.txt` includes the existing analysis
requirements. `pytest` is a development dependency. Browser tools run without a
desktop display; the documented ROI image picker needs an actual GUI computer.
Machine-specific copied Python 3.6 environments are not an installation method.

---

## 10. Glossary

- **K / camera_matrix** — intrinsic matrix (focal length + principal point).
- **D / dist_coeffs** — lens distortion coefficients.
- **R / T** — stereo rotation and translation (baseline) between the cameras.
- **RMS** — reprojection error, in pixels; lower is better.
- **Known-corner error** — reconstructed position minus the expected board position.
- **Baseline** — distance between the two camera centres (`‖T‖`), in mm.
- **Stillness gate** — capture only when the board has stopped moving, to avoid
  motion blur and cross-camera timing mismatch.
- **ChArUco corner** — the sub-pixel chessboard intersection used as a
  measurement point.
