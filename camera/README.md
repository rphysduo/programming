# RPhys camera tools — start here

Read **[WORKFLOW.md](WORKFLOW.md)** for the complete operating sequence and exact
commands. It covers setup, ROI selection, calibration, validation, video recording,
all-frame labeling, physical profiles, wave features, velocities, suggestions and
prediction. Commands in that guide run from the repository root containing `camera/`.

## Find what you need

| Goal | Guide |
|---|---|
| Install or check the camera environment | [Setup](WORKFLOW.md#1-environment-and-command-conventions) |
| Calibrate or update a moved rig | [Calibration and ROI selection](WORKFLOW.md#2-establish-or-update-calibration) |
| Check known distances/heights | [Static validation](WORKFLOW.md#3-check-static-3-d-measurements) |
| Record waves with web start/stop | [Recording](WORKFLOW.md#4-record-a-new-wave-trial) |
| Annotate existing video frames | [All-frame labeling](WORKFLOW.md#6-label-all-frames-phase-1) |
| Generate profiles/features and review speed | [Extraction](WORKFLOW.md#7-export-geometry-and-measured-profiles-phase-2), [features](WORKFLOW.md#8-measure-wave-shape-phase-3), [tracking](WORKFLOW.md#9-review-wave-identities-and-speeds-phase-4) |
| Evaluate suggestions or build a study dataset | [Suggestions](WORKFLOW.md#10-optional-image-suggestions-phase-5), [dataset](WORKFLOW.md#11-build-a-complete-trial-dataset-phase-6), [prediction](WORKFLOW.md#12-train-and-apply-simple-predictors-phase-7) |
| Understand matrices, board coordinates and APIs | [Calibration reference](CALIBRATION_REFERENCE.md) |
| Interpret known-board errors or earlier fixes | [Diagnostics](diagnostics/README.md), [historical capture fixes](CALIBRATION_FIXES.md) |
| Find wave-analysis implementation modules | [Package index](wave_analysis/README.md) |

## Directory map

| Directory | Responsibility | Start from the repository root |
|---|---|---|
| [`calibration_tools/`](calibration_tools/) | Live board preview, intrinsics, stereo and world alignment | `python -m camera preview` or `python -m camera calibrate --help` |
| [`static_validation/`](static_validation/) | Stationary reference capture, labeling, results and measured truth checks | `python -m camera validate --help` |
| [`recording/`](recording/) | Stereo wave recording, previews, start/stop and still-pair export | `python -m camera record web --help` |
| [`wave_analysis/`](wave_analysis/) | All-frame browser annotation and offline inspection, reconstruction, features, tracking and prediction | `python -m camera analyze --help` |
| [`diagnostics/`](diagnostics/) | Known-corner geometry and board residual analysis | `python -m camera diagnose --help` or `python -m camera flatness --help` |
| [`common/`](common/) | Shared board, camera and stereo geometry | Imported by the tools |
| [`tests/`](tests/) | Hardware-free regression tests | `python -m pytest camera/tests` |

Existing calibration `.npz` files and reference datasets retain their paths.

Install portable dependencies with `python -m pip install -r camera/requirements.txt`
from the repository root; use the working lab environment when already configured.
The two overlapping phase walkthroughs were consolidated into WORKFLOW.md.

## Commands that replaced older scripts

| Older script | Use now |
|---|---|
| `calibrate_individual.py`, `web_calibrate.py --mode individual` | `python -m camera calibrate --mode individual` |
| `calibrate_studio.py`, `web_calibrate.py --mode stereo` | `python -m camera calibrate --mode stereo` |
| `calibrate_world.py`, `web_calibrate.py --mode world` | `python -m camera calibrate --mode world` |
| `detect_charuco.py`, `web_stream.py`, `web_tags.py` | `python -m camera preview` |
| `validate_stereo_3d.py` | `python -m camera validate` |
| `record_stereo_waves.py` | `python -m camera record` |
| `analyze_wave_trial.py` | `python -m camera analyze` |
| `test_calibration.py`, `charuco_geometry_diagnostic.py` | Capture a stationary pair and use `python -m camera diagnose` |
| `demo_wave_analysis.py`, `demo_wave_automation.py` | `python -m camera demo --output-dir outputs/demos/automation_run01` |

See [the workflow](WORKFLOW.md) for required calibration paths, board settings and
the stationary-pair capture command.

Raw video timing, calibration generations and annotation revisions must remain
traceable. A low fit RMS, a point marked valid or a passing synthetic test does
not certify accurate wet-path wave measurement or breaking prediction.
