# RPhys calibration performance and filament-box check

Sources include the GitHub [master snapshot at edd85d2](https://github.com/rphysduo/programming/tree/edd85d2cb990e39b17be03f2b41d24caea0f7fb6), the October–November project handoff (RPhys_Codex_Full_Context_2026-11-03.md), and the lab's box reference values supplied in chat. Twelve unique NPZ files were found in the reachable master history. Copies with the same content are catalogued under the same Git blob and SHA-256. Reported fit metrics and metrics embedded in an NPZ are labeled separately. First Git appearance, experimental run and snapshot copy dates can differ.

## Open in JupyterLab

Open [RPhys_calibration_history.ipynb](RPhys_calibration_history.ipynb) with a
Python 3 kernel that has Matplotlib and IPython. Extract the whole ZIP so the
CSV inputs stay next to the notebook. Use **Run All** to regenerate the nine
PNG graphs and the PDF plot book in the same folder.

```bash
jupyter lab RPhys_calibration_history.ipynb
```

## Calibration fits

- **Individual intrinsics**. October 19 ChArUco fits used 20 captures per camera and had reported RMS of 0.4826 px for cam0 and 0.4037 px for cam1. The older parameters discussed October 14 were approximately fx/fy of 245/335 px for cam0 and 283/355 px for cam1. Their per-camera RMS and capture setup are unavailable. The separate 1.5–3 px troubleshooting observation cannot be assigned to a saved run. All later saved stereo calibrations use the October 19 intrinsics. [Graph](01_individual_intrinsics.png) · [RMS CSV](intrinsic_rms.csv) · [Parameter history](intrinsic_parameter_history.csv) · [Troubleshooting observation](intrinsic_troubleshooting_observations.csv)
- **Stereo**. The October 19 0.8871 px fit used 15 pairs and no drops, then worsened to about 1.10 px in one October 29 attempt and reached about 0.77 px in the final October 29 solve. November 3 registered 0.9185 px. The November 7 new-mount solve recorded 0.4971 px, about 46% below November 3 and 44% below the initial reported run. The baseline changed from 33.33 mm to 103.30 mm between the two November runs. These comparisons are between fitting data from distinct runs. [Graph](02_stereo_fit.png) · [CSV](stereo_rms.csv)
- **World alignment**. The first October 22 fit reported 1.97/2.35 px for cam0/cam1. After flattening the board, the same-day fit was 1.31/1.86 px. The October 26 fit was 1.55/1.99 px and October 29 was 1.18/1.62 px. The October 26 and 29 console screenshots each record 10 images per camera and zero drops. The lowest documented pair, November 3, was 1.062/1.511 px. Three later world variants first appear in Git on November 9. Their cam0/cam1 fits were 1.894/2.430, 1.940/1.911, and 2.517/2.745 px. These are independent fits to the world board, and the graph identifies the three same-commit variants without assuming an exact order within that day. [Graph](03_world_alignment.png) · [CSV](world_rms.csv)

## Geometry checks outside the fits

- **Stereo and world agreement**. For stereo convention X1 = R X0 + T, the independent world poses imply Rw = R1 R0ᵀ and Tw = t1 − Rw t0. The charts plot ‖T − Tw‖ and the angle of Rw Rᵀ. The October 26 configuration differed by 6.193 mm and 1.879°. The validated session folder with the flipped board used the November new-mount stereo and differed by 2.584 mm and 0.536°. These describe agreement between models. The fitted-world RMS of that variant was higher than the November 3 fit. [Graph](04_stereo_world_consistency.png) · [CSV](stereo_world_consistency.csv)
- **Saved dry still pairs**. Median Sampson epipolar residuals in four saved checks were 4.936, 5.610, 2.495 and 1.160 px in date order. Cam0/cam1 reprojection medians changed from 3.954/3.958 px in the November 3 reconstruction set to 0.850/0.805 px in the November 9 flipped-board set. The two middle sets shared the same stereo file despite different residuals. Per-session targets, labels, calibration and viewing conditions differ. The updated graph shows all finite saved residuals by camera and metric with boxplots for their spread. The underlying click-level values are included. [Per-point residuals](saved_dry_residuals.csv) The October 27 file has two clicks with unavailable saved residuals. [Graph](06_dry_validation.png) · [CSV](saved_static_validation_summary.csv)
- **October 29 known board**. In the documented reprocessing of one raw pair, 40 coherent board corners yielded 3.580/3.554 px stereo reprojection RMS, 141.486 mm median free stereo position error, and 155.908 mm position RMSE. The independent world-pose projections had 1.318/1.274 px RMS on that pair. This is a separate test from the reported 0.77 px stereo fitting RMS. No equivalent later test on the same reference and protocol was available. [Graph](09_oct29_known_board_check.png) · [Diagnostic source](https://github.com/rphysduo/programming/blob/edd85d2cb990e39b17be03f2b41d24caea0f7fb6/camera/diagnostics/README.md) · [CSV](oct29_known_board_diagnostic.csv)

## Baseline history and reference measurements

The new baseline graph includes the stereo and world estimates and the chat's
visible lens-center separations of 38 mm (Oct 19), roughly 40 mm (Oct 26),
and 34.24 mm (Oct 29). These measurements don't directly identify the cameras'
optical centers. [Graph](07_baseline_history.png) · [Observations](physical_baseline_observations.csv)

The reference inventory records the small-board square-size change, the
155 mm blue-dot ruler span, and the roughly 600 mm longitudinal ramp reference.
The ruler and ramp entries need confirmed correspondence IDs before they can
be treated as measured errors. [Reference inventory](physical_reference_inventory.csv)

## Filament-box axis changes

Recording [wave_20261201_133403_829935](https://github.com/rphysduo/programming/tree/edd85d2cb990e39b17be03f2b41d24caea0f7fb6/outputs/wave_20261201_133403_829935) uses the new-mount stereo calibration with the flipped-board world snapshot. In the latest two annotated video pairs, seven two-view matches are marked Uncertain.

The comparison uses **absolute components** of the difference between two reconstructed board XYZ points. The axes are provisionally matched to the supplied box-axis changes using the dominant component and the marked camera views. The matches lack named physical corner or edge IDs, and alignment between the supplied measurement axes and saved board axes has not been independently verified. Marker numbers are local to each frame pair. P1–P2 on pair 0 and P1–P2 on pair 1 describe different physical separations.

| Axis and provisional correspondence | Lab reference | Reconstructed component | Signed difference |
|---|---:|---:|---:|---|
| X, pair 0 P1–P2 | ≈69 mm | 69.29 mm | ≈+0.29 mm |
| Y, pair 0 P3–P5 | 207–209 mm | 200.17 mm | −8.83 to −6.83 mm |
| Z, pair 0 P1–P3 | 216–218 mm | 214.13 mm | −3.87 to −1.87 mm |
| Z, pair 0 P2–P4 | 216–218 mm | 226.32 mm | +8.32 to +10.32 mm |
| Z, pair 1 P1–P2 | 216–218 mm | 236.93 mm | +18.93 to +20.93 mm |

For reported intervals [L, U], signed absolute error spans [estimate − U, estimate − L] and relative error spans [estimate/U − 1, estimate/L − 1]. The X reference is approximate. The largest reconstructed Z change is 8.69–9.69% above the supplied reference. The comparison evaluates provisional dimensional offsets and provides no independently surveyed absolute positions.

[Measured-versus-reconstructed graph](05_filament_box.png) · [Signed-error graph](08_box_signed_errors.png) · [Axis errors](box_axis_errors.csv) · [Marked camera views](box_click_review.jpg) · [Raw clicks and reconstructed XYZ](box_points.csv) · [Euclidean pairwise distances](box_pairwise_distances.csv)

## Downloads

The [plot book](calibration_plots.pdf) includes all nine figures. The individual PNGs and the CSVs carry the complete numerical series. Blank values denote unavailable quantities. [Historical artifact catalog](calibration_artifact_history.csv)
