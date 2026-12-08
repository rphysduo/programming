"""Render paper and slide figures from the frozen analysis tables."""
import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from analyze import DATA, load

HERE = DATA.parent
DEST = HERE / "figures"
WAVES = ["#007C83", "#B65431", "#4966A6", "#996600", "#92548D", "#3F783A", "#4F566A"]
SUBSET = {"All": "#286D9D", "MAD": "#BD6035", "Ordered 30 mm": "#35816B",
          "Ordered + MAD": "#735591"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.labelcolor": "#162C3B", "text.color": "#162C3B",
    "axes.edgecolor": "#95A4AE", "axes.titleweight": "bold", "grid.color": "#DDE5EA",
    "pdf.fonttype": 42, "svg.fonttype": "none", "axes.axisbelow": True,
})


def make(title, nrows, ncols, size):
    fig, axes = plt.subplots(nrows, ncols, figsize=size, layout="constrained", squeeze=False)
    fig.suptitle(title, x=0.02, ha="left", fontsize=17, weight="bold")
    for ax in axes.flat:
        ax.grid(axis="y", linewidth=0.6)
    return fig, axes


def export(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(DEST / f"{name}.{ext}", dpi=300 if ext == "png" else 180, facecolor="white")
    plt.close(fig)


def legend(axes):
    """Place a shared wave key inside the specified panel."""
    handles = [Line2D([], [], color=color, marker="o", label=str(i)) for i, color in enumerate(WAVES, 1)]
    axes.legend(handles=handles, title="Wave", ncol=4, frameon=False, loc="best", fontsize=8)


def motion(pre, waves):
    fig, axes = make("Crest motion toward visible breaking", 2, 2, (10.8, 7.0))
    panels = [(axes[0, 0], "peak_cam0_u_px", "cam0  |  Crest column (px)"),
              (axes[0, 1], "peak_cam1_u_px", "cam1  |  Crest column (px)"),
              (axes[1, 0], "crest_progress_mm", "Downstream board coordinate −Y (mm)")]
    for ax, feature, label in panels:
        for wave, group in pre.groupby("wave"):
            trail = group.sort_values("lead_s")
            time = trail.lead_s if feature == "crest_progress_mm" else (
                trail.onset_s - trail[f"{feature.split('_')[1]}_time_s"])
            ax.plot(time, trail[feature], "o-", ms=4, lw=1.3, color=WAVES[int(wave) - 1])
        ax.set(xlabel="Time before first visible breaking (s)", ylabel=label, xlim=(0.73, 0))
    legend(axes[0, 0])
    ax = axes[1, 1]
    for _, row in waves.iterrows():
        color = WAVES[int(row.wave) - 1]
        ax.plot(row.wave, row.crest_m_per_s, "o", color=color)
        ax.plot(row.wave, row.crest_theil_sen_m_per_s, marker="D", color=color, mfc="white")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#4D6374", label="OLS"),
                       Line2D([], [], marker="D", ls="", mfc="white", color="#4D6374", label="Theil–Sen")],
              frameon=False, loc="lower right")
    ax.set(xlabel="Wave", ylabel="Board-axis crest rate (m/s)", xticks=waves.wave, ylim=(0.49, 0.81))
    export(fig, "01_crest_motion")


def timing(waves, runs):
    fig, axes = make("Breaking labels and the camera sampling limit", 2, 2, (10.8, 7.0))
    a, b, c, d = axes.flat
    for _, row in waves.iterrows():
        color = WAVES[int(row.wave) - 1]
        a.hlines(row.wave, row.onset_s - row.first_lead_s, row.onset_s - row.last_lead_s, color=color, linewidth=4)
        a.plot(row.onset_s, row.wave, "D", color=color, ms=4)
    a.set(xlabel="Recording time (s)", ylabel="Wave", yticks=waves.wave,
          title="Annotated window and first visible breaking")
    b.plot(waves.wave.iloc[1:], waves.inter_onset_s.iloc[1:], color="#286D9D", marker="o")
    b.axhline(waves.inter_onset_s.median(), color="#7A8590", ls="--")
    b.set(xlabel="Wave", ylabel="Time since previous onset (s)", xticks=waves.wave.iloc[1:],
          title="Spacing between marked events")
    y = np.arange(len(runs))
    c.scatter(runs.cam0_observed_fps, y - .12, color=WAVES[0], label="cam0")
    c.scatter(runs.cam1_observed_fps, y + .12, color=WAVES[1], label="cam1")
    c.set(yticks=y, yticklabels=runs.label, xlabel="Observed delivery rate (frames/s)", title="Actual rates by recording")
    c.legend(loc="lower right", frameon=False, fontsize=8)
    d.hlines(y, runs.median_host_gap_ms, runs.p95_host_gap_ms, color="#7F9DAE", lw=2)
    d.scatter(runs.median_host_gap_ms, y, color=WAVES[0], label="Median")
    d.scatter(runs.p95_host_gap_ms, y, color=WAVES[1], label="95th percentile")
    d.set(yticks=y, yticklabels=runs.label, xlabel="Absolute host read gap (ms)", title="Time gaps between paired reads")
    d.legend(loc="upper center", bbox_to_anchor=(.5, -.15), frameon=False, fontsize=8, ncol=2)
    export(fig, "02_breaking_timing")


def shape(pre):
    fig, axes = make("Crest-to-trough geometry before visible breaking", 2, 2, (10.8, 7.1))
    for ax, name, label in zip(axes.flat, ("drop_mm", "run_mm", "chord_mm", "secant"),
                               ("Board-normal drop (mm)", "Longitudinal separation (mm)",
                                "Stereo chord (mm)", "Board-axis secant (dimensionless)")):
        for side, color, mark in (("front", "#286D9D", "o"), ("back", "#B65431", "s")):
            rows = pre.dropna(subset=[f"{side}_{name}"])
            passed = rows[f"{side}_profile_30"]
            ax.scatter(rows.loc[~passed, "lead_s"], rows.loc[~passed, f"{side}_{name}"],
                       edgecolors=color, marker=mark, facecolors="none", s=29, alpha=.75)
            ax.scatter(rows.loc[passed, "lead_s"], rows.loc[passed, f"{side}_{name}"],
                       color=color, marker=mark, s=28, alpha=.83)
        ax.set(xlim=(.73, 0), xlabel="Time before first visible breaking (s)", ylabel=label)
    axes[1, 1].set(yscale="log")
    axes[0, 0].legend(handles=[
        Line2D([], [], color="#286D9D", ls="", marker="o", label="Front trough"),
        Line2D([], [], color="#B65431", ls="", marker="s", label="Back trough"),
        Line2D([], [], color="#657981", ls="", marker="o", mfc="none", label="Outside profile subset"),
    ], frameon=False, fontsize=8, loc="best")
    export(fig, "03_crest_trough_measurements")


def triads(pre):
    both = pre[pre.trio_measured]
    ordered = both[both.triad_profile_30]
    fig, axes = make("Front–back asymmetry in the reconstructed landmarks", 1, 3, (12.1, 4.3))
    for ax, metric, unit in zip(axes.flat[:2], ("drop", "run"), ("Board-normal drop (mm)", "Board-Y separation (mm)")):
        for wave, rows in both.groupby("wave"):
            for passed, sub in rows.groupby("triad_profile_30"):
                color = WAVES[wave - 1]
                ax.scatter(sub[f"front_{metric}_mm"], sub[f"back_{metric}_mm"],
                           facecolors=color if passed else "none", edgecolors=color, s=42)
        limit = max(both[f"front_{metric}_mm"].max(), both[f"back_{metric}_mm"].max()) * 1.04
        ax.plot([0, limit], [0, limit], lw=0.9, ls="--", color="#718593")
        ax.set(xlim=(0, limit), ylim=(0, limit), title=unit, xlabel="Front", ylabel="Back", aspect="equal")
    ax = axes[0, 2]
    for _, row in ordered.iterrows():
        ax.plot([-row.back_run_mm, 0, row.front_run_mm],
                [-row.back_drop_mm, 0, -row.front_drop_mm],
                "o-", color=WAVES[int(row.wave) - 1], alpha=.83, ms=3, lw=1)
    ax.axvline(0, lw=.6, color="#8F9DA6")
    ax.set(title="Seven ordered triplets", xlabel="Position relative to crest (mm)", ylabel="Board-normal difference (mm)")
    export(fig, "04_front_back_asymmetry")


def sensitivity(pre, stats, correlations):
    fig, axes = make("Which apparent patterns survive sensitivity checks?", 2, 2, (11.1, 7.5))
    for ax, key, title, ylabel in zip(axes[0], ("front_chord_mm", "front_secant"),
                                     ("Front chord", "Front secant"), ("Chord (mm)", "Secant (dimensionless)")):
        groups = stats[stats.metric.eq(key)].set_index("subset")
        groups = groups.rename(index={"Ordered 30 mm + MAD": "Ordered + MAD"})
        for i, (subset, color) in enumerate(SUBSET.items()):
            row = groups.loc[subset]
            ax.errorbar(i, row["median"], yerr=[[row["median"] - row.q1], [row.q3 - row["median"]]],
                        color=color, marker="o", capsize=5, markersize=6)
        ax.set(xticks=range(len(SUBSET)), xticklabels=[f"{s}\n(n={int(groups.loc[s,'n'])})" for s in SUBSET],
               ylabel=ylabel, title=title, ylim=(0, None))
        ax.tick_params(axis="x", labelsize=8)
    targets = {"front_chord_mm":"Front chord", "front_drop_mm":"Front drop", "back_drop_mm":"Back drop",
               "front_secant":"Front secant", "drop_difference_mm":"Drop difference"}
    rows = correlations[(correlations.x == "lead_s") & correlations.y.isin(targets)].replace(
        {"subset": {"Ordered 30 mm + MAD": "Ordered + MAD"}})
    ax = axes[1, 0]
    for j, (subset, color) in enumerate(SUBSET.items()):
        vals = rows[rows.subset == subset].set_index("y").reindex(targets)
        ax.scatter(vals.within_wave_r, np.arange(len(targets)) + (j-1.5)*.17, color=color, label=subset, s=28)
    ax.axvline(0, lw=.8, color="#81909A")
    ax.set(xlim=(-1, 1), yticks=range(len(targets)), yticklabels=targets.values(),
           xlabel="Within-wave Pearson r vs. time before breaking", title="Timing associations")
    ax.invert_yaxis()
    ax.legend(loc="upper left", bbox_to_anchor=(0, -.21), frameon=False, fontsize=8, ncol=2)
    ax = axes[1, 1]
    for wave, block in pre.groupby("wave"):
        ax.scatter(block.front_dy_mm, block.front_dx_mm.abs(), c=WAVES[wave-1], s=24)
    ax.axhline(30, lw=1.0, ls="--", color="#6B8C85")
    ax.axvline(0, lw=1.0, ls="--", color="#6B8C85")
    ax.set(xlabel="Signed front-trough board-Y offset (mm)", ylabel="Absolute transverse offset (mm)",
           title="Profile-order and transverse checks")
    export(fig, "05_outlier_sensitivity")


def calibration():
    stereo, world, box, square = (load(s) for s in ("stereo_rms", "world_rms", "dec1_box_reference", "nov5_known_square"))
    fig, axes = make("Calibration fit and dry-reference dimensional checks", 2, 2, (10.9, 7.3))
    a, b, c, d = axes.flat
    a.plot(range(len(stereo)), stereo.rms_px, color=WAVES[0], marker="o")
    a.set(xticks=range(len(stereo)), xticklabels=[s.replace("\\n", "\n") for s in stereo.run],
          ylabel="Fit RMS (px)", title="Stereo fits by calibration generation", ylim=(0, 1.3))
    a.tick_params(axis="x", labelsize=8)
    for i, (col, label) in enumerate((("cam0_rms_px", "cam0"), ("cam1_rms_px", "cam1"))):
        b.plot(range(len(world)), world[col], marker="o", ms=4, label=label, color=WAVES[i])
    b.set(xticks=range(len(world)), xticklabels=["Oct 22\nfirst", "Oct 22\nflat", "Oct 26", "Oct 29",
            "Nov 3", "Nov 9\nmount", "Nov 9\ncheck", "Nov 9\nflipped"],
          title="Board-pose fits", ylabel="Fit RMS (px)", ylim=(0, 3.2))
    b.tick_params(axis="x", labelsize=7)
    b.legend(frameon=False, loc="upper left", fontsize=8)
    for i, (kind, sub) in enumerate(square.groupby("kind", sort=False)):
        c.scatter(sub.pair + (i - .5) * .14, sub.signed_difference_pct,
                  color=WAVES[i], marker=("o", "s")[i], s=23, label=kind)
    c.axhline(0, color="#81909A", lw=.8)
    c.set(xlabel="Saved dry reference pair", xticks=sorted(square.pair.unique()), ylabel="Distance difference (%)",
          title="Nominal 140 mm square")
    c.legend(frameon=False)
    y = np.arange(len(box))
    lo = box.estimate_absolute_component_mm - box.truth_high_mm
    hi = box.estimate_absolute_component_mm - box.truth_low_mm
    d.hlines(y, lo, hi, color=WAVES[1], lw=3)
    d.scatter((lo+hi)/2, y, color=WAVES[1], s=25)
    d.axvline(0, color="#81909A", lw=.8)
    d.set(yticks=y, yticklabels=[f"{r.axis}  pair {r.pair} · {r.point_a}–{r.point_b}" for r in box.itertuples()],
          xlabel="Reconstructed minus reference component (mm)", title="December 1 box (provisional correspondences)")
    d.invert_yaxis()
    export(fig, "06_calibration_and_dry_checks")


def examples(repo):
    """Show source-camera landmarks as annotated, using original video frame indices."""
    import cv2

    trial = "wave_20261119_141648_887019"
    video = repo / "outputs" / trial / "video"
    points, pairs = load("raw_points"), load("raw_pairs").set_index("pair")
    fig, axes = make("Saved crest and trough clicks in two stereo pairs", 2, 2, (11.6, 7.2))
    feature_style = {"peak": ("#FFDB64", "o", "Crest"), "front_trough": ("#60D7FF", "s", "Front trough"),
                     "back_trough": ("#FA9DC3", "^", "Back trough")}
    for col, camera in enumerate(("cam0", "cam1")):
        reader = cv2.VideoCapture(str(video / f"{camera}.avi"))
        try:
            for row, pair in enumerate((10, 93)):
                frame_id = int(pairs.loc[pair, f"{camera}_frame"])
                reader.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
                ok, frame = reader.read()
                if not ok:
                    raise ValueError(f"Could not read {camera} frame {frame_id}")
                ax = axes[row, col]
                ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                for point in points[points.pair == pair].to_dict("records"):
                    color, mark, _ = feature_style[point["feature"]]
                    x, y = (point[f"{camera}_{axis}_px"] for axis in "uv")
                    ax.scatter(x, y, marker=mark, c="black", s=123, linewidths=1)
                    ax.scatter(x, y, marker=mark, edgecolors=color, facecolors="none", s=92, linewidths=1.6)
                ax.set_title(f"Pair {pair} · {camera} frame {frame_id}", fontsize=10, loc="left")
                ax.set_axis_off()
        finally:
            reader.release()
    axes[0, 1].legend(handles=[Line2D([], [], marker=m, ls="", color=c, label=l) for c,m,l in feature_style.values()],
                      loc="lower left", facecolor="#244553", labelcolor="white", framealpha=.9, fontsize=8)
    export(fig, "07_annotation_examples")


def main(repo=None):
    DEST.mkdir(exist_ok=True)
    pre, waves, runs, stats, correlations = (load(name) for name in (
        "preonset_geometry", "wave_summary", "recording_timing", "descriptive_statistics", "correlations"))
    motion(pre, waves)
    timing(waves, runs)
    shape(pre)
    triads(pre)
    sensitivity(pre, stats, correlations)
    calibration()
    if repo is not None:
        examples(repo)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, help="Local camera checkout for source-video examples")
    main(parser.parse_args().repo)
