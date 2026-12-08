"""Compute descriptive wave geometry and robustness tables from the saved snapshot."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import theilslopes

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
# Scale is in board coordinates. The 30 mm tolerance is a sensitivity choice
# for an approximately common transverse slice, with 15 and 50 mm also tested.
SAME_SLICE_MM = 30.0
MAD_LIMIT = 3.5


def load(name):
    return pd.read_csv(DATA / f"{name}.csv")


def save(name, frame):
    frame.to_csv(DATA / f"{name}.csv", index=False, float_format="%.10g")


def derive_pairs(pairs, points, onsets):
    """Resolve per-pair features and compute signed board components."""
    values = ["board_x_mm", "board_y_mm", "board_z_mm", "cam0_u_px", "cam1_u_px"]
    well_labeled = points.loc[points.feature.isin(["peak", "front_trough", "back_trough"])]
    if well_labeled.duplicated(["pair", "feature"]).any():
        raise ValueError("Resolve multiple annotations of the same feature before pairing")
    wide = well_labeled.pivot(index="pair", columns="feature", values=values)
    wide.columns = [f"{feature}_{value}" for value, feature in wide.columns]
    frame = pairs.merge(wide.reset_index(), on="pair", validate="1:1")
    frame = pd.merge_asof(frame.sort_values("pair"), onsets[["pair", "wave", "onset_s"]].sort_values("pair"),
                          on="pair", direction="forward")
    frame["lead_s"] = frame["onset_s"] - frame["available_s"]
    frame["crest_progress_mm"] = -frame["peak_board_y_mm"]
    frame["eligible_preonset"] = frame["lead_s"] > 0
    for side in ("front", "back"):
        for axis in "xyz":
            frame[f"{side}_d{axis}_mm"] = frame[f"{side}_trough_board_{axis}_mm"] - frame[f"peak_board_{axis}_mm"]
        dx, dy, dz = (frame[f"{side}_d{axis}_mm"] for axis in "xyz")
        frame[f"{side}_drop_mm"] = dz
        frame[f"{side}_run_mm"] = dy.abs()
        frame[f"{side}_chord_mm"] = np.sqrt(dx**2 + dy**2 + dz**2)
        frame[f"{side}_secant"] = dz / dy.abs().replace(0, np.nan)
        for camera in ("cam0", "cam1"):
            frame[f"{side}_{camera}_du_px"] = frame[f"{side}_trough_{camera}_u_px"] - frame[f"peak_{camera}_u_px"]
    frame["drop_difference_mm"] = frame["front_drop_mm"] - frame["back_drop_mm"]
    frame["run_difference_mm"] = frame["back_run_mm"] - frame["front_run_mm"]
    frame["trough_span_mm"] = (frame["back_dy_mm"] - frame["front_dy_mm"]).abs()
    frame["front_run_fraction"] = frame["front_run_mm"] / (frame["front_run_mm"] + frame["back_run_mm"])
    frame["front_order"] = (frame["front_dy_mm"] < 0) & (frame["front_drop_mm"] > 0)
    frame["back_order"] = (frame["back_dy_mm"] > 0) & (frame["back_drop_mm"] > 0)
    frame["triad_order"] = frame["front_order"] & frame["back_order"]
    for limit in (15, 30, 50):
        frame[f"front_profile_{limit}"] = frame["front_order"] & (frame["front_dx_mm"].abs() <= limit)
        frame[f"back_profile_{limit}"] = frame["back_order"] & (frame["back_dx_mm"].abs() <= limit)
        frame[f"triad_profile_{limit}"] = frame[f"front_profile_{limit}"] & frame[f"back_profile_{limit}"]
    frame["trio_measured"] = frame["back_drop_mm"].notna() & frame["front_drop_mm"].notna()
    return frame


def distinct_stereo(group):
    """Choose a disjoint stereo track, preferring smaller host gaps for reused frames."""
    used0, used1, keep = set(), set(), []
    for idx, row in group.sort_values(["host_gap_ms", "pair"]).iterrows():
        if row.cam0_frame in used0 or row.cam1_frame in used1:
            continue
        used0.add(row.cam0_frame)
        used1.add(row.cam1_frame)
        keep.append(idx)
    return group.loc[keep].sort_values("time_s")


def fitted(x, y):
    """Return ordinary and robust linear rates and R², where time supports a fit."""
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 3 or len(np.unique(x)) < 3:
        return np.nan, np.nan, np.nan
    slope, offset = np.polyfit(x, y, 1)
    squared = np.sum((y - y.mean()) ** 2)
    r2 = 1 - np.sum((y - (x * slope + offset)) ** 2) / squared if squared else np.nan
    return slope, theilslopes(y, x).slope, r2


def by_wave(pre, onsets):
    """Summarize one breaking event and its preceding landmarks per row."""
    out = onsets.copy()
    out["previous_sample_ms"] = 1000 * (out.onset_s - out.previous_camera_sample_s)
    out["inter_onset_s"] = out.onset_s.diff()
    for wave, group in pre.groupby("wave"):
        i = out.index[out.wave == wave][0]
        track = distinct_stereo(group)
        out.loc[i, ["landmark_pairs", "trios", "ordered_30_trios", "distinct_stereo_pairs"]] = [
            len(group), group.trio_measured.sum(), group.triad_profile_30.sum(), len(track)]
        rate, robust, r2 = fitted(track.time_s, track.crest_progress_mm / 1000)
        out.loc[i, ["crest_m_per_s", "crest_theil_sen_m_per_s", "crest_fit_r2"]] = [rate, robust, r2]
        for camera in ("cam0", "cam1"):
            camera_track = group.sort_values(["host_gap_ms", "pair"]).drop_duplicates(f"{camera}_frame")
            rate, _, r2 = fitted(camera_track[f"{camera}_time_s"], camera_track[f"peak_{camera}_u_px"])
            out.loc[i, [f"{camera}_crest_px_per_s", f"{camera}_fit_r2"]] = [rate, r2]
        out.loc[i, ["first_lead_s", "last_lead_s"]] = [group.lead_s.max(), group.lead_s.min()]
        for metric in ("front_chord_mm", "front_drop_mm", "back_drop_mm", "drop_difference_mm"):
            samples = group.sort_values("available_s")[metric].dropna()
            if len(samples) >= 2:
                out.loc[i, f"{metric}_last_minus_first"] = samples.iloc[-1] - samples.iloc[0]
    return out


METRICS = [
    "front_chord_mm", "back_chord_mm", "front_drop_mm", "back_drop_mm", "front_run_mm", "back_run_mm",
    "front_secant", "back_secant", "drop_difference_mm", "run_difference_mm",
    "front_run_fraction", "trough_span_mm",
]
RELATIONSHIPS = [
    ("lead_s", "crest_progress_mm"), ("lead_s", "front_chord_mm"), ("lead_s", "back_chord_mm"),
    ("lead_s", "front_drop_mm"), ("lead_s", "back_drop_mm"), ("lead_s", "front_run_mm"),
    ("lead_s", "back_run_mm"), ("lead_s", "front_secant"), ("lead_s", "back_secant"),
    ("lead_s", "drop_difference_mm"), ("lead_s", "front_run_fraction"),
    ("front_drop_mm", "back_drop_mm"), ("front_run_mm", "back_run_mm"),
    ("host_gap_ms", "front_chord_mm"), ("host_gap_ms", "back_chord_mm"),
    ("host_gap_ms", "front_drop_mm"), ("host_gap_ms", "back_drop_mm"),
]


def scope(frame, metric, limit):
    """Limit a shape metric to its relevant ordered, near-common-slice profiles."""
    side = metric.split("_")[0]
    if metric == "front_run_fraction" or side not in {"front", "back"}:
        return frame[f"triad_profile_{limit}"]
    return frame[f"{side}_profile_{limit}"]


def outliers(pre):
    """Flag tail observations by metric with modified z > 3.5 in absolute value."""
    thresholds, flagged = [], []
    for name in METRICS:
        series = pre[name].dropna()
        median = series.median()
        mad = (series - median).abs().median()
        score = 0.67448975 * (series - median) / mad if mad > 0 else pd.Series(np.nan, index=series.index)
        extreme = score.abs() > MAD_LIMIT
        pre[f"{name}_mad_flag"] = score.reindex(pre.index).abs() > MAD_LIMIT
        thresholds.append(dict(metric=name, n=len(series), median=median, mad=mad, excluded=int(extreme.sum())))
        for idx in score.index[extreme]:
            row = pre.loc[idx]
            flagged.append(dict(metric=name, wave=row.wave, pair=row.pair, value=series.loc[idx],
                                modified_z=score.loc[idx]))
    return pd.DataFrame(thresholds), pd.DataFrame(flagged)


def summarize(pre):
    """Provide the unfiltered distribution, MAD sensitivity, and fit-for-shape subsets."""
    result = []
    for key in METRICS:
        groups = {"All": pre, "MAD": pre.loc[~pre[f"{key}_mad_flag"]]}
        groups.update({f"Ordered {lim} mm": pre.loc[scope(pre, key, lim)] for lim in (15, 30, 50)})
        groups["Ordered 30 mm + MAD"] = groups["Ordered 30 mm"].loc[~pre[f"{key}_mad_flag"]]
        for label, frame in groups.items():
            sample = frame.loc[frame[key].notna()]
            vals = sample[key]
            result.append(dict(metric=key, subset=label, n=len(vals), waves=sample.wave.nunique(),
                               mean=vals.mean(), sd=vals.std(), median=vals.median(),
                               q1=vals.quantile(.25), q3=vals.quantile(.75),
                               minimum=vals.min(), maximum=vals.max()))
    return pd.DataFrame(result)


def corr(frame, x, y, method="pearson", within=False):
    """Descriptive correlation, optionally after centering each wave."""
    values = frame[[x, y]].copy()
    if within:
        values -= values.groupby(frame.wave).transform("mean")
    if len(values) < 3 or (values.nunique() < 2).any():
        return np.nan
    return values[x].corr(values[y], method=method)


def correlations(pre):
    """Compare pooled, within-wave and leave-one-wave-out associations."""
    out = []
    for x, y in RELATIONSHIPS:
        measured = pre.dropna(subset=[x, y])
        trimmed = measured.copy()
        ordered = measured.copy()
        for metric in (x, y):
            if metric in METRICS:
                trimmed = trimmed.loc[~trimmed[f"{metric}_mad_flag"]]
                ordered = ordered.loc[scope(ordered, metric, int(SAME_SLICE_MM))]
        dedup = pd.concat([distinct_stereo(block) for _, block in measured.groupby("wave")])
        groups = {"All": measured, "MAD": trimmed, "Ordered 30 mm": ordered,
                  "Ordered 30 mm + MAD": ordered.loc[ordered.index.intersection(trimmed.index)],
                  "Distinct stereo frames": dedup}
        for label, sample in groups.items():
            counts = sample.groupby("wave").size()
            repeated = sample[sample.wave.isin(counts[counts >= 2].index)]
            within = corr(repeated, x, y, within=True) if len(repeated) >= 4 and repeated.wave.nunique() >= 2 else np.nan
            leave = [corr(repeated.loc[repeated.wave != wave], x, y, within=True)
                     for wave in repeated.wave.unique()] if repeated.wave.nunique() >= 3 else []
            finite = [v for v in leave if np.isfinite(v)]
            out.append(dict(x=x, y=y, subset=label, pairs=len(sample), waves=sample.wave.nunique(),
                            pearson_r=corr(sample, x, y), spearman_rho=corr(sample, x, y, "spearman"),
                            within_wave_r=within, within_pairs=len(repeated), repeated_waves=repeated.wave.nunique(),
                            loo_within_min=min(finite, default=np.nan), loo_within_max=max(finite, default=np.nan)))
    return pd.DataFrame(out)


def asymmetry(pre):
    """Compare complete triplets and retain the two cameras' pixel-domain checks."""
    trios = pre.loc[pre.trio_measured]
    out = []
    for label, group in {"All": trios, **{
        f"Ordered {limit} mm": trios.loc[trios[f"triad_profile_{limit}"]] for limit in (15, 30, 50)
    }}.items():
        out.append(dict(
            subset=label, n=len(group), waves=group.wave.nunique(),
            front_drop_larger=int((group.drop_difference_mm > 0).sum()),
            median_front_drop_mm=group.front_drop_mm.median(),
            median_back_drop_mm=group.back_drop_mm.median(),
            paired_drop_difference_mm=group.drop_difference_mm.median(),
            back_run_larger=int((group.run_difference_mm > 0).sum()),
            median_front_run_mm=group.front_run_mm.median(),
            median_back_run_mm=group.back_run_mm.median(),
            paired_run_difference_mm=group.run_difference_mm.median(),
            front_secant_larger=int((group.front_secant > group.back_secant).sum()),
            front_run_fraction=group.front_run_fraction.median(),
            **{f"back_pixel_separation_larger_{cam}": int((
                group[f"back_{cam}_du_px"].abs() > group[f"front_{cam}_du_px"].abs()).sum())
               for cam in ("cam0", "cam1")},
        ))
    return pd.DataFrame(out)


def endpoint_changes(pre):
    """Compare first and last usable measurements within each wave."""
    out = []
    for metric in METRICS:
        groups = {"All": pre, "MAD": pre.loc[~pre[f"{metric}_mad_flag"]],
                  "Ordered 30 mm": pre.loc[scope(pre, metric, 30)]}
        for label, frame in groups.items():
            for wave, group in frame.dropna(subset=[metric]).sort_values("available_s").groupby("wave"):
                if len(group) < 2:
                    continue
                first, last = group.iloc[0], group.iloc[-1]
                out.append(dict(metric=metric, subset=label, wave=wave, n=len(group),
                                first_pair=first.pair, last_pair=last.pair,
                                sample_span_s=last.available_s-first.available_s,
                                first=first[metric], last=last[metric], change=last[metric]-first[metric]))
    return pd.DataFrame(out)


def main():
    pairs, points, onsets = (load(name) for name in ("raw_pairs", "raw_points", "onset_labels"))
    frame = derive_pairs(pairs, points, onsets)
    pre = frame.loc[frame.eligible_preonset].copy()
    thresholds, excluded = outliers(pre)
    save("landmark_geometry_raw", frame)
    save("preonset_geometry", pre)
    save("outlier_thresholds", thresholds)
    save("outlier_pairs", excluded)
    save("descriptive_statistics", summarize(pre))
    save("correlations", correlations(pre))
    save("paired_asymmetry", asymmetry(pre))
    save("endpoint_changes", endpoint_changes(pre))
    save("wave_summary", by_wave(pre, onsets))
    print(f"{len(pre)} strictly pre-onset landmark pairs, {pre.trio_measured.sum()} trios, "
          f"{pre.triad_profile_30.sum()} ordered trios within 30 mm")


if __name__ == "__main__":
    main()
