#!/usr/bin/env python3
from __future__ import annotations
import argparse

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ----------------------------
# Configuration (same as your original)
# ----------------------------
TIME_UNIT = "ms"     # "ns" | "us" | "ms" | "s"
T_MIN: Optional[float] = None  # in TIME_UNIT
T_MAX: Optional[float] = None

# For ECN event->rate conversion
ECN_RATE_BIN = "0.001ms"       # bin width used to compute rate
ECN_RATE_UNIT = "per_ms"       # "per_s" or "per_ms" (just for scaling/display)

# Optional aggregate lines (mean across flows) per (series_type):
ADD_AGGREGATE = True
AGG_BIN = "0.001ms"            # "10us", "0.1ms", "1ms", ...

ADD_CWND_SUM = True            # extra aggregate line: sum of cwnd across flows
CWD_SUM_BIN = AGG_BIN          # or set independently, e.g. "0.001ms"

# Normalize each series_type by its own max (across BOTH runs)
NORMALIZE_PER_SERIES_TYPE = True

# Visual tuning
TRACE_WIDTH = 2
AGG_TRACE_WIDTH = 4

_TIME_SCALE = {"ns": 1.0, "us": 1e3, "ms": 1e6, "s": 1e9}

SERIES_TYPE_COLORS = {
    "cwnd": "#1f77b4",         # blue
    "QueueSize": "#ff7f0e",    # orange
    "ECN-ECHO": "#2ca02c",     # green
    "ECN-CE": "#d62728",       # red
    "CableFailure": "#000000", # black
    "cwnd_sum": "#9467bd",     # purple (cwnd total sum line)
    "Delay": "#003537",   # grey/green 
}

# Run style mapping (makes overlaid lines distinguishable)
RUN_STYLE = {
    "A": {"dash": "solid", "suffix": "Run A"},
    "B": {"dash": "dot",   "suffix": "Run B"},
}

# ----------------------------
# Helpers (same logic as your original)
# ----------------------------
def ns_to_unit(ns: np.ndarray, unit: str) -> np.ndarray:
    return ns / _TIME_SCALE[unit]


def apply_time_window(df: pd.DataFrame, t_col: str = "t") -> pd.DataFrame:
    if T_MIN is not None:
        df = df[df[t_col] >= T_MIN]
    if T_MAX is not None:
        df = df[df[t_col] <= T_MAX]
    return df


def unit_to_timedelta_unit(unit: str) -> str:
    return {"ns": "ns", "us": "us", "ms": "ms", "s": "s"}[unit]


def label_from_filename(path: Path, pattern: str) -> str:
    m = re.match(pattern, path.name)
    return m.group(1) if m else path.stem


def normalize_01(y: np.ndarray, denom: float) -> np.ndarray:
    if not np.isfinite(denom) or denom == 0:
        return np.zeros_like(y, dtype=float)
    return np.asarray(y, dtype=float) / float(denom)


def _timefloat_from_timedelta_index(idx: pd.TimedeltaIndex, time_unit: str) -> np.ndarray:
    seconds = idx.total_seconds()
    if time_unit == "ns":
        return seconds * 1e9
    if time_unit == "us":
        return seconds * 1e6
    if time_unit == "ms":
        return seconds * 1e3
    if time_unit == "s":
        return seconds * 1.0
    raise ValueError(f"Unknown TIME_UNIT={time_unit}")


def aggregate_mean_across_flows(
    per_series_dfs: Sequence[pd.DataFrame],
    bin_width: str,
    time_unit: str,
) -> pd.DataFrame:
    if not per_series_dfs:
        return pd.DataFrame(columns=["t", "value"])

    td_unit = unit_to_timedelta_unit(time_unit)
    binned = []

    for df in per_series_dfs:
        if df.empty:
            continue
        df = df.sort_values("t", kind="mergesort")
        idx = pd.to_timedelta(df["t"].to_numpy(), unit=td_unit)
        s = pd.Series(df["value"].to_numpy(), index=idx)
        s_bin = s.resample(bin_width).mean()
        binned.append(s_bin)

    if not binned:
        return pd.DataFrame(columns=["t", "value"])

    aligned = pd.concat(binned, axis=1)
    mean_s = aligned.mean(axis=1, skipna=True)

    t = _timefloat_from_timedelta_index(mean_s.index, time_unit)
    out = pd.DataFrame({"t": t, "value": mean_s.to_numpy()})
    out = apply_time_window(out, t_col="t")
    return out.sort_values("t", kind="mergesort").reset_index(drop=True)


def aggregate_sum_across_flows(
    per_series_dfs: Sequence[pd.DataFrame],
    bin_width: str,
    time_unit: str,
) -> pd.DataFrame:
    if not per_series_dfs:
        return pd.DataFrame(columns=["t", "value"])

    td_unit = unit_to_timedelta_unit(time_unit)
    binned = []

    for df in per_series_dfs:
        if df.empty:
            continue
        df = df.sort_values("t", kind="mergesort")
        idx = pd.to_timedelta(df["t"].to_numpy(), unit=td_unit)
        s = pd.Series(df["value"].to_numpy(), index=idx)
        s_bin = s.resample(bin_width).last().ffill()
        binned.append(s_bin)

    if not binned:
        return pd.DataFrame(columns=["t", "value"])

    aligned = pd.concat(binned, axis=1)
    sum_s = aligned.sum(axis=1, skipna=True)

    t = _timefloat_from_timedelta_index(sum_s.index, time_unit)
    out = pd.DataFrame({"t": t, "value": sum_s.to_numpy()})
    out = apply_time_window(out, t_col="t")
    return out.sort_values("t", kind="mergesort").reset_index(drop=True)

# ----------------------------
# Readers / Loaders (same as your original)
# ----------------------------
def read_two_col_no_header(path: Path, y_col: str) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        header=None,
        names=["timestampNs", y_col],
        sep=r"\s*,\s*",
        engine="python",
    )
    df["timestampNs"] = pd.to_numeric(df["timestampNs"], errors="coerce")
    df[y_col] = pd.to_numeric(df[y_col], errors="coerce")
    df = df.dropna().sort_values("timestampNs")
    return df


def read_ecn_events(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        header=None,
        names=["timestampNs", "flag"],
        sep=r"\s*,\s*",
        engine="python",
    )
    df["timestampNs"] = pd.to_numeric(df["timestampNs"], errors="coerce")
    df["flag"] = pd.to_numeric(df["flag"], errors="coerce")
    df = df.dropna().sort_values("timestampNs")
    return df


def ecn_events_to_rates(
    df_events: pd.DataFrame,
    t_col: str = "t",
    flag_col: str = "flag",
    bin_width: str = "0.01ms",
    rate_unit: str = "per_ms",
) -> pd.DataFrame:
    if df_events.empty:
        return pd.DataFrame(columns=["t", "ecn_echo", "ecn_ce"])

    td_unit = unit_to_timedelta_unit(TIME_UNIT)
    idx = pd.to_timedelta(df_events[t_col].to_numpy(), unit=td_unit)

    ones = np.ones(len(df_events), dtype=float)
    echo = pd.Series(ones * (df_events[flag_col].to_numpy() == 1), index=idx)
    ce   = pd.Series(ones * (df_events[flag_col].to_numpy() == 2), index=idx)

    echo_counts = echo.resample(bin_width).sum()
    ce_counts   = ce.resample(bin_width).sum()

    bin_seconds = pd.to_timedelta(bin_width).total_seconds()
    echo_rate_per_s = echo_counts.to_numpy() / bin_seconds
    ce_rate_per_s   = ce_counts.to_numpy() / bin_seconds

    if rate_unit == "per_s":
        echo_rate = echo_rate_per_s
        ce_rate = ce_rate_per_s
    elif rate_unit == "per_ms":
        echo_rate = echo_rate_per_s / 1000.0
        ce_rate = ce_rate_per_s / 1000.0
    else:
        raise ValueError(f"Unknown rate_unit={rate_unit} (use 'per_s' or 'per_ms')")

    t = _timefloat_from_timedelta_index(echo_counts.index, TIME_UNIT)
    out = pd.DataFrame({"t": t, "ecn_echo": echo_rate, "ecn_ce": ce_rate})
    out = apply_time_window(out, t_col="t")
    return out.sort_values("t", kind="mergesort").reset_index(drop=True)

# ----------------------------
# Extensible series model
# ----------------------------
@dataclass
class SeriesSpec:
    label: str
    series_type: str
    df: pd.DataFrame
    norm_denom: Optional[float] = None


@dataclass
class SourceSpec:
    key: str
    folder: str
    glob: str
    datatype_label: str
    labeler: Callable[[Path], str]
    loader: Callable[[Path, "SourceSpec"], List[SeriesSpec]]


def load_simple_timeseries(path: Path, spec: SourceSpec, y_col: str) -> List[SeriesSpec]:
    df_raw = read_two_col_no_header(path, y_col=y_col)
    df_raw["t"] = ns_to_unit(df_raw["timestampNs"].to_numpy(), TIME_UNIT)

    df = df_raw[["t", y_col]].rename(columns={y_col: "value"})
    df = apply_time_window(df, t_col="t")
    df = df.sort_values("t", kind="mergesort").reset_index(drop=True)

    label = spec.labeler(path)
    return [
        SeriesSpec(
            label=f"{spec.datatype_label}: {label}",
            series_type=spec.datatype_label,
            df=df,
        )
    ]

def load_delay_ps(path: Path, spec: SourceSpec) -> List[SeriesSpec]:
    """
    Delay loader: 2-col file: timestampNs, delayPs (no header)
    Converts delay from picoseconds -> nanoseconds.
    Produces one SeriesSpec with df columns ["t","value"] where value is delay in ns.
    """
    df_raw = read_two_col_no_header(path, y_col="delay_ps")
    df_raw["t"] = ns_to_unit(df_raw["timestampNs"].to_numpy(), TIME_UNIT)

    # delay is stored in picoseconds -> convert to nanoseconds
    # (1 ns = 1000 ps)
    df_raw["delay_ns"] = df_raw["delay_ps"].to_numpy(dtype=float) / 1000.0

    df = df_raw[["t", "delay_ns"]].rename(columns={"delay_ns": "value"})
    df = apply_time_window(df, t_col="t")
    df = df.sort_values("t", kind="mergesort").reset_index(drop=True)

    label = spec.labeler(path)
    return [
        SeriesSpec(
            label=f"{spec.datatype_label}: {label}",
            series_type=spec.datatype_label,
            df=df,
        )
    ]

def load_ecn(path: Path, spec: SourceSpec) -> List[SeriesSpec]:
    df_raw = read_ecn_events(path)
    print(f"[debug] {path.name} flag counts:\n{df_raw['flag'].value_counts(dropna=False).head()}")
    df_raw["t"] = ns_to_unit(df_raw["timestampNs"].to_numpy(), TIME_UNIT)
    df_events = df_raw[["t", "flag"]]
    df_events = apply_time_window(df_events, t_col="t")

    df_rates = ecn_events_to_rates(
        df_events,
        t_col="t",
        flag_col="flag",
        bin_width=ECN_RATE_BIN,
        rate_unit=ECN_RATE_UNIT,
    )

    print(
        f"[debug] {path.name} ecn_ce sum={df_rates['ecn_ce'].sum():.6g}, "
        f"max={df_rates['ecn_ce'].max():.6g}, "
        f"nonzero_bins={(df_rates['ecn_ce'] > 0).sum()}"
    )

    label = spec.labeler(path)

    echo_df = df_rates[["t", "ecn_echo"]].rename(columns={"ecn_echo": "value"})
    ce_df   = df_rates[["t", "ecn_ce"]].rename(columns={"ecn_ce": "value"})

    echo_df = echo_df.sort_values("t", kind="mergesort").reset_index(drop=True)
    ce_df   = ce_df.sort_values("t", kind="mergesort").reset_index(drop=True)

    return [
        SeriesSpec(label=f"ECN-ECHO: {label}", series_type="ECN-ECHO", df=echo_df),
        SeriesSpec(label=f"ECN-CE: {label}",   series_type="ECN-CE",   df=ce_df),
    ]


def load_cable_failures(path: Path, spec: SourceSpec) -> List[SeriesSpec]:
    df = pd.read_csv(
        path,
        header=None,
        sep=r"\s*,\s*|\s+",
        engine="python",
        usecols=[0],
    )
    ts_ps = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna().to_numpy(dtype=float)
    if len(ts_ps) == 0:
        return []

    ns = ts_ps / 1000.0  # ps -> ns
    t_vals = ns_to_unit(ns, TIME_UNIT)

    if T_MIN is not None:
        t_vals = t_vals[t_vals >= T_MIN]
    if T_MAX is not None:
        t_vals = t_vals[t_vals <= T_MAX]
    if len(t_vals) == 0:
        return []

    x, y = [], []
    for t in t_vals:
        x.extend([t, t, None])
        y.extend([0.0, 1.0, None])

    df_plot = pd.DataFrame({"t": x, "value": y})
    return [SeriesSpec(label="Cable failure", series_type="CableFailure", df=df_plot)]

# ----------------------------
# SOURCES (same as your original)
# ----------------------------
SOURCES: List[SourceSpec] = [
    SourceSpec(
        key="ecn",
        folder="ecn",
        glob="ecnUec*.txt",
        datatype_label="ECN",
        labeler=lambda p: label_from_filename(p, r"ecnUec(.*)\.txt"),
        loader=load_ecn,
    ),
    SourceSpec(
        key="queueSize",
        folder="queueSize",
        glob="queueSizeLS0*.txt",
        datatype_label="QueueSize",
        labeler=lambda p: label_from_filename(p, r"queueSize(.*)\.txt"),
        loader=lambda path, spec: load_simple_timeseries(path, spec, y_col="qsize"),
    ),
    SourceSpec(
        key="cwd",
        folder="cwd",
        glob="cwdUec*.txt",
        datatype_label="cwnd",
        labeler=lambda p: label_from_filename(p, r"cwdUec(.*)\.txt"),
        loader=lambda path, spec: load_simple_timeseries(path, spec, y_col="cwnd"),
    ),
    SourceSpec(
        key="delay",
        folder="delay",
        glob="delayUec*.txt",
        datatype_label="Delay",
        labeler=lambda p: label_from_filename(p, r"delayUec(.*)\.txt"),
        loader=load_delay_ps,
    ),
    SourceSpec(
        key="cable_failures",
        folder="cable_failures",
        glob="cable_failures.txt",
        datatype_label="CableFailure",
        labeler=lambda p: "cable_failures",
        loader=load_cable_failures,
    ),
]

# ----------------------------
# Load one run
# ----------------------------
def load_run(run_dir: Path, fixed_denoms: Optional[Dict[str, float]] = None) -> List[SeriesSpec]:
    fixed_denoms = fixed_denoms or {}
    all_series: List[SeriesSpec] = []

    for spec in SOURCES:
        folder = run_dir / spec.folder
        files = sorted(folder.glob(spec.glob)) if folder.exists() else []
        if not files:
            print(f"[warn] No files for {spec.key}: {folder}/{spec.glob}")
            continue

        for f in files:
            try:
                loaded = spec.loader(f, spec)
                for s in loaded:
                    if s.series_type in fixed_denoms:
                        s.norm_denom = fixed_denoms[s.series_type]
                all_series.extend(loaded)
            except Exception as e:
                print(f"[warn] Failed to load {f}: {e}")

    return all_series


def compute_global_max_per_type(
    series_a: List[SeriesSpec],
    series_b: List[SeriesSpec],
    fixed_denoms: Dict[str, float],
) -> Dict[str, float]:
    max_per_type: Dict[str, float] = {}

    # Track which keys are truly fixed (user-specified)
    fixed_keys = {
        k for k, v in fixed_denoms.items()
        if v is not None and np.isfinite(v) and v > 0
    }

    # Initialize fixed denoms
    for k in fixed_keys:
        max_per_type[k] = float(fixed_denoms[k])

    # Compute maxima across BOTH runs (and do NOT skip just because key exists)
    for s in (series_a + series_b):
        if s.series_type == "CableFailure":
            continue
        if s.df.empty:
            continue
        if s.series_type in fixed_keys:
            continue  # only skip if truly fixed

        y = s.df["value"].to_numpy()
        if len(y) == 0:
            continue
        vmax = float(np.nanmax(y))
        if not np.isfinite(vmax):
            continue

        max_per_type[s.series_type] = max(max_per_type.get(s.series_type, 0.0), vmax)

    return max_per_type

# ----------------------------
# Plotting: overlay two runs in ONE figure
# ----------------------------
def plot_two_runs_overlay(
    run_a: Path,
    run_b: Path,
    fixed_denoms: Optional[Dict[str, float]] = None,
) -> None:
    fixed_denoms = fixed_denoms or {}
    fig = go.Figure()

    series_a = load_run(run_a, fixed_denoms=fixed_denoms)
    series_b = load_run(run_b, fixed_denoms=fixed_denoms)

    if not series_a and not series_b:
        print("[warn] No series loaded. Check run dirs / patterns.")
        return

    # Compute shared normalization across BOTH runs
    max_per_type = compute_global_max_per_type(series_a, series_b, fixed_denoms=fixed_denoms)

    # Also compute global denom for cwnd_sum (since it's not a native series_type)
    cwnd_sum_global = 0.0
    if ADD_CWND_SUM:
        def cwnd_sum_max(series: List[SeriesSpec]) -> float:
            dfs = [s.df[["t", "value"]] for s in series if s.series_type == "cwnd"]
            agg_sum = aggregate_sum_across_flows(dfs, bin_width=CWD_SUM_BIN, time_unit=TIME_UNIT)
            if agg_sum.empty:
                return 0.0
            y = agg_sum["value"].to_numpy()
            return float(np.nanmax(y)) if len(y) else 0.0

        cwnd_sum_global = max(cwnd_sum_max(series_a), cwnd_sum_max(series_b))
        max_per_type["cwnd_sum"] = cwnd_sum_global

    def add_series_list(series_list: List[SeriesSpec], run_key: str) -> None:
        dash = RUN_STYLE[run_key]["dash"]
        run_name = RUN_STYLE[run_key]["suffix"]

        for s in series_list:
            df = s.df.sort_values("t", kind="mergesort").reset_index(drop=True)
            y = df["value"].to_numpy()

            if NORMALIZE_PER_SERIES_TYPE and s.series_type != "CableFailure":
                denom = s.norm_denom if s.norm_denom is not None else max_per_type.get(s.series_type, 0.0)
                y = normalize_01(y, denom)

            is_failure = (s.series_type == "CableFailure")
            color = SERIES_TYPE_COLORS.get(s.series_type, None)

            fig.add_trace(
                go.Scatter(
                    x=df["t"],
                    y=y,
                    mode="lines",
                    visible="legendonly",
                    name=f"{run_name} | {s.label}",
                    hoverinfo="skip" if is_failure else None,
                    connectgaps=False,
                    line=dict(
                        width=7 if is_failure else TRACE_WIDTH,
                        dash=("dot" if is_failure else dash),
                        color=("black" if is_failure else color),
                    ),
                )
            )

    # Add per-file traces for both runs
    add_series_list(series_a, "A")
    add_series_list(series_b, "B")

    # Aggregates per run (mean across flows), normalized with SHARED max_per_type
    if ADD_AGGREGATE:
        def add_aggregates(series_list: List[SeriesSpec], run_key: str) -> None:
            run_name = RUN_STYLE[run_key]["suffix"]
            dash_for_run = RUN_STYLE[run_key]["dash"]

            by_type: Dict[str, List[pd.DataFrame]] = {}
            for s in series_list:
                by_type.setdefault(s.series_type, []).append(s.df[["t", "value"]])

            for series_type, dfs in by_type.items():
                if series_type == "CableFailure":
                    continue

                agg = aggregate_mean_across_flows(dfs, bin_width=AGG_BIN, time_unit=TIME_UNIT)
                if agg.empty:
                    continue

                y = agg["value"].to_numpy()
                if NORMALIZE_PER_SERIES_TYPE:
                    denom = max_per_type.get(series_type, 0.0)
                    y = normalize_01(y, denom)

                color = SERIES_TYPE_COLORS.get(series_type, None)

                fig.add_trace(
                    go.Scatter(
                        x=agg["t"],
                        y=y,
                        mode="lines",
                        name=f"{run_name} | {series_type}: mean across flows ({AGG_BIN})",
                        hovertemplate=(
                            f"{run_name} | {series_type}: mean ({AGG_BIN})"
                            f"<br>t=%{{x:.3f}} {TIME_UNIT}"
                            f"<br>val=%{{y:.4f}}"
                            "<extra></extra>"
                        ),
                        line=dict(width=AGG_TRACE_WIDTH, dash=dash_for_run, color=color),
                    )
                )

                # cwnd TOTAL sum line (per run)
                if ADD_CWND_SUM and series_type == "cwnd":
                    agg_sum = aggregate_sum_across_flows(dfs, bin_width=CWD_SUM_BIN, time_unit=TIME_UNIT)
                    if agg_sum.empty:
                        continue

                    y_sum = agg_sum["value"].to_numpy()
                    if NORMALIZE_PER_SERIES_TYPE:
                        denom = max_per_type.get("cwnd_sum", 0.0)
                        y_sum = normalize_01(y_sum, denom)

                    fig.add_trace(
                        go.Scatter(
                            x=agg_sum["t"],
                            y=y_sum,
                            mode="lines",
                            name=f"{run_name} | cwnd: TOTAL sum across flows ({CWD_SUM_BIN})",
                            hovertemplate=(
                                f"{run_name} | cwnd TOTAL sum ({CWD_SUM_BIN})"
                                f"<br>t=%{{x:.3f}} {TIME_UNIT}"
                                f"<br>val=%{{y:.4f}}"
                                "<extra></extra>"
                            ),
                            # Distinguish runs slightly: use run dash style for the cwnd_sum line
                            line=dict(
                                width=AGG_TRACE_WIDTH + 1,
                                dash=dash_for_run,
                                color=SERIES_TYPE_COLORS.get("cwnd_sum"),
                            ),
                        )
                    )

        add_aggregates(series_a, "A")
        add_aggregates(series_b, "B")

    y_label = "normalized value (0..1) per series type (GLOBAL across both runs)" if NORMALIZE_PER_SERIES_TYPE else "value"

    fig.update_layout(
        title=f"Overlay comparison — Run A: {run_a}  vs  Run B: {run_b}",
        xaxis_title=f"time ({TIME_UNIT})",
        yaxis_title=y_label,
        hovermode="x unified",
        template="plotly_white",
        legend_title_text="Click to toggle traces",
    )

    print("[info] Shared normalization denoms (global max per type):")
    for k in sorted(max_per_type.keys()):
        print(f"  - {k}: {max_per_type[k]}")

    fig.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-a", type=str, required=True, help="Directory for run A")
    parser.add_argument("--run-b", type=str, required=True, help="Directory for run B")
    parser.add_argument(
        "--queuesize-max",
        type=float,
        default=3984000,
        help="If set (>0), normalize QueueSize by this fixed max (simulation maximum).",
    )
    parser.add_argument(
        "--target-delay",
        type=float,
        default=None,
        help=(
            "If set (>0), normalize Delay by this fixed max (target delay used by CC). "
            "Units: nanoseconds (ns) because delay values are converted ps->ns."
        ),
    )
    args = parser.parse_args()

    norm_denoms = {}
    if args.queuesize_max and args.queuesize_max > 0:
        norm_denoms["QueueSize"] = args.queuesize_max
    if args.target_delay and args.target_delay > 0:
        norm_denoms["Delay"] = args.target_delay

    plot_two_runs_overlay(Path(args.run_a), Path(args.run_b), fixed_denoms=norm_denoms if norm_denoms else None)
