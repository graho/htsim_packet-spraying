#!/usr/bin/env python3
from __future__ import annotations
import argparse

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ----------------------------
# Configuration
# ----------------------------
RUN_DIR = Path("./output/no_mirror")

TIME_UNIT = "ms"     # "ns" | "us" | "ms" | "s"
T_MIN: Optional[float] = None  # in TIME_UNIT
T_MAX: Optional[float] = None

# For ECN event->rate conversion
ECN_RATE_BIN = "0.005ms"       # bin width used to compute rate
ECN_RATE_UNIT = "per_ms"      # "per_s" or "per_ms" (just for scaling/display)

# Optional aggregate lines (mean across flows) per (series_type):
ADD_AGGREGATE = True
AGG_BIN = "0.001ms"           # "10us", "0.1ms", "1ms", ...

ADD_CWND_SUM = True          # extra aggregate line: sum of cwnd across flows
CWD_SUM_BIN = AGG_BIN        # or set independently, e.g. "0.001ms"

# Normalize each series_type by its own max (across ALL files of that series_type)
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
}

# ----------------------------
# Helpers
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


def aggregate_mean_across_flows(
    per_series_dfs: Sequence[pd.DataFrame],
    bin_width: str,
    time_unit: str,
) -> pd.DataFrame:
    """
    Mean across flows at each time bin.

    per_series_dfs: list of dfs with columns ["t", "value"], where t is float in time_unit.
    Steps:
      - resample each flow into uniform bins
      - align on the same bin index
      - mean across flows (columns) per bin
    Returns: df with columns ["t", "value"]
    """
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

        # Mean in each bin for a timeseries-like signal.
        s_bin = s.resample(bin_width).mean()
        binned.append(s_bin)

    if not binned:
        return pd.DataFrame(columns=["t", "value"])

    aligned = pd.concat(binned, axis=1)        # bins x flows
    mean_s = aligned.mean(axis=1, skipna=True) # mean across flows per bin

    seconds = mean_s.index.total_seconds()
    t = seconds * (1e9 if time_unit == "ns" else 1e6 if time_unit == "us" else 1e3 if time_unit == "ms" else 1.0)

    out = pd.DataFrame({"t": t, "value": mean_s.to_numpy()})
    out = apply_time_window(out, t_col="t")
    out = out.sort_values("t", kind="mergesort").reset_index(drop=True)
    return out

def aggregate_sum_across_flows(
    per_series_dfs: Sequence[pd.DataFrame],
    bin_width: str,
    time_unit: str,
) -> pd.DataFrame:
    """
    Sum across flows at each time bin for state-like signals (e.g. cwnd).
    We resample each flow to uniform bins using forward-fill, then sum across flows per bin.

    per_series_dfs: list of dfs with columns ["t","value"], t in time_unit.
    Returns: df with columns ["t","value"] where value = sum across flows per bin.
    """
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

        # State signal: take last known value within bin, and forward-fill missing bins
        s_bin = s.resample(bin_width).last().ffill()
        binned.append(s_bin)

    if not binned:
        return pd.DataFrame(columns=["t", "value"])

    aligned = pd.concat(binned, axis=1)            # bins x flows
    sum_s = aligned.sum(axis=1, skipna=True)       # sum across flows per bin

    seconds = sum_s.index.total_seconds()
    t = seconds * (1e9 if time_unit == "ns" else 1e6 if time_unit == "us" else 1e3 if time_unit == "ms" else 1.0)

    out = pd.DataFrame({"t": t, "value": sum_s.to_numpy()})
    out = apply_time_window(out, t_col="t")
    out = out.sort_values("t", kind="mergesort").reset_index(drop=True)
    return out

# ----------------------------
# Readers / Loaders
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
    # timestampNs, flagType (1=ECHO, 2=CE)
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
    """
    Convert ECN event timestamps into two rate series:
      - ecn_echo: events with flag==1
      - ecn_ce:   events with flag==2

    Output columns: ["t", "ecn_echo", "ecn_ce"] where the rate is in rate_unit.
    """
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

    seconds = echo_counts.index.total_seconds()
    t = seconds * (1e9 if TIME_UNIT == "ns" else 1e6 if TIME_UNIT == "us" else 1e3 if TIME_UNIT == "ms" else 1.0)

    out = pd.DataFrame({"t": t, "ecn_echo": echo_rate, "ecn_ce": ce_rate})
    out = apply_time_window(out, t_col="t")
    out = out.sort_values("t", kind="mergesort").reset_index(drop=True)
    return out

# ----------------------------
# Extensible series model
# ----------------------------
@dataclass
class SeriesSpec:
    """
    One plottable series (usually per flow or per queue).
    df must contain columns ["t", "value"].
    series_type is what we aggregate/normalize by (e.g. "ECN-ECHO", "ECN-CE", "cwnd", "QueueSize").
    """
    label: str
    series_type: str
    df: pd.DataFrame
    norm_denom: Optional[float] = None  # if set: normalize by this instead of per-type max


@dataclass
class SourceSpec:
    """
    A source provides a loader that maps one file -> one or more SeriesSpec objects.
    This allows multi-series files (ECN -> ECHO and CE) without if-statements in plotting.
    """
    key: str
    folder: str
    glob: str
    datatype_label: str
    labeler: Callable[[Path], str]
    loader: Callable[[Path, "SourceSpec"], List[SeriesSpec]]


def load_simple_timeseries(path: Path, spec: SourceSpec, y_col: str) -> List[SeriesSpec]:
    """
    Generic loader for 2-col files: timestampNs,value (no header).
    Produces exactly one SeriesSpec with df columns ["t","value"].
    """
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


def load_ecn(path: Path, spec: SourceSpec) -> List[SeriesSpec]:
    """
    ECN loader: parses timestampNs + flag (1=ECHO, 2=CE),
    converts to rates, and returns TWO SeriesSpecs per file:
      - ECN-ECHO
      - ECN-CE
    """
    df_raw = read_ecn_events(path)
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
    # df_rates: ["t", "ecn_echo", "ecn_ce"]

    label = spec.labeler(path)

    echo_df = df_rates[["t", "ecn_echo"]].rename(columns={"ecn_echo": "value"})
    ce_df   = df_rates[["t", "ecn_ce"]].rename(columns={"ecn_ce": "value"})

    # Ensure sorted (safety)
    echo_df = echo_df.sort_values("t", kind="mergesort").reset_index(drop=True)
    ce_df   = ce_df.sort_values("t", kind="mergesort").reset_index(drop=True)

    return [
        SeriesSpec(label=f"ECN-ECHO: {label}", series_type="ECN-ECHO", df=echo_df),
        SeriesSpec(label=f"ECN-CE: {label}",   series_type="ECN-CE",   df=ce_df),
    ]

def load_cable_failures(path: Path, spec: SourceSpec) -> List[SeriesSpec]:
    """
    Loads cable failure timestamps from picoseconds.
    Creates vertical line segments spanning full y-range.
    """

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

    # Convert ps -> ns -> TIME_UNIT
    ns = ts_ps / 1000.0
    t_vals = ns_to_unit(ns, TIME_UNIT)

    # Apply time window
    if T_MIN is not None:
        t_vals = t_vals[t_vals >= T_MIN]
    if T_MAX is not None:
        t_vals = t_vals[t_vals <= T_MAX]

    if len(t_vals) == 0:
        return []

    # Create vertical line segments using None separators
    x = []
    y = []

    # These y-values are placeholders.
    # We'll normalize later; for now use [0, 1] span.
    for t in t_vals:
        x.extend([t, t, None])
        y.extend([0.0, 1.0, None])

    df_plot = pd.DataFrame({"t": x, "value": y})

    return [
        SeriesSpec(
            label="Cable failure",
            series_type="CableFailure",
            df=df_plot,
        )
    ]



# ----------------------------
# SOURCES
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
        key="cable_failures",
        folder="cable_failures",
        glob="cable_failures.txt",
        datatype_label="CableFailure",
        labeler=lambda p: "cable_failures",
        loader=load_cable_failures,
    ),
]


# ----------------------------
# Plotting
# ----------------------------
def plot_all_files_overlay(run_dir: Path, norm_denoms: Optional[Dict[str, float]] = None) -> None:
    norm_denoms = norm_denoms or {}
    fig = go.Figure()

    # Collect all series from all sources
    all_series: List[SeriesSpec] = []
    for spec in SOURCES:
        folder = run_dir / spec.folder
        files = sorted(folder.glob(spec.glob)) if folder.exists() else []
        if not files:
            print(f"[warn] No files for {spec.key}: {folder}/{spec.glob}")
            continue

        for f in files:
            try:
                all_series.extend(spec.loader(f, spec))
            except Exception as e:
                print(f"[warn] Failed to load {f}: {e}")

    if not all_series:
        print("[warn] No series loaded. Check RUN_DIR / patterns.")
        return

    # Apply fixed normalization denoms from config (if provided)
    if norm_denoms:
        for s in all_series:
            if s.series_type in norm_denoms:
                s.norm_denom = norm_denoms[s.series_type]
    # Compute max per series_type for normalization
    max_per_type: Dict[str, float] = {}
    for s in all_series:
        if s.df.empty:
            continue
        vmax = float(np.nanmax(s.df["value"].to_numpy())) if len(s.df) else 0.0
        if np.isfinite(vmax):
            max_per_type[s.series_type] = max(max_per_type.get(s.series_type, 0.0), vmax)

    # Plot per-file series
    for s in all_series:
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
                name=s.label,
                hoverinfo="skip" if is_failure else None,
                connectgaps=False,
                line=dict(
                    width=7 if is_failure else TRACE_WIDTH,
                    dash="dot" if is_failure else "solid",
                    color="black" if is_failure else color,
                ),
            )
        )


    # Optional aggregates: mean across flows for each series_type
    if ADD_AGGREGATE:
        # Group by series_type
        by_type: Dict[str, List[pd.DataFrame]] = {}
        for s in all_series:
            by_type.setdefault(s.series_type, []).append(s.df[["t", "value"]])

        for series_type, dfs in by_type.items():
            agg = aggregate_mean_across_flows(dfs, bin_width=AGG_BIN, time_unit=TIME_UNIT)
            if agg.empty or series_type=="CableFailure":
                continue

            y = agg["value"].to_numpy()
            if NORMALIZE_PER_SERIES_TYPE:
               denom = norm_denoms.get(series_type, max_per_type.get(series_type, 0.0))
               y = normalize_01(y, denom)
            
            color = SERIES_TYPE_COLORS.get(series_type, None)

            fig.add_trace(
                go.Scatter(
                    x=agg["t"],
                    y=y,
                    mode="lines",
                    name=f"{series_type}: mean across flows ({AGG_BIN})",
                    hovertemplate=(
                        f"{series_type}: mean across flows ({AGG_BIN})"
                        f"<br>t=%{{x:.3f}} {TIME_UNIT}"
                        f"<br>val=%{{y:.4f}}"
                        "<extra></extra>"
                    ),
                    line=dict(width=AGG_TRACE_WIDTH, dash="dash", color=color),
                )
            )

            # Extra aggregate: total sum of cwnd across flows (state-like)
            if ADD_CWND_SUM and series_type == "cwnd":
                agg_sum = aggregate_sum_across_flows(dfs, bin_width=CWD_SUM_BIN, time_unit=TIME_UNIT)
                if not agg_sum.empty:
                    y_sum = agg_sum["value"].to_numpy()

                    # Treat this as its own "series type" for normalization purposes:
                    if NORMALIZE_PER_SERIES_TYPE:
                        denom = float(np.nanmax(y_sum)) if len(y_sum) else 0.0
                        y_sum = normalize_01(y_sum, denom)

                    fig.add_trace(
                        go.Scatter(
                            x=agg_sum["t"],
                            y=y_sum,
                            mode="lines",
                            name=f"cwnd: TOTAL sum across flows ({CWD_SUM_BIN})",
                            hovertemplate=(
                                f"cwnd TOTAL sum ({CWD_SUM_BIN})"
                                f"<br>t=%{{x:.3f}} {TIME_UNIT}"
                                f"<br>val=%{{y:.4f}}"
                                "<extra></extra>"
                            ),
                            line=dict(width=AGG_TRACE_WIDTH + 1, dash="solid"),
                        )
                    )

    y_label = "normalized value (0..1) per series type" if NORMALIZE_PER_SERIES_TYPE else "value"
    if ECN_RATE_UNIT == "per_ms":
        ecn_unit_str = "events/ms"
    else:
        ecn_unit_str = "events/s"

    fig.update_layout(
        title=f"Overlay (normalized per series type max) — {run_dir}",
        xaxis_title=f"time ({TIME_UNIT})",
        yaxis_title=y_label,
        hovermode="x unified",
        template="plotly_white",
        legend_title_text="Click to toggle traces",
    )

    # Debug: show aggregate trace names
    print("Mean traces:", [t.name for t in fig.data if "mean" in (t.name or "")])
    fig.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=str, default=str(RUN_DIR))
    parser.add_argument("--queuesize-max", type=float, default=3984000,
                        help="If set, normalize QueueSize by this fixed max (simulation maximum).")
    args = parser.parse_args()

    RUN_DIR = Path(args.run_dir)
    plot_all_files_overlay(RUN_DIR, norm_denoms={"QueueSize": args.queuesize_max} if args.queuesize_max else None)
