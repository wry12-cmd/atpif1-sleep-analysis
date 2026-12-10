"""
sleep_transition_plot_delta.py
==============================

This variant of the sleep transition plotting script demonstrates how to
compute a biologically meaningful feature—delta‑band (0.5–4 Hz) power—and
plot the event‑locked average change relative to a baseline around
different sleep stage transitions.  It parses a CSV containing start/end
times and stage labels, identifies transitions (e.g. NREM→Wake), extracts
long epochs from the corresponding EDF recording, computes delta power,
normalises it to a baseline period, and plots the mean trajectory with a
confidence band for each transition type.

Compared to the original ``sleep_transition_plot.py`` which averaged the
raw EEG voltage (often resulting in noisy traces), this script focuses on
delta power, a key marker of deep sleep.  Normalising to a baseline
window (default ‑10 to ‑5 s before the event) removes amplitude
differences between animals and emphasises relative changes around the
transition point.  You can adapt the frequency band or baseline interval
by modifying the parameters of ``extract_delta_power_and_average``.

Dependencies: pandas, numpy, mne, matplotlib, scipy.  Install them via
``pip install pandas numpy mne matplotlib scipy``.

Usage
-----

Adjust ``csv_path`` and ``edf_path`` in the ``if __name__ == '__main__'``
block, then run this script.  It will display a multi‑panel figure with
one subplot per detected transition type (e.g. NREM→Wake, Wake→NREM).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import mne
import matplotlib.pyplot as plt
from scipy.stats import sem
from typing import Dict, List, Sequence, Tuple

from eeg_transition_analysis import extract_epochs, compute_band_power


def parse_stage_csv(
    csv_path: str,
    *,
    stage_col: int = 2,
    start_col: int = 0,
    end_col: int = 1,
) -> pd.DataFrame:
    """Parse a CSV containing sleep stage annotations.

    Parameters
    ----------
    csv_path : str
        Path to the annotation CSV.  Each row should contain the
        start time, end time and stage label.  Additional columns
        will be ignored.
    stage_col : int
        Zero‑based index of the column containing the stage label.
    start_col : int
        Column index of the segment start time (in seconds).
    end_col : int
        Column index of the segment end time (in seconds).

    Returns
    -------
    df : DataFrame
        Parsed annotations with columns ['start', 'end', 'stage'].
    """
    df = pd.read_csv(csv_path, header=None)
    # Drop any completely empty rows
    df = df.dropna(how="all")
    # Extract relevant columns and rename them
    df = df.iloc[:, [start_col, end_col, stage_col]].copy()
    df.columns = ["start", "end", "stage"]
    # Ensure times are floats
    df["start"] = pd.to_numeric(df["start"], errors="coerce")
    df["end"] = pd.to_numeric(df["end"], errors="coerce")
    df = df.dropna(subset=["start", "end"])
    # Normalise stage labels
    df["stage"] = df["stage"].astype(str).str.strip().str.lower()
    return df


def identify_transitions(df: pd.DataFrame) -> Dict[str, List[float]]:
    """Identify sleep stage transitions and group their timestamps.

    Parameters
    ----------
    df : DataFrame
        Annotation table with 'start', 'end' and 'stage' columns.  Rows
        should be ordered chronologically.

    Returns
    -------
    transitions : dict
        Mapping from transition key (e.g. 'nrem->wake') to a list of
        times (in seconds) at which that transition occurs.  The key
        names are simplified to lowercase and use arrow notation.
    """
    transitions: Dict[str, List[float]] = {}
    # Helper to map stage labels to canonical names
    def canonical(stage: str) -> str:
        if stage in {"w", "wake"}:
            return "wake"
        if stage in {"r", "rem"}:
            return "rem"
        # Anything else is treated as NREM
        return "nrem"

    for idx in range(1, len(df)):
        prev_stage = canonical(df.iloc[idx - 1]["stage"])
        curr_stage = canonical(df.iloc[idx]["stage"])
        if prev_stage != curr_stage:
            # Use the start time of the current segment as the transition time
            t = float(df.iloc[idx]["start"])
            key = f"{prev_stage}->{curr_stage}"
            transitions.setdefault(key, []).append(t)
    return transitions


def adjust_segment_times(df: pd.DataFrame, *, segment_length: float = 7200.0) -> pd.DataFrame:
    """Ensure continuity across multiple segments by adding offsets.

    Many sleep recordings are split into consecutive chunks of equal
    duration (e.g. 7200 s).  In such cases, each chunk's annotation
    timestamps restart at zero.  This function scans the annotation
    DataFrame in chronological order.  Whenever it detects that the
    current segment's start time is less than the previous segment's start
    time (indicating a reset), it increments an offset by ``segment_length``.
    It then adds the accumulated offset to both the ``start`` and ``end``
    times so that times become continuous.

    Parameters
    ----------
    df : DataFrame
        Annotation DataFrame with columns ``start`` and ``end`` (in seconds).
    segment_length : float
        Length of each segment in seconds.  Default is 7200 s.

    Returns
    -------
    df : DataFrame
        A copy of the input DataFrame with adjusted ``start`` and ``end``.
    """
    df = df.copy()
    if df.empty:
        return df
    offset = 0.0
    prev_start = df.iloc[0]["start"]
    for idx, row in df.iterrows():
        curr_start = row["start"]
        if curr_start < prev_start:
            # New segment detected; increase offset
            offset += segment_length
        df.at[idx, "start"] = curr_start + offset
        df.at[idx, "end"] = row["end"] + offset
        prev_start = curr_start
    return df


def extract_delta_power_and_average(
    raw: mne.io.Raw,
    event_times: Sequence[float],
    *,
    tmin: float = -20.0,
    tmax: float = 20.0,
    baseline: Tuple[float, float] = (-10.0, -5.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract epochs around events, compute delta power and baseline‑normalise.

    For each event, this helper extracts a time window from the raw data,
    band‑pass filters the signal in the delta range (0.5–4 Hz), computes
    the squared amplitude (power) and averages across channels.  It then
    normalises each event's time series to the mean power in the
    specified baseline interval, and finally returns the mean and SEM of
    the normalised traces across events.

    Parameters
    ----------
    raw : mne.io.Raw
        The EEG recording.
    event_times : sequence of float
        Times of the events in seconds.
    tmin, tmax : float
        Start and end of the window relative to each event (seconds).
    baseline : tuple (float, float)
        Time window (relative to event) used for baseline normalisation.

    Returns
    -------
    mean_trace : ndarray
        Mean delta power change relative to baseline across events.
    sem_trace : ndarray
        Standard error of the mean at each time point.
    times : ndarray
        Time vector relative to the event.
    """
    if not event_times:
        raise ValueError("No events provided for this transition type.")
    # Extract epochs
    epochs = extract_epochs(raw, event_times, tmin=tmin, tmax=tmax, baseline=None)
    # Get the data: shape (n_events, n_channels, n_times)
    epoch_data = epochs.get_data()
    sfreq = epochs.info["sfreq"]
    n_events, n_channels, n_times = epoch_data.shape
    # Reshape to apply the filter to all channels/events at once
    reshaped = epoch_data.reshape(n_events * n_channels, n_times)
    # Band‑pass filter the data in the delta band
    filtered = mne.filter.filter_data(
        reshaped,
        sfreq=sfreq,
        l_freq=0.5,
        h_freq=4.0,
        method="fir",
        verbose="error",
    )
    filtered = filtered.reshape(n_events, n_channels, n_times)
    # Compute instantaneous power (squared amplitude)
    power = filtered ** 2
    # Average across channels
    delta_mean_ch = power.mean(axis=1)  # shape: (n_events, n_times)
    # Baseline normalisation
    times = epochs.times  # relative time vector
    baseline_mask = (times >= baseline[0]) & (times <= baseline[1])
    # Avoid division by zero: if baseline window has zero mean, add small epsilon
    baseline_val = delta_mean_ch[:, baseline_mask].mean(axis=1, keepdims=True)
    eps = np.finfo(float).eps
    delta_norm = (delta_mean_ch - baseline_val) / (baseline_val + eps)
    # Mean and SEM across events
    mean_trace = delta_norm.mean(axis=0)
    sem_trace = delta_norm.std(axis=0) / np.sqrt(delta_norm.shape[0])
    return mean_trace, sem_trace, times


def plot_transitions(
    raw: mne.io.Raw,
    transitions: Dict[str, List[float]],
    *,
    tmin: float = -20.0,
    tmax: float = 20.0,
    picks: Sequence[str] | None = None,
    colors: Dict[str, str] | None = None,
    output_dir: str = "results/transitions",
    figsize: Tuple[int, int] = (12, 3),
) -> None:
    """Plot baseline‑normalised delta power for each transition type.

    For each transition, this function extracts a window around every
    occurrence, computes the delta power change relative to a baseline,
    averages across events and channels, and plots the resulting mean
    trajectory with a shaded SEM band.

    Parameters
    ----------
    raw : mne.io.Raw
        EEG recording.
    transitions : dict
        Mapping from transition names to lists of event times (seconds).
    tmin, tmax : float
        Window boundaries relative to each event.
    picks : list of str or None
        Channels to include.  Currently unused; all EEG channels are used.
    colors : dict or None
        Optional mapping from transition names to line colours.
    figsize : tuple
        Size of the figure in inches.
    """
    import os
    n_transitions = len(transitions)
    fig, axes = plt.subplots(1, n_transitions, figsize=(figsize[0], figsize[1]), sharey=True)
    if n_transitions == 1:
        axes = [axes]
    os.makedirs(output_dir, exist_ok=True)
    for ax, (name, times) in zip(axes, transitions.items()):
        mean_trace, sem_trace, time_vec = extract_delta_power_and_average(
            raw, times, tmin=tmin, tmax=tmax
        )
        # 保存
        safe_name = name.replace("->", "_")
        df_trace = pd.DataFrame({
            'time': time_vec,
            'mean': mean_trace,
            'sem': sem_trace,
        })
        df_trace.to_csv(os.path.join(output_dir, f"{safe_name}_delta_trace.csv"), index=False)
        # =====================
        # ...绘制曲线和阴影...
        ax.set_ylim(-1.0, 2.0)  # 手动设置 y 轴范围
        color = colors.get(name) if colors else None
        ax.plot(time_vec, mean_trace, color=color if color else "k")
        ax.fill_between(
            time_vec,
            mean_trace - sem_trace,
            mean_trace + sem_trace,
            color=color if color else "gray",
            alpha=0.3,
        )
        ax.axvline(0, color="k", linestyle="--", linewidth=0.75)
        ax.set_title(f"{name} ({len(times)})")
        ax.set_xlabel("Time (s)")
    axes[0].set_ylabel("Δδ power / baseline")
    plt.tight_layout()
    plt.show()






def main(csv_path: str, edf_path: str, *, tmin: float = -10.0, tmax: float = 10.0, output_dir: str = "results/transitions") -> None:
    """High‑level wrapper: parse CSV, identify transitions and plot delta power.

    Parameters
    ----------
    csv_path : str
        Path to the annotation CSV.
    edf_path : str
        Path to the EDF recording.
    tmin, tmax : float
        Window limits relative to each transition (in seconds).
    """
    df = parse_stage_csv(csv_path)
    # Adjust segment times so that multiple 7200 s chunks form a continuous timeline.
    # Modify ``segment_length`` if your recording segments have a different duration.
    df = adjust_segment_times(df, segment_length=7200.0)
    transitions = identify_transitions(df)
    # Load the EEG recording
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose="error")
    # Optionally restrict to EEG channels only (if the recording includes EMG, EOG, etc.)
    picks = mne.pick_types(raw.info, eeg=True)
    pick_ch_names = [raw.ch_names[i] for i in picks]
    # Assign colours per transition
    default_colors = {
        "nrem->wake": "tab:blue",
        "wake->nrem": "tab:orange",
        "nrem->rem": "tab:green",
        "rem->wake": "tab:red",
    }
    plot_transitions(raw, transitions, tmin=tmin, tmax=tmax, picks=pick_ch_names, colors=default_colors, output_dir=output_dir)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path")
    parser.add_argument("edf_path")
    parser.add_argument("--tmin", type=float, default=-10.0)
    parser.add_argument("--tmax", type=float, default=10.0)
    parser.add_argument("--outdir", default="results/transitions")
    args = parser.parse_args()
    main(args.csv_path, args.edf_path, tmin=args.tmin, tmax=args.tmax, output_dir=args.outdir)
