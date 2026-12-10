"""
sleep_transition_plot.py
========================

This script demonstrates how to integrate a CSV annotation file with
an EEG recording (EDF) to generate event‑locked average time courses
for different sleep stage transitions.  It reads the annotation
containing the start and end times of each sleep stage, identifies
transitions (e.g. NREM→Wake), extracts long epochs around each
transition from the EDF file, and plots the average EEG amplitude
trajectory with a shaded confidence band for each transition type.

Assumptions
-----------

* The CSV has at least three columns: start time (s), end time (s), and
  stage label.  The script treats anything not equal to `'w'` or `'r'`
  as NREM (collectively), but you can adjust the mapping to be more
  specific.
* Times in the CSV are in seconds.  If your file lists sample indices,
  divide by the sampling rate of your EDF file before passing them
  to the event generator.
* The script averages the raw EEG voltage across all channels and
  events.  If you are interested in specific frequency bands, you can
  modify the code to call `compute_band_power` from
  `eeg_transition_analysis.py` instead of using the raw signal.

Usage
-----

Adjust the ``csv_path`` and ``edf_path`` variables in the
``if __name__ == '__main__'`` block at the bottom of the file, then
run the script with Python.  It will display a figure with one
subplot per transition type (NREM→Wake, Wake→NREM, NREM→REM,
REM→Wake).

Dependencies: pandas, numpy, mne, matplotlib, scipy.  Install them via
``pip install pandas numpy mne matplotlib scipy``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import mne
import matplotlib.pyplot as plt
from scipy.stats import sem
from typing import Dict, List, Sequence, Tuple
import numpy as np
from eeg_transition_analysis import extract_epochs, compute_band_power
from scipy.stats import sem

def extract_delta_power_and_average(
    raw,
    event_times,
    *,
    tmin=-20.0,
    tmax=20.0,
    baseline=(-10.0, -5.0),
):
    """
    从 raw 中提取事件窗口，计算 δ 波功率并做基线归一化。

    Parameters
    ----------
    raw : mne.io.Raw
        EEG 原始数据。
    event_times : list of float
        转变时间（秒）。
    tmin, tmax : float
        相对事件的窗口边界（秒）。
    baseline : tuple (float, float)
        作为基线区间的时间段（相对事件时间，秒）。

    Returns
    -------
    mean_trace : ndarray
        归一化 δ 功率的平均时间序列。
    sem_trace : ndarray
        对应的标准误差。
    times : ndarray
        时间轴（相对于事件时间）。
    """
    # 提取长窗口
    epochs = extract_epochs(raw, event_times, tmin=tmin, tmax=tmax, baseline=None)
    # 计算 δ 频段功率
    band_power, freqs = compute_band_power(
        epochs, bands={'delta': (0.5, 4)}, method='welch'
    )
    delta_power = band_power['delta']  # (n_events, n_channels)
    # 平均所有通道
    delta_mean_ch = delta_power.mean(axis=1)  # (n_events, n_times)

    # 基线区间掩码
    times = epochs.times  # 相对事件的时间向量
    baseline_mask = (times >= baseline[0]) & (times <= baseline[1])
    baseline_val = delta_mean_ch[:, baseline_mask].mean(axis=1, keepdims=True)

    # 归一化：ΔP/Pbaseline
    delta_norm = (delta_mean_ch - baseline_val) / baseline_val

    mean_trace = delta_norm.mean(axis=0)
    sem_trace = delta_norm.std(axis=0) / np.sqrt(delta_norm.shape[0])
    return mean_trace, sem_trace, times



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
    # Normalize stage labels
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


def extract_and_average(
    mean_trace, sem_trace, time_vec = extract_delta_power_and_average(
    raw, times_list, tmin=tmin, tmax=tmax, baseline=(-10.0, -5.0)
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract long epochs around events and average across events and channels.

    Parameters
    ----------
    raw : mne.io.Raw
        EEG recording loaded with MNE.
    event_times : sequence of float
        Event times in seconds.
    tmin, tmax : float
        Start and end of the window relative to each event (seconds).
    picks : list of str or None
        Channels to include.  If None, use all EEG channels.

    Returns
    -------
    mean_trace : ndarray
        1‑D array of length n_times with the average amplitude trajectory.
    sem_trace : ndarray
        Standard error of the mean at each time point.
    """
    if not event_times:
        raise ValueError("No events provided for this transition type.")
    sfreq = raw.info["sfreq"]
    events = np.column_stack([
        (np.rint(np.array(event_times) * sfreq)).astype(int),
        np.zeros(len(event_times), dtype=int),
        np.ones(len(event_times), dtype=int),
    ])
    epochs = mne.Epochs(
        raw,
        events=events,
        event_id={"transition": 1},
        tmin=tmin,
        tmax=tmax,
        baseline=None,
        picks=picks,
        preload=True,
        verbose="error",
    )
    data = epochs.get_data()  # shape (n_events, n_channels, n_times)
    # Average across channels
    data_mean_ch = data.mean(axis=1)  # shape (n_events, n_times)
    mean_trace = data_mean_ch.mean(axis=0)
    sem_trace = sem(data_mean_ch, axis=0)
    return mean_trace, sem_trace


def plot_transitions(
    raw: mne.io.Raw,
    transitions: Dict[str, List[float]],
    *,
    tmin: float = -20.0,
    tmax: float = 20.0,
    picks: Sequence[str] | None = None,
    colors: Dict[str, str] | None = None,
    figsize: Tuple[int, int] = (12, 3),
) -> None:
    """Plot average amplitude trajectories for each transition type.

    Parameters
    ----------
    raw : mne.io.Raw
        EEG recording.
    transitions : dict
        Mapping from transition names to lists of event times (seconds).
    tmin, tmax : float
        Window boundaries relative to each event.
    picks : list of str or None
        Channels to include.  If None, all data channels are used.
    colors : dict or None
        Optional mapping from transition names to line colours.
    figsize : tuple
        Size of the figure.
    """
    n_transitions = len(transitions)
    fig, axes = plt.subplots(1, n_transitions, figsize=(figsize[0], figsize[1]), sharey=True)
    if n_transitions == 1:
        axes = [axes]
    time_vec = np.linspace(tmin, tmax, int((tmax - tmin) * raw.info["sfreq"]) + 1)
    for ax, (name, times) in zip(axes, transitions.items()):
        mean_trace, sem_trace = extract_and_average(raw, times, tmin=tmin, tmax=tmax, picks=picks)
        color = None
        if colors is not None:
            color = colors.get(name)
        ax.plot(time_vec, mean_trace, color=color if color else 'k')
        ax.fill_between(time_vec, mean_trace - sem_trace, mean_trace + sem_trace,
                        color=color if color else 'gray', alpha=0.3)
        ax.axvline(0, color='k', linestyle='--', linewidth=0.75)
        ax.set_title(f"{name} ({len(times)})")
        ax.set_xlabel('Time (s)')
    axes[0].set_ylabel('Amplitude (raw units)')
    plt.tight_layout()
    plt.show()


def main(csv_path: str, edf_path: str, *, tmin: float = -20.0, tmax: float = 20.0) -> None:
    """High‑level wrapper: parse CSV, identify transitions and plot.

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
    transitions = identify_transitions(df)
    # Load the EEG recording
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose='error')
    # Optionally restrict to EEG channels
    picks = mne.pick_types(raw.info, eeg=True)
    # Convert numeric indices to channel names for readability
    pick_ch_names = [raw.ch_names[i] for i in picks]
    # Create a simplified color palette
    default_colors = {
        'nrem->wake': 'tab:blue',
        'wake->nrem': 'tab:orange',
        'nrem->rem': 'tab:green',
        'rem->wake': 'tab:red',
    }
    plot_transitions(raw, transitions, tmin=tmin, tmax=tmax, picks=pick_ch_names, colors=default_colors)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path")
    parser.add_argument("edf_path")
    parser.add_argument("--tmin", type=float, default=-20.0)
    parser.add_argument("--tmax", type=float, default=20.0)
    args = parser.parse_args()
    main(args.csv_path, args.edf_path, tmin=args.tmin, tmax=args.tmax)
