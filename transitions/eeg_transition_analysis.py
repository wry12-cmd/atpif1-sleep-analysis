"""
eeg_transition_analysis.py
==========================

This module provides a set of helper functions to analyze
electroencephalogram (EEG) data stored in EDF files.  The focus
of the analysis is on short time windows surrounding sleep-state
transitions (sometimes called *fragments*) in mice.  It assumes
that you already know roughly when a transition occurs (e.g., the
times were marked manually during sleep scoring) but you wish to
extract a window of data around each transition to compare a
wild‑type (control) group against a gene knock‑out group.  The
functions use the MNE‑Python package to handle EDF files and the
creation of short *epochs* around the event of interest.  For
spectral analysis, the functions compute the average power within
classical frequency bands (delta, theta, alpha, beta and gamma)
using Welch's method.

Example usage
-------------

Assume you have two lists of EDF files corresponding to wild‑type
and knock‑out animals (`wild_files` and `ko_files`), and for each
file you have a corresponding list of transition times in seconds.
You can call the high‑level ``compare_groups`` function to
automatically extract epochs and compute band powers:

>>> from eeg_transition_analysis import compare_groups, DEFAULT_BANDS
>>> wild_files = ["wild_mouse1.edf", "wild_mouse2.edf"]
>>> ko_files = ["ko_mouse1.edf", "ko_mouse2.edf"]
>>> wild_times = [[10.5, 20.3, 31.0], [15.2, 25.0]]
>>> ko_times = [[12.0, 22.5], [18.1, 29.4, 40.2]]
>>> result = compare_groups(
...     wild_files, wild_times,
...     ko_files, ko_times,
...     tmin=-1.0, tmax=1.0,
...     bands=DEFAULT_BANDS
... )
>>> wild_band_power = result["wild_type"]
>>> ko_band_power = result["knockout"]
>>> # Now you can visualise or statistically compare the band powers.

The functions defined here are intentionally flexible: you can
customise the frequency bands of interest, the length of the epoch
window (via ``tmin`` and ``tmax``), and whether or not to remove
baseline offsets.  All functions return NumPy arrays or Python
dictionaries, making it straightforward to feed the results into
subsequent statistical tests or visualisation routines.

Dependencies
------------

You need to have ``mne`` and its dependencies installed.  MNE
provides high‑level functions for reading EDF files and creating
epochs.  The code relies on features documented in the official
MNE manual, such as ``mne.io.read_raw_edf`` for reading EDF files
and ``mne.Epochs`` for constructing epochs.  When constructing
epochs, the ``tmin`` and ``tmax`` parameters specify the start and
end of the epoch relative to each event; MNE includes the samples
at these boundaries【262729840091354†L763-L767】.  For spectral
analysis, the code leverages the ``compute_psd`` method which can
operate on a specified time span and frequency range
【707915283383957†L368-L379】.
"""

from __future__ import annotations

import numpy as np
import mne
from typing import Iterable, List, Dict, Tuple, Sequence


# Default frequency bands in Hz
DEFAULT_BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 12),
    "beta": (12, 30),
    "gamma": (30, 80),
}


def load_raw_edf(file_path: str) -> mne.io.Raw:
    """Load an EDF/EDF+ file into an MNE Raw object.

    Parameters
    ----------
    file_path : str
        Path to the EDF file on disk.

    Returns
    -------
    raw : mne.io.Raw
        The continuous EEG recording loaded into MNE.

    Notes
    -----
    This function uses ``mne.io.read_raw_edf`` with ``preload=True`` to
    immediately load the data into memory.  MNE automatically parses
    channel information and sampling frequency from the EDF header
    【326148384067278†L357-L363】.
    """
    raw = mne.io.read_raw_edf(
        file_path,
        preload=True,
        verbose="error",  # suppress filter warnings
    )
    return raw


def build_event_array(event_times: Sequence[float], sfreq: float) -> np.ndarray:
    """Construct an events array from a list of times.

    Parameters
    ----------
    event_times : sequence of float
        Times of transitions in seconds.
    sfreq : float
        Sampling frequency of the recording.

    Returns
    -------
    events : ndarray, shape (n_events, 3)
        MNE events array.  The first column contains sample indices,
        the second column is always ``0`` (by convention), and the third
        column contains an integer event identifier (all ones here).

    Notes
    -----
    MNE expects events as integers referring to sample indices, not
    times.  Multiplying by the sampling frequency and rounding will
    convert seconds to sample numbers.  See the documentation for
    ``mne.Epochs`` where ``tmin`` and ``tmax`` refer to times
    relative to these events【262729840091354†L763-L767】.
    """
    event_times = np.asarray(event_times, dtype=float)
    sample_indices = np.rint(event_times * sfreq).astype(int)
    # event_id is set to 1 for all transitions; change if you have
    # multiple event types
    event_ids = np.ones_like(sample_indices, dtype=int)
    zeros = np.zeros_like(sample_indices, dtype=int)
    events = np.column_stack([sample_indices, zeros, event_ids])
    return events


def extract_epochs(
    raw: mne.io.Raw,
    event_times: Sequence[float],
    *,
    tmin: float,
    tmax: float,
    baseline: Tuple[float | None, float | None] | None = None,
    picks: Sequence[str] | None = None,
) -> mne.Epochs:
    """Extract epochs around specified event times.

    Parameters
    ----------
    raw : mne.io.Raw
        Continuous data loaded with :func:`load_raw_edf`.
    event_times : sequence of float
        List of times (in seconds) around which epochs will be
        extracted.
    tmin : float
        Start of each epoch relative to the event (negative values
        extract data before the event)【262729840091354†L763-L767】.
    tmax : float
        End of each epoch relative to the event【262729840091354†L763-L767】.
    baseline : tuple of floats or None, optional
        Baseline interval for each epoch.  By default, no baseline
        correction is applied.  To subtract the mean of the data
        before the event, pass ``(None, 0)``.  See MNE documentation
        for details.
    picks : sequence of str or None
        Channels to include.  If ``None``, all data channels are used.

    Returns
    -------
    epochs : mne.Epochs
        An epoched object where each epoch corresponds to one
        transition window.

    Notes
    -----
    The epochs are constructed using ``mne.Epochs``.  Internally, the
    events array is built from the event times via
    :func:`build_event_array`, and MNE will include samples at the
    boundaries of ``tmin`` and ``tmax``【262729840091354†L763-L767】.
    """
    sfreq = raw.info["sfreq"]
    events = build_event_array(event_times, sfreq)
    # event_id dict: use label 'transition' for the single event type
    event_id = {"transition": 1}
    epochs = mne.Epochs(
        raw,
        events=events,
        event_id=event_id,
        tmin=tmin,
        tmax=tmax,
        baseline=baseline,
        picks=picks,
        preload=True,
        verbose="error",
    )
    return epochs


def compute_band_power(
    epochs: mne.Epochs,
    bands: Dict[str, Tuple[float, float]] = DEFAULT_BANDS,
    method: str = "welch",
    *,
    fmin: float | None = None,
    fmax: float | None = None,
    tmin: float | None = None,
    tmax: float | None = None,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Compute average band power for each epoch and channel.

    Parameters
    ----------
    epochs : mne.Epochs
        Epoched data around transition events.
    bands : dict
        Dictionary mapping band names to (low, high) frequency limits in Hz.
    method : {'welch', 'multitaper'}, optional
        Spectral estimation method.  The default uses Welch's
        method; for short epochs multitaper can provide better
        spectral resolution【707915283383957†L368-L379】.
    fmin : float or None, optional
        Minimum frequency of interest.  If provided, overrides the
        lower bound of all bands.
    fmax : float or None, optional
        Maximum frequency of interest.  If provided, overrides the
        upper bound of all bands.
    tmin : float or None, optional
        Start time (in seconds) within each epoch to compute the PSD.
        If None, uses the full epoch.【707915283383957†L368-L379】
    tmax : float or None, optional
        End time (in seconds) within each epoch to compute the PSD.
        If None, uses the full epoch【707915283383957†L368-L379】.

    Returns
    -------
    band_power : dict
        Dictionary with keys equal to ``bands.keys()``.  Each entry is an
        ndarray of shape (n_epochs, n_channels) containing the average
        power within that frequency band for each epoch and channel.
    freqs : ndarray
        Frequency bins corresponding to the PSD estimate.  Useful
        if you wish to plot or further process the full spectrum.

    Notes
    -----
    This function leverages MNE's built‑in ``compute_psd`` method,
    which can compute spectra over a specific time span and frequency
    range【707915283383957†L368-L379】.  The PSD is then integrated
    (averaged) across the bins that fall into each requested band.
    """
    # Determine frequency limits for PSD computation
    if fmin is None:
        fmin = min(low for low, _ in bands.values())
    if fmax is None:
        fmax = max(high for _, high in bands.values())

    # Compute PSD; returns an EpochsSpectrum
    spectrum = epochs.compute_psd(
        method=method,
        fmin=fmin,
        fmax=fmax,
        tmin=tmin,
        tmax=tmax,
    )
    psds, freqs = spectrum.get_data(return_freqs=True)
    # psds shape: (n_epochs, n_channels, n_freqs)

    band_power: Dict[str, np.ndarray] = {}
    for band_name, (low, high) in bands.items():
        # Adjust boundaries if global fmin/fmax override is set
        band_low = max(low, fmin)
        band_high = min(high, fmax)
        # Find frequency indices within band
        idx = np.where((freqs >= band_low) & (freqs < band_high))[0]
        if idx.size == 0:
            raise ValueError(
                f"No frequency bins found for band '{band_name}' "
                f"within the computed range {fmin}-{fmax} Hz."
            )
        # Average power over the selected frequency bins
        power = psds[:, :, idx].mean(axis=-1)
        band_power[band_name] = power
    return band_power, freqs


def aggregate_group_band_power(
    files: Sequence[str],
    event_times_list: Sequence[Sequence[float]],
    *,
    tmin: float,
    tmax: float,
    bands: Dict[str, Tuple[float, float]] = DEFAULT_BANDS,
    baseline: Tuple[float | None, float | None] | None = None,
    picks: Sequence[str] | None = None,
    psd_method: str = "welch",
    fmin: float | None = None,
    fmax: float | None = None,
    epoch_psd_tmin: float | None = None,
    epoch_psd_tmax: float | None = None,
) -> Dict[str, np.ndarray]:
    """Aggregate band power across multiple files for one group.

    Parameters
    ----------
    files : sequence of str
        EDF file paths for one experimental group (e.g. wild type).
    event_times_list : sequence of sequences
        Each element corresponds to the event times (seconds) for the
        file at the same index in ``files``.
    tmin : float
        Start of each epoch relative to the event.
    tmax : float
        End of each epoch relative to the event.
    bands : dict
        Frequency bands of interest.
    baseline : tuple or None
        Baseline correction for epochs.
    picks : list of str or None
        Channels to include.
    psd_method : {'welch', 'multitaper'}
        Spectral estimation method.
    fmin, fmax : float or None
        Limits for PSD calculation.
    epoch_psd_tmin, epoch_psd_tmax : float or None
        Time limits within each epoch for PSD calculation.  If None, use
        the full epoch.

    Returns
    -------
    aggregated_band_power : dict
        Dictionary with the same keys as ``bands``.  Each value is a
        1‑D array where each element is the average band power for
        one animal (averaged over epochs and channels).

    Notes
    -----
    Band powers are first averaged across channels and epochs within
    each individual file.  Then, a list of these per‑file averages is
    returned.  You can later compute group statistics (mean, median,
    confidence intervals) across animals.
    """
    aggregated_band_power: Dict[str, List[float]] = {name: [] for name in bands}

    for file_path, event_times in zip(files, event_times_list):
        raw = load_raw_edf(file_path)
        epochs = extract_epochs(
            raw,
            event_times,
            tmin=tmin,
            tmax=tmax,
            baseline=baseline,
            picks=picks,
        )
        band_power, _ = compute_band_power(
            epochs,
            bands=bands,
            method=psd_method,
            fmin=fmin,
            fmax=fmax,
            tmin=epoch_psd_tmin,
            tmax=epoch_psd_tmax,
        )
        # Average across epochs (0) and channels (1)
        for band_name, power in band_power.items():
            aggregated_band_power[band_name].append(power.mean())
    return aggregated_band_power


def compare_groups(
    wild_files: Sequence[str],
    wild_event_times: Sequence[Sequence[float]],
    ko_files: Sequence[str],
    ko_event_times: Sequence[Sequence[float]],
    *,
    tmin: float,
    tmax: float,
    bands: Dict[str, Tuple[float, float]] = DEFAULT_BANDS,
    baseline: Tuple[float | None, float | None] | None = None,
    picks: Sequence[str] | None = None,
    psd_method: str = "welch",
    fmin: float | None = None,
    fmax: float | None = None,
    epoch_psd_tmin: float | None = None,
    epoch_psd_tmax: float | None = None,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Compute band power statistics for wild‑type and knock‑out groups.

    Parameters
    ----------
    wild_files, ko_files : sequence of str
        EDF file paths for the two groups.
    wild_event_times, ko_event_times : sequence of sequences
        Event times (in seconds) for each file in the respective group.
    tmin, tmax : float
        Epoch boundaries relative to event onset.
    bands : dict
        Dictionary of frequency bands.
    baseline : tuple or None
        Baseline correction for epochs.
    picks : list of str or None
        Channels to include.
    psd_method : {'welch', 'multitaper'}
        Spectral estimation method.
    fmin, fmax : float or None
        Limits for PSD calculation.
    epoch_psd_tmin, epoch_psd_tmax : float or None
        Time limits within each epoch for PSD calculation.

    Returns
    -------
    result : dict
        A dictionary with two keys: ``'wild_type'`` and ``'knockout'``.
        Each entry is itself a dict mapping band names to 1‑D arrays of
        per‑animal average power.

    Notes
    -----
    This is a convenience wrapper around :func:`aggregate_group_band_power`.
    It returns the data structured by group name so that downstream
    analysis (e.g., visualisation or statistical testing) can be
    performed easily.
    """
    wild_data = aggregate_group_band_power(
        wild_files,
        wild_event_times,
        tmin=tmin,
        tmax=tmax,
        bands=bands,
        baseline=baseline,
        picks=picks,
        psd_method=psd_method,
        fmin=fmin,
        fmax=fmax,
        epoch_psd_tmin=epoch_psd_tmin,
        epoch_psd_tmax=epoch_psd_tmax,
    )
    ko_data = aggregate_group_band_power(
        ko_files,
        ko_event_times,
        tmin=tmin,
        tmax=tmax,
        bands=bands,
        baseline=baseline,
        picks=picks,
        psd_method=psd_method,
        fmin=fmin,
        fmax=fmax,
        epoch_psd_tmin=epoch_psd_tmin,
        epoch_psd_tmax=epoch_psd_tmax,
    )
    return {"wild_type": wild_data, "knockout": ko_data}


def plot_group_band_power(
    group_data: Dict[str, Dict[str, Sequence[float]]],
    *,
    bands: Sequence[str] | None = None,
    title: str | None = None,
    output_file: str | None = None,
) -> None:
    """Visualise band power for two groups.

    Parameters
    ----------
    group_data : dict
        Dictionary returned by :func:`compare_groups`.  Must contain
        exactly the keys ``'wild_type'`` and ``'knockout'``.
    bands : sequence of str or None
        List of band names to plot.  If None, uses the keys of the
        band power dictionary as they appear in ``group_data``.
    title : str or None
        Figure title.  If None, a default title is used.
    output_file : str or None
        If provided, the plot is saved to this file instead of being
        displayed interactively.

    Notes
    -----
    The plot shows bar charts of the mean ± standard error of the mean
    (SEM) for each band.  This function relies solely on matplotlib
    and does not return anything.  If you specify ``output_file``, the
    figure is saved in a format inferred from the filename extension.
    """
    import matplotlib.pyplot as plt
    from scipy.stats import sem

    wild_data = group_data.get("wild_type")
    ko_data = group_data.get("knockout")
    if wild_data is None or ko_data is None:
        raise ValueError("group_data must have 'wild_type' and 'knockout' keys")

    # Determine which bands to plot
    if bands is None:
        bands = list(wild_data.keys())
    # Compute means and SEMs
    wild_means = []
    wild_sems = []
    ko_means = []
    ko_sems = []
    for band in bands:
        w = np.asarray(wild_data[band], dtype=float)
        k = np.asarray(ko_data[band], dtype=float)
        wild_means.append(w.mean())
        wild_sems.append(sem(w) if len(w) > 1 else 0)
        ko_means.append(k.mean())
        ko_sems.append(sem(k) if len(k) > 1 else 0)

    x = np.arange(len(bands))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, wild_means, width, yerr=wild_sems, label="Wild‑type", capsize=4)
    ax.bar(x + width / 2, ko_means, width, yerr=ko_sems, label="Knock‑out", capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(bands)
    ax.set_ylabel("Mean band power (µV²/Hz)")
    if title is None:
        title = "Mean band power around transitions"
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    if output_file:
        fig.savefig(output_file)
    else:
        plt.show()


__all__ = [
    "DEFAULT_BANDS",
    "load_raw_edf",
    "build_event_array",
    "extract_epochs",
    "compute_band_power",
    "aggregate_group_band_power",
    "compare_groups",
    "plot_group_band_power",
]