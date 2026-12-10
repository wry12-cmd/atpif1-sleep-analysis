# ATPIF1 sleep EEG analysis

Python scripts for summarizing scored sleep recordings, visualizing state transitions, and analyzing the stage-specific EEG spectral comparisons from the ATPIF1 and taurine study.

## Setup

Use Python 3.10 or newer. Create a virtual environment, activate it, and install the requirements.

```sh
python -m venv .venv
python -m pip install -r requirements.txt
```

For the staging notebook, also install Jupyter and YASA using `python -m pip install notebook yasa`.

## Sleep duration, bouts, and band power

```sh
python sleep_metrics/sleep_analysis_v3_bands.py --meta data/sessions.csv --outdir results/metrics --eeg-channel EEG1
```

Start with the headers in `examples/`. Put one recording per row in the session CSV. The EDF and hypnogram columns accept absolute paths or paths relative to the directory from which you launch the command. Hypnogram onset and duration are in seconds. The default codes are `w` for wake, `2` for NREM, and `4` for REM. Run either script with `--help` for column names, stage codes, and frequency-band options. The v2 script is retained for the original NREM delta and bout-duration summaries.

## State transition plots

```sh
python transitions/sleep_transition_plot.py data/transitions.csv data/recording.edf
python transitions/sleep_transition_plot_delta.py data/transitions.csv data/recording.edf --outdir results/transitions
```

Use a headerless annotation CSV with start time, end time, and stage in the first three columns. Times are in seconds. The delta script retains the original 7,200-second segment offset handling.

## Stage-specific spectra and delta windows

```sh
python figure5/summarize_stage_spectra.py data/spectra_0.5_80Hz.json results/figure5
```

The input is a JSON array of precomputed per-animal, per-channel PSDs. Each record has an `animal`, a `group` (`KO` or `TAU`), a `channel`, a frequency array in Hz, and a `psd` object with aligned `Wake`, `NREM`, and `REM` arrays.

Each PSD is divided by that animal's own maximum within 4–8 Hz for the same state and channel. For display, the group mean and SEM are then divided by the same group-specific factor. Animal-level delta-window averages use the first normalization. The scripts report raw two-sided Welch t-test P values. The delta window is 0.5 ≤ f < 4 Hz. Delta1 is 0.75–1.75 Hz and delta2 is 2.5–3.5 Hz, both inclusive.

This command begins with PSDs after artifact screening. The raw EDF-to-PSD preparation, reviewed annotations, and analysis datasets are separate study materials.

## Assisted staging

`staging/automatic_sleep_staging.ipynb` is the local adaptation of the YASA example. Set `dfile` to your EDF and check the EEG and EMG channel names before using it. Review predicted labels against the recording before using them as a hypnogram. The notebook retains the upstream BSD notice in `staging/LICENSE-YASA`. See the [upstream YASA notebook](https://github.com/raphaelvallat/yasa/blob/master/notebooks/14_automatic_sleep_staging.ipynb).
