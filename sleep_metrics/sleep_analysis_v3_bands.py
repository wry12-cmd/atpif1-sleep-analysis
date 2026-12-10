#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sleep analysis pipeline (v3, multi-band + per-stage metrics)

Features vs v2:
- Computes band power for multiple frequency bands at once (configurable).
- Splits delta into delta1 (0.5–2 Hz) and delta2 (2–4 Hz) by default.
- Computes per-stage (NREM/REM/Wake) total time and bout counts.
- Still computes awakenings/hour (NREM→Wake transitions per hour).
- Outputs a tidy CSV with all metrics.
- Compatible with EDF + CSV hypnogram input scheme used previously.

Meta CSV required columns: AnimalID, Group, SessionType, EDF, Hypnogram
Optional: TotalDur_sec (otherwise estimated from hypnogram last onset+dur)
"""

import argparse, os, sys, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch

# ---- Utilities (largely compatible with your v2) ----

def _lazy_import_mne():
    try:
        import mne
        return mne
    except Exception:
        print("[ERROR] mne is required for EDF reading. Install with: pip install mne", file=sys.stderr)
        raise

def parse_list_arg(x):
    if not x:
        return []
    return [s.strip() for s in str(x).split(',') if s.strip() != '']

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

class StageMap:
    def __init__(self, nrem, rem, wake):
        self.nrem = nrem
        self.rem = rem
        self.wake = wake

def normalize_stage(v):
    if isinstance(v, str):
        return v.strip()
    try:
        return str(int(v))
    except Exception:
        return str(v)

def in_set(v, allowed):
    return normalize_stage(v) in [normalize_stage(a) for a in allowed]

def load_hypnogram(csv_path, stage_col, onset_col, dur_col):
    df = pd.read_csv(csv_path)
    for c in (stage_col, onset_col, dur_col):
        if c not in df.columns:
            raise ValueError(f"Hypnogram missing column '{c}' in {csv_path}")
    df = df.copy()
    df[onset_col] = pd.to_numeric(df[onset_col], errors="coerce")
    df[dur_col] = pd.to_numeric(df[dur_col], errors="coerce")
    if df[[onset_col, dur_col]].isna().any().any():
        raise ValueError(f"NaNs in hypnogram timing columns in {csv_path}")
    df = df.sort_values(onset_col, kind="mergesort").reset_index(drop=True)
    return df

def hypnogram_to_epochs(df, stage_map, stage_col, onset_col, dur_col):
    out = {"NREM": [], "REM": [], "Wake": []}
    for _, r in df.iterrows():
        start = float(r[onset_col])
        end = start + float(r[dur_col])
        st = r[stage_col]
        if in_set(st, stage_map.nrem):
            out["NREM"].append((start, end))
        elif in_set(st, stage_map.rem):
            out["REM"].append((start, end))
        elif in_set(st, stage_map.wake):
            out["Wake"].append((start, end))
    return out

def merge_intervals(eps):
    if not eps:
        return []
    eps = sorted(eps, key=lambda x: x[0])
    merged = []
    s0, e0 = eps[0]
    for s, e in eps[1:]:
        if s <= e0 + 1e-6:
            e0 = max(e0, e)
        else:
            merged.append((s0, e0))
            s0, e0 = s, e
    merged.append((s0, e0))
    return merged

def compute_bouts(stage_epochs):
    merged = merge_intervals(stage_epochs)
    return [max(0.0, e - s) for s, e in merged]

def count_awakenings_per_hour(nrem_epochs, wake_epochs, total_dur_sec):
    nrem = merge_intervals(nrem_epochs)
    wake = merge_intervals(wake_epochs)
    i = j = transitions = 0
    while i < len(nrem) and j < len(wake):
        n_s, n_e = nrem[i]
        w_s, w_e = wake[j]
        if abs(n_e - w_s) <= 1.0:
            transitions += 1
            i += 1; j += 1
        elif n_e < w_s:
            i += 1
        else:
            j += 1
    total_hours = max(float(total_dur_sec) / 3600.0, 1e-6)
    return transitions / total_hours

def read_eeg(edf_path, eeg_channel=None):
    mne = _lazy_import_mne()
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose="ERROR")
    chs = raw.info["ch_names"]
    print(f"[INFO] EDF channels: {chs}")
    if eeg_channel:
        target = None
        for ch in chs:
            if ch == eeg_channel or ch.strip() == eeg_channel.strip():
                target = ch; break
            if ch.lower().strip() == eeg_channel.lower().strip():
                target = ch; break
        if target is None:
            raise ValueError(f"Channel '{eeg_channel}' not found; available: {chs}")
        picks = mne.pick_channels(chs, include=[target])
        data, sfreq = raw.get_data(picks=picks, units="uV")[0], raw.info["sfreq"]
        print(f"[INFO] Using channel: {target}")
    else:
        data, sfreq = raw.get_data(units="uV")[0], raw.info["sfreq"]
        print(f"[INFO] Using default first channel: {chs[0]}")
    return np.asarray(data, dtype=float), float(sfreq)

def extract_stage_signal(data, fs, epochs):
    segs = []
    N = len(data)
    for s, e in epochs:
        i0 = int(max(0, round(s * fs)))
        i1 = int(min(N, round(e * fs)))
        if i1 > i0:
            segs.append(data[i0:i1])
    return np.concatenate(segs, axis=0) if segs else np.array([], dtype=float)

def bandpower_welch(x, fs, fmin, fmax, nperseg, noverlap=None):
    from scipy.signal import welch as _welch
    f, Pxx = _welch(x, fs=fs, nperseg=nperseg, noverlap=noverlap, detrend="constant")
    mask = (f >= fmin) & (f <= fmax)
    if not np.any(mask):
        return float("nan")
    df = np.mean(np.diff(f))
    return float(np.trapz(Pxx[mask], dx=df))

def parse_bands_arg(bands_str):
    """
    Parse frequency band spec:
    "delta1:0.5-2,delta2:2-4,theta:6-9,alpha:9-12,beta:12-30,gamma:30-80"
    Returns: list of (name, fmin, fmax)
    """
    out = []
    if not bands_str:
        return out
    items = [s.strip() for s in bands_str.split(',') if s.strip()]
    for it in items:
        try:
            nm, rng = it.split(':', 1)
            lo, hi = rng.split('-', 1)
            out.append((nm.strip(), float(lo), float(hi)))
        except Exception:
            raise ValueError(f"Invalid band spec: '{it}'. Use name:low-high,comma-separated.")
    return out

def per_stage_bandpowers(data, fs, epochs_dict, bands, epoch_sec=10):
    """
    Compute bandpower on concatenated signal within each stage.
    Returns dict: {"NREM": {bandname: power, ...}, "REM": {...}, "Wake": {...}}
    """
    nperseg = max(int(epoch_sec * fs), int(2 * fs))
    noverlap = int(0.5 * nperseg)
    out = {}
    for st in ["NREM", "REM", "Wake"]:
        x = extract_stage_signal(data, fs, epochs_dict.get(st, []))
        st_res = {}
        if x.size == 0:
            for (nm, _, _) in bands:
                st_res[nm] = float("nan")
        else:
            for (nm, lo, hi) in bands:
                st_res[nm] = bandpower_welch(x, fs, lo, hi, nperseg=nperseg, noverlap=noverlap)
        out[st] = st_res
    return out

# ---- Main ----

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True, help="CSV with columns: AnimalID,Group,SessionType,EDF,Hypnogram[,TotalDur_sec]")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--eeg-channel", default=None)
    ap.add_argument("--sfreq", type=float, default=None)
    ap.add_argument("--epoch-sec", type=int, default=10)
    ap.add_argument("--stage-col", default="stage")
    ap.add_argument("--onset-col", default="onset_sec")
    ap.add_argument("--dur-col", default="duration_sec")
    ap.add_argument("--nrem-codes", default="2")
    ap.add_argument("--rem-codes", default="4")
    ap.add_argument("--wake-codes", default="w")
    # Default bands include split delta
    ap.add_argument("--bands", default="delta1:0.5-2,delta2:2-4,theta:6-9,alpha:9-12,beta:12-30,gamma:30-80",
                    help="Comma-separated: name:low-high (Hz). Example: 'delta1:0.5-2,delta2:2-4,theta:6-9'")
    args = ap.parse_args()

    ensure_dir(args.outdir)
    stage_map = StageMap(parse_list_arg(args.nrem_codes),
                         parse_list_arg(args.rem_codes),
                         parse_list_arg(args.wake_codes))

    # robust read for meta
    try:
        meta = pd.read_csv(args.meta)
    except UnicodeDecodeError:
        meta = pd.read_csv(args.meta, encoding="utf-8-sig")

    bands = parse_bands_arg(args.bands)
    if not bands:
        raise ValueError("No frequency bands parsed. Please pass --bands.")

    rows = []
    for _, r in meta.iterrows():
        animal = str(r["AnimalID"])
        group = str(r["Group"])
        sess  = str(r["SessionType"])
        edf   = str(r["EDF"])
        hyp   = str(r["Hypnogram"])

        if not os.path.exists(edf):
            print(f"[WARN] EDF not found: {edf}", file=sys.stderr); continue
        if not os.path.exists(hyp):
            print(f"[WARN] Hypnogram not found: {hyp}", file=sys.stderr); continue

        # Load hypnogram & epochs
        try:
            hdf = load_hypnogram(hyp, args.stage_col, args.onset_col, args.dur_col)
            epochs = hypnogram_to_epochs(hdf, stage_map, args.stage_col, args.onset_col, args.dur_col)
        except Exception as e:
            print(f"[ERROR] {animal} hypnogram parse failed: {e}", file=sys.stderr)
            continue

        # Read EEG
        try:
            data, fs = read_eeg(edf, eeg_channel=args.eeg_channel)
        except Exception as e:
            print(f"[ERROR] {animal} EDF read failed: {e}", file=sys.stderr)
            continue
        if args.sfreq:
            fs = float(args.sfreq)

        # Stage durations (seconds) + bout counts
        stage_time = {st: float(sum((e - s) for s, e in epochs.get(st, []))) for st in ["NREM","REM","Wake"]}
        stage_bouts = {st: len(compute_bouts(epochs.get(st, []))) for st in ["NREM","REM","Wake"]}

        # Total duration
        total_sec_est = None
        if "TotalDur_sec" in meta.columns:
            try:
                total_sec_est = float(r["TotalDur_sec"])
            except Exception:
                total_sec_est = None
        if total_sec_est is None or total_sec_est <= 0:
            total_sec_est = float(hdf[args.onset_col].iloc[-1] + hdf[args.dur_col].iloc[-1])

        # Awakenings/hour (NREM->Wake)
        awak_per_h = count_awakenings_per_hour(epochs["NREM"], epochs["Wake"], total_sec_est)

        # Per-stage bandpowers
        bandpowers = per_stage_bandpowers(data, fs, epochs, bands, epoch_sec=args.epoch_sec)

        # Assemble row
        row = {
            "AnimalID": animal, "Group": group, "SessionType": sess,
            "NREM_time_sec": stage_time["NREM"], "REM_time_sec": stage_time["REM"], "Wake_time_sec": stage_time["Wake"],
            "NREM_bout_count": stage_bouts["NREM"], "REM_bout_count": stage_bouts["REM"], "Wake_bout_count": stage_bouts["Wake"],
            "Awakenings_per_hour": awak_per_h,
            "TotalDur_sec": total_sec_est,
            "EpochLen_sec": int(args.epoch_sec)
        }
        # Flatten bandpowers into columns like: NREM_power_delta1, REM_power_delta1, Wake_power_delta1, etc.
        for st in ["NREM","REM","Wake"]:
            for (nm, lo, hi) in bands:
                col = f"{st}_power_{nm}"
                row[col] = bandpowers[st].get(nm, float("nan"))

        rows.append(row)

    out = pd.DataFrame(rows)

    # Save wide CSV
    out_path = os.path.join(args.outdir, "summary_metrics_v3.csv")
    out.to_csv(out_path, index=False)
    print(f"[OK] Saved metrics -> {out_path}")

    # Optional: quick group scatter for a couple of key metrics
    def save_scatter(ycol, ylabel):
        if ycol not in out.columns or out[ycol].dropna().empty:
            return
        plt.figure()
        groups = sorted(out['Group'].dropna().unique().tolist())
        for gi, g in enumerate(groups):
            y = out.loc[out['Group']==g, ycol].values.astype(float)
            x = np.full_like(y, gi+1, dtype=float)
            plt.scatter(x, y, label=g)
        plt.xticks(range(1, len(groups)+1), groups)
        plt.ylabel(ylabel)
        plt.title(ylabel)
        plt.tight_layout()
        fig_path = os.path.join(args.outdir, f"scatter_{ycol}.png")
        plt.savefig(fig_path, dpi=200)
        plt.close()
        print(f"[OK] Saved plot -> {fig_path}")

    # Example plots: NREM delta1 & delta2
    save_scatter("NREM_power_delta1", "NREM power (delta1 0.5–2 Hz)")
    save_scatter("NREM_power_delta2", "NREM power (delta2 2–4 Hz)")

if __name__ == "__main__":
    main()
