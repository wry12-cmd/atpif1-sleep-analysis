
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sleep analysis pipeline (v2 + wake/rem metrics, now with bout median & mean for all stages)
- Adds REM/Wake total time + bout counts (previous step)
- NEW: Adds median & mean bout durations for NREM/REM/Wake
"""

import argparse, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch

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
        start = float(r[onset_col]); end = start + float(r[dur_col]); st = r[stage_col]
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
            merged.append((s0, e0)); s0, e0 = s, e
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
        n_s, n_e = nrem[i]; w_s, w_e = wake[j]
        if abs(n_e - w_s) <= 1.0:
            transitions += 1; i += 1; j += 1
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
            if ch == eeg_channel or ch.strip() == eeg_channel.strip() or ch.lower().strip() == eeg_channel.lower().strip():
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

def bandpower_welch(x, fs, fmin, fmax, nperseg, noverlap=None):
    f, Pxx = welch(x, fs=fs, nperseg=nperseg, noverlap=noverlap, detrend="constant")
    mask = (f >= fmin) & (f <= fmax)
    if not np.any(mask):
        return float("nan")
    df = np.mean(np.diff(f))
    return float(np.trapz(Pxx[mask], dx=df))

def extract_stage_signal(data, fs, epochs):
    segs = []
    N = len(data)
    for s, e in epochs:
        i0 = int(max(0, round(s * fs))); i1 = int(min(N, round(e * fs)))
        if i1 > i0:
            segs.append(data[i0:i1])
    return np.concatenate(segs, axis=0) if segs else np.array([], dtype=float)

def nrem_delta_mean_power(edf_path, hyp_csv, stage_map, stage_col, onset_col, dur_col,
                          eeg_channel=None, sfreq_override=None, epoch_sec=10,
                          delta_band=(0.5, 4.0)):
    df = load_hypnogram(hyp_csv, stage_col, onset_col, dur_col)
    epochs = hypnogram_to_epochs(df, stage_map, stage_col, onset_col, dur_col)
    data, fs = read_eeg(edf_path, eeg_channel=eeg_channel)
    if sfreq_override: fs = float(sfreq_override)
    x = extract_stage_signal(data, fs, epochs["NREM"])
    if x.size == 0:
        return float("nan"), 0.0, 0, epochs
    nperseg = max(int(epoch_sec * fs), int(2 * fs))
    noverlap = int(0.5 * nperseg)
    p = bandpower_welch(x, fs, delta_band[0], delta_band[1], nperseg=nperseg, noverlap=noverlap)
    total_sec = float(sum((e - s) for s, e in epochs["NREM"]))
    return p, total_sec, len(epochs["NREM"]), epochs

def safe_median(x):
    return float(np.median(x)) if len(x) else float("nan")

def safe_mean(x):
    return float(np.mean(x)) if len(x) else float("nan")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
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
    ap.add_argument("--delta-low", type=float, default=0.5)
    ap.add_argument("--delta-high", type=float, default=4.0)
    args = ap.parse_args()

    ensure_dir(args.outdir)
    stage_map = StageMap(parse_list_arg(args.nrem_codes),
                         parse_list_arg(args.rem_codes),
                         parse_list_arg(args.wake_codes))

    # robust read
    try:
        meta = pd.read_csv(args.meta)
    except UnicodeDecodeError:
        meta = pd.read_csv(args.meta, encoding="utf-8-sig")

    rows = []
    for _, r in meta.iterrows():
        animal = str(r["AnimalID"]); group = str(r["Group"]); sess  = str(r["SessionType"])
        edf   = str(r["EDF"]); hyp   = str(r["Hypnogram"])

        if not os.path.exists(edf):
            print(f"[WARN] EDF not found: {edf}", file=sys.stderr); continue
        if not os.path.exists(hyp):
            print(f"[WARN] Hypnogram not found: {hyp}", file=sys.stderr); continue

        try:
            delta_p, nrem_sec, n_segments, epochs = nrem_delta_mean_power(
                edf, hyp, stage_map, args.stage_col, args.onset_col, args.dur_col,
                eeg_channel=args.eeg_channel, sfreq_override=args.sfreq,
                epoch_sec=args.epoch_sec, delta_band=(args.delta_low, args.delta_high)
            )
        except Exception as e:
            print(f"[ERROR] {animal} failed power calc: {e}", file=sys.stderr)
            delta_p, nrem_sec, n_segments, epochs = float("nan"), 0.0, 0, {"NREM":[], "Wake":[], "REM":[]}

        # total recording duration
        total_sec_est = None
        if "TotalDur_sec" in meta.columns:
            try: total_sec_est = float(r["TotalDur_sec"])
            except Exception: total_sec_est = None
        if total_sec_est is None or total_sec_est <= 0:
            hdf = load_hypnogram(hyp, args.stage_col, args.onset_col, args.dur_col)
            total_sec_est = float(hdf[args.onset_col].iloc[-1] + hdf[args.dur_col].iloc[-1])

        # bouts for 3 stages
        nrem_bouts = compute_bouts(epochs["NREM"])
        rem_bouts = compute_bouts(epochs["REM"])
        wake_bouts = compute_bouts(epochs["Wake"])

        # awakenings
        awak_per_h = count_awakenings_per_hour(epochs["NREM"], epochs["Wake"], total_sec_est)

        # totals (merge_intervals ensures no double counting)
        def total_time(eps):
            from math import fsum
            merged = merge_intervals(eps)
            return float(fsum((e - s) for s, e in merged))

        rem_time_sec = total_time(epochs["REM"])
        wake_time_sec = total_time(epochs["Wake"])

        rows.append({
            "AnimalID": animal, "Group": group, "SessionType": sess,
            "NREM_delta_power": delta_p,
            "Awakenings_per_hour": awak_per_h,
            # NREM
            "NREM_time_sec": nrem_sec, "NREM_bout_count": len(nrem_bouts),
            "NREM_bout_median_sec": safe_median(nrem_bouts),
            "NREM_bout_mean_sec": safe_mean(nrem_bouts),
            # REM
            "REM_time_sec": rem_time_sec, "REM_bout_count": len(rem_bouts),
            "REM_bout_median_sec": safe_median(rem_bouts),
            "REM_bout_mean_sec": safe_mean(rem_bouts),
            # Wake
            "Wake_time_sec": wake_time_sec, "Wake_bout_count": len(wake_bouts),
            "Wake_bout_median_sec": safe_median(wake_bouts),
            "Wake_bout_mean_sec": safe_mean(wake_bouts),
            "TotalDur_sec": total_sec_est,
            "N_segments_used": n_segments
        })

    out = pd.DataFrame(rows)
    out_path = os.path.join(args.outdir, "summary_metrics.csv")
    out.to_csv(out_path, index=False)
    print(f"[OK] Saved metrics -> {out_path}")

    # optional quick plots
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
        plt.ylabel(ylabel); plt.title(ylabel)
        plt.tight_layout()
        plt.savefig(os.path.join(args.outdir, f"scatter_{ycol}.png"), dpi=200)
        plt.close()

    for col in ["NREM_bout_median_sec","REM_bout_median_sec","Wake_bout_median_sec",
                "NREM_bout_mean_sec","REM_bout_mean_sec","Wake_bout_mean_sec"]:
        save_scatter(col, col)

if __name__ == "__main__":
    main()
