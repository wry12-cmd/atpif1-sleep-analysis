"""Summarize precomputed mouse EEG spectra for the stage-specific Figure 5 panels."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.stats import ttest_ind

STAGES = ("Wake", "NREM", "REM")
GROUPS = ("KO", "TAU")
DELTA_WINDOWS = (
    ("Delta", 0.5, 4.0, False),
    ("Delta1", 0.75, 1.75, True),
    ("Delta2", 2.5, 3.5, True),
)


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def integrated_theta_power(grid, power):
    """Integrate the PSD from 4 to 8 Hz, interpolating the endpoints if needed."""
    inside = (grid > 4) & (grid < 8)
    theta_grid = np.concatenate(([4.0], grid[inside], [8.0]))
    theta_psd = np.interp(theta_grid, grid, power)
    return trapezoid(theta_psd, x=theta_grid)


def collect_spectra(records):
    spectra = defaultdict(dict)
    grids = {}
    for record in records:
        group = record["group"]
        if group not in GROUPS:
            raise ValueError(f"Expected a group in {GROUPS}, got {group!r}")
        channel = record["channel"]
        frequency = np.asarray(record["frequency"], dtype=float)
        keep = (frequency >= 0.5) & (frequency <= 40)
        grid = frequency[keep]
        if grid.size < 2 or grid[0] > 4 or grid[-1] < 8 or np.any(np.diff(grid) <= 0):
            raise ValueError(f"Frequency grid must increase and span 4–8 Hz for {channel}")
        if not np.array_equal(grids.setdefault(channel, grid), grid):
            raise ValueError(f"Inconsistent frequency grid for {channel}")

        for stage in STAGES:
            power = np.asarray(record["psd"][stage], dtype=float)[keep]
            theta_power = integrated_theta_power(grid, power)
            if not np.isfinite(power).all() or not np.isfinite(theta_power) or theta_power <= 0:
                raise ValueError(f"Invalid PSD for {record['animal']}, {channel}, {stage}")
            by_animal = spectra[channel, stage, group]
            if record["animal"] in by_animal:
                raise ValueError(f"Duplicate spectrum for {record['animal']}, {channel}, {stage}")
            by_animal[record["animal"]] = power / theta_power
    return grids, spectra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spectra", type=Path)
    parser.add_argument("outdir", type=Path)
    args = parser.parse_args()
    records = json.loads(args.spectra.read_text(encoding="utf-8-sig"))
    if not records:
        raise ValueError("Input contains no spectra")
    grids, spectra = collect_spectra(records)
    curves, individuals, tests = [], [], []

    for channel, grid in sorted(grids.items()):
        for stage in STAGES:
            groups = {}
            for group in GROUPS:
                animals = spectra[channel, stage, group]
                if len(animals) < 2:
                    raise ValueError(f"Need at least two animals in {group}, {channel}, {stage}")
                matrix = np.stack(list(animals.values()))
                groups[group] = matrix
                n = len(matrix)
                mean = matrix.mean(axis=0)
                sem = matrix.std(axis=0, ddof=1) / np.sqrt(n)
                scale = integrated_theta_power(grid, mean)
                curves.extend(
                    (channel, stage, group, hz, m, s, n, scale)
                    for hz, m, s in zip(grid, mean / scale, sem / scale)
                )

            for band, lo, hi, inclusive_upper in DELTA_WINDOWS:
                upper = grid <= hi if inclusive_upper else grid < hi
                bins = (grid >= lo) & upper
                if not np.any(bins):
                    raise ValueError(f"No bins for {band} on {channel}")
                values = {group: groups[group][:, bins].mean(axis=1) for group in GROUPS}
                for group in GROUPS:
                    animals = spectra[channel, stage, group]
                    individuals.extend(
                        (channel, stage, band, group, animal, value)
                        for animal, value in zip(animals, values[group])
                    )
                control, taurine = values["KO"], values["TAU"]
                test = ttest_ind(taurine, control, equal_var=False, alternative="two-sided")
                tests.append((channel, stage, band, len(control), len(taurine),
                              control.mean(), taurine.mean(), test.statistic, test.pvalue))

    args.outdir.mkdir(parents=True, exist_ok=True)
    write_csv(args.outdir / "group_spectra.csv",
              "channel stage group frequency_hz mean sem n display_divisor".split(), curves)
    write_csv(args.outdir / "individual_delta.csv",
              "channel stage band group animal mean_normalized_psd".split(), individuals)
    write_csv(args.outdir / "delta_tests.csv",
              "channel stage band n_ko n_tau mean_ko mean_tau t p_raw".split(), tests)


if __name__ == "__main__":
    main()
