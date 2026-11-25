"""Regenerate every figure of the paper from the versioned CSV files, in one command.

    python -m scripts.reproduce_figures                    # draw all figures (PDF and PNG)
    python -m scripts.reproduce_figures --list-experiments # print the experiment order, run nothing

It runs the existing plotting scripts unchanged (scripts/plot_a_of_p.py, scripts/plot_r_of_p.py,
scripts/plot_appendix.py). Nothing is simulated: the figures are drawn only from files in
results/. Every figure is written to results/figures/ as a PDF (paper) and a PNG (slides); the
PNG is added here by saving a copy next to each PDF, so the plotting scripts stay untouched.
At the end it prints a table: figure -> script -> input CSV -> SHA-256 of the CSV.

Before drawing, it stops if any .py file in scripts/ or src/ is untracked or modified, like the
experiment scripts do, so the commit written into each figure is the code that drew it.

--list-experiments prints, without running anything, the scripts that produce the versioned
result files, in the order they were run (date of the recorded commit), with the commit stored
by the run, the commit that added the output to git, and the run time read from the run JSON,
from the log in results/, or from the times recorded by the author (RECORDED_SECONDS).
Run from the repository root.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                                    # no window: write files only
import matplotlib.figure
import matplotlib.pyplot as plt
import pandas as pd

RES = Path("results")
FIG_DIR = RES / "figures"
PNG_DPI = 200                                            # same resolution as plot_a_of_p.py
CODE_DIRS = ("scripts", "src")                           # code that must be committed before drawing

# figure name -> (plotting script, input CSV files)
FIGURES = {
    "a_of_p": ("scripts/plot_a_of_p.py", ["a_of_p_seeds.csv"]),
    "r_of_p": ("scripts/plot_r_of_p.py", ["r_of_p_seeds.csv", "a_of_p_seeds.csv", "adv_constraints_ideal_val.csv"]),
    "asr_vs_eps": ("scripts/plot_appendix.py", ["r_of_p_seeds.csv"]),
    "asr_by_family": ("scripts/plot_appendix.py", ["r_of_p_seeds.csv"]),
    "classical_control": ("scripts/plot_appendix.py",
                          ["classical_control.csv", "wilson_intervals.csv", "classical_control_matched_fpr.csv"]),
    "cairo": ("scripts/plot_appendix.py",
              ["cairo_sensitivity_seeds.csv", "r_of_p_seeds.csv", "adaptive_restarts.csv"]),
    "zne_only": ("scripts/plot_appendix.py",
                 ["r_of_p_seeds.csv", "a_of_p_seeds.csv", "adv_constraints_ideal_val.csv"]),
}

# Experiment scripts and the versioned files they write (paths relative to the repository root).
# Files under models/ are setup steps that later scripts read. Notebooks are listed as such.
EXPERIMENTS = [
    ("notebooks/02_barras_error.ipynb", ["results/baseline_seeds_val.csv", "results/ablation_ttl_seeds_val.csv"]),
    ("notebooks/03_test.ipynb", ["results/test_seeds.csv", "results/test_family_seeds.csv"]),
    ("scripts/reduced_baselines.py", ["results/reduced_baselines_val_seeds.csv", "results/reduced_selection.json"]),
    ("scripts/train_final_models.py", ["models/logreg_seed42.json", "models/rf_seed42.json"]),
    ("scripts/build_vqc_input.py", ["models/vqc_input.json"]),
    ("scripts/run_vqc_val.py", ["results/vqc_val_seeds.csv", "results/vqc_baselines_same_rows_val_seeds.csv",
                                "results/vqc_L_selection.json"]),
    ("scripts/run_vqc_test.py", ["results/vqc_test_seeds.csv", "results/vqc_test_family_seeds.csv"]),
    ("scripts/shot_noise_ideal.py", ["results/shot_noise_ideal_val.csv"]),
    ("scripts/build_eval_split.py", ["models/vqc_eval_split.json"]),
    ("scripts/eps_diagnostic.py", ["results/eps_diagnostic_val.csv", "results/eps_grid.json"]),
    ("scripts/check_adversarial.py", ["results/adv_constraints_ideal_val.csv"]),
    ("scripts/run_a_of_p.py", ["results/a_of_p_seeds.csv", "results/a_of_p_run.json"]),
    ("scripts/run_r_of_p.py", ["results/r_of_p_seeds.csv", "results/r_of_p_run.json"]),
    ("scripts/classical_control.py", ["results/classical_control.csv", "results/classical_control.json"]),
    ("scripts/rf_feasible_breakdown.py", ["results/rf_feasible_breakdown.csv", "results/rf_feasible_breakdown.json"]),
    ("scripts/run_test_final.py", ["results/test_final_seeds.csv", "results/test_final_classical.csv",
                                   "results/test_final_run.json"]),
    ("scripts/wilson_intervals.py", ["results/wilson_intervals.csv"]),
    ("scripts/global_depolarizing_reference.py", ["results/global_depol_reference.csv",
                                                  "results/global_depol_reference.json"]),
    ("scripts/run_cairo_sensitivity.py", ["results/cairo_sensitivity_seeds.csv", "results/cairo_sensitivity_run.json"]),
    ("scripts/cairo_readout_diagnostic.py", ["results/cairo_readout_diagnostic.csv"]),
    ("scripts/rf_full_train_breakdown.py", ["results/rf_full_train_breakdown.csv",
                                            "results/rf_full_train_breakdown.json"]),
    ("scripts/run_adaptive_attack.py", ["results/adaptive_attack.csv", "results/adaptive_attack_run.json"]),
    ("scripts/run_adaptive_restarts.py", ["results/adaptive_restarts.csv", "results/adaptive_restarts_run.json"]),
    ("scripts/classical_control_matched_fpr.py", ["results/classical_control_matched_fpr.csv",
                                                  "results/classical_control_matched_fpr_run.json"]),
    ("scripts/logreg_margin_check.py", ["results/logreg_margin_check_log.txt"]),
    ("scripts/effective_sample_size.py", ["results/effective_sample_size.csv"]),
]
# Run times recorded by the author for runs whose JSON and log do not store one (seconds)
RECORDED_SECONDS = {"scripts/reduced_baselines.py": 996, "scripts/run_vqc_val.py": 540,
                    "scripts/classical_control.py": 151, "scripts/rf_feasible_breakdown.py": 91}
# log file of a script when its name differs from the script name
LOG_NAME = {"scripts/global_depolarizing_reference.py": "global_depol_reference_log.txt",
            "scripts/run_adaptive_attack.py": "adaptive_attack_log.txt",
            "scripts/run_adaptive_restarts.py": "adaptive_restarts_log.txt",
            "scripts/run_cairo_sensitivity.py": "cairo_sensitivity_log.txt",
            "scripts/run_test_final.py": "test_final_log.txt",
            "scripts/run_a_of_p.py": "a_of_p_log.txt",
            "scripts/run_r_of_p.py": "r_of_p_log.txt"}


def sha256(path):
    # sha256: hex digest of a file, read in 1 MB blocks
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(*args):
    # git: output of a git command, empty string if it fails
    r = subprocess.run(["git", *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def add_png_copies():
    # add_png_copies: every Figure.savefig to a .pdf also writes a .png with the same name
    original = matplotlib.figure.Figure.savefig

    def savefig(fig, fname, *args, **kwargs):
        # savefig: original call, then a PNG copy when the target is a PDF path
        original(fig, fname, *args, **kwargs)
        p = Path(str(fname))
        if p.suffix.lower() == ".pdf":
            kw = {k: v for k, v in kwargs.items() if k in ("bbox_inches", "pad_inches")}
            original(fig, p.with_suffix(".png"), dpi=PNG_DPI, **kw)

    matplotlib.figure.Figure.savefig = savefig


def run_main(module, argv):
    # run_main: call module.main() with a given sys.argv and default matplotlib settings
    old = sys.argv
    sys.argv = argv
    plt.rcdefaults()
    try:
        module.main()
    finally:
        sys.argv = old
        plt.close("all")


def check_code_committed():
    # check_code_committed: stop if any .py file in scripts/ or src/ is untracked or differs from
    # HEAD, so that the commit stored in the figures is the code that drew them
    r = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", *CODE_DIRS],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"[0a] git status failed: {r.stderr.strip()}")
    bad = [line for line in r.stdout.splitlines() if line.rstrip().endswith(".py")]
    if bad:
        raise SystemExit("[0a] uncommitted .py files in scripts/ or src/; commit them before drawing:\n"
                         + "\n".join(bad))
    print(f"[0a] commit {git('rev-parse', '--short', 'HEAD')}, scripts/ and src/ committed")


def draw_all():
    # draw_all: run the three plotting scripts, check that every PDF and PNG exists, print the table
    check_code_committed()
    from scripts import plot_a_of_p, plot_appendix, plot_r_of_p
    add_png_copies()
    run_main(plot_a_of_p, ["plot_a_of_p"])
    run_main(plot_r_of_p, ["plot_r_of_p"])
    run_main(plot_appendix, ["plot_appendix"])
    missing = [str(FIG_DIR / f"{n}{ext}") for n in FIGURES for ext in (".pdf", ".png")
               if not (FIG_DIR / f"{n}{ext}").exists()]
    if missing:
        raise SystemExit(f"Missing figure files: {missing}")
    rows = [(f"{n}.pdf/.png", script, csv, sha256(RES / csv)) for n, (script, csvs) in FIGURES.items()
            for csv in csvs]
    t = pd.DataFrame(rows, columns=["figure", "script", "input CSV (results/)", "SHA-256"])
    print(f"\nAll figures written to {FIG_DIR}/ (commit {git('rev-parse', '--short', 'HEAD') or 'unknown'})\n")
    print(t.to_string(index=False))


def recorded_commit(path):
    # recorded_commit: commit stored by the run itself (JSON "commit" key or CSV "commit" column)
    p = Path(path)
    if not p.exists():
        return ""
    if p.suffix == ".json":
        d = json.load(open(p))
        if not isinstance(d, dict):
            return ""
        nested = d.get("git", {})                       # train_final_models.py stores {"git": {"commit"}}
        return str(d.get("commit", "") or (nested.get("commit", "") if isinstance(nested, dict) else ""))
    if p.suffix == ".csv":
        head = pd.read_csv(p, nrows=0).columns
        if "commit" in head:
            c = pd.read_csv(p, usecols=["commit"], dtype=str)["commit"].dropna().unique()
            return ",".join(c)
    return ""


def log_path(script):
    # log_path: results/<name>_log.txt of a script
    return RES / LOG_NAME.get(script, Path(script).stem + "_log.txt")


def log_commit(script):
    # log_commit: commit printed by the run in its log ("[0a] commit <hash>"), empty if none
    log = log_path(script)
    if log.exists():
        m = re.search(r"\[0a\] commit ([0-9a-f]{7,})", log.read_text(encoding="utf-8", errors="replace"))
        if m:
            return m.group(1)
    return ""


def run_seconds(script, outputs):
    # run_seconds: run time from the run JSON (elapsed_s or runtime_s) or from the last
    # "<number> s" on the last lines of the log; None if neither records it
    for out in outputs:
        p = Path(out)
        if p.suffix == ".json" and p.exists():
            d = json.load(open(p))
            for k in ("elapsed_s", "runtime_s"):
                if isinstance(d, dict) and k in d:
                    return float(d[k])
    log = log_path(script)
    if log.exists():
        for line in reversed(log.read_text(encoding="utf-8", errors="replace").splitlines()[-5:]):
            m = re.findall(r"(\d+(?:\.\d+)?) ?s\b", line)
            if m and ("total" in line.lower() or ";" in line):
                return float(m[-1])
    return RECORDED_SECONDS.get(script)


def fmt_time(s):
    # fmt_time: approximate run time in seconds, minutes or hours
    if s is None:
        return "not recorded"
    if s < 90:
        return f"~{s:.0f} s"
    if s < 5400:
        return f"~{s / 60:.0f} min"
    return f"~{s / 3600:.1f} h"


def list_experiments():
    # list_experiments: one row per experiment script, ordered by the date of its commit; runs nothing
    rows = []
    for script, outputs in EXPERIMENTS:
        rec = next((c for c in (recorded_commit(o) for o in outputs) if c), "") or log_commit(script)
        rec = ",".join(c[:7] for c in rec.split(",")) if rec else ""   # short hashes
        tracked = [o for o in outputs if git("ls-files", o)]
        added = git("log", "--diff-filter=A", "--format=%h", "--", *tracked).splitlines() if tracked else []
        added = added[-1] if added else ""
        ref = rec.split(",")[0] or added
        date = git("show", "-s", "--format=%ci", ref) if ref else ""
        rows.append(dict(date=date[:16], script=script, run_commit=rec or "-", added_in=added or "not versioned",
                         time=fmt_time(run_seconds(script, outputs)),
                         outputs=", ".join(Path(o).name for o in outputs)))
    t = pd.DataFrame(rows)
    t["_k"] = t["date"].replace("", "9999")                 # outputs not yet versioned go last
    t = t.sort_values("_k", kind="stable").drop(columns="_k").reset_index(drop=True)
    t.index += 1
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    print("Experiment scripts in run order (run_commit: stored by the run; added_in: commit that added the output)\n")
    print(t.to_string())


def main():
    # main: draw all figures, or only list the experiments
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--list-experiments", action="store_true",
                   help="print the experiment scripts, commits and run times; run nothing")
    args = p.parse_args()
    if args.list_experiments:
        list_experiments()
    else:
        draw_all()


if __name__ == "__main__":
    main()
