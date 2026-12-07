# Results: six HIL NAS runs (December 2026)

| Run | Design | Differs from baseline1 in |
|---|---|---|
| baseline1 | joint board + architecture search, TPE (MOTPE), L = 1 s, S = 1 s, skip_training on | (reference) |
| separate | three independent TPE studies, 50 trials per board (Pi segment re-run as `separate_Pi`) | hw_selection |
| random | joint, Random sampler | sampler |
| NoSkip | joint, TPE, skip_training off | skip_training |
| half_L | joint, TPE, L = 0.5 s, S = 1 s | window length |

Each run has 150 hardware evaluations on RP2040, ESP32-S3 and Raspberry Pi 4.

## [`runs/`](runs)

One folder per run, as written by the host and the HIL worker:

| File | What |
|---|---|
| `report.csv` | one row per trial: host columns (architecture, training, F1, objectives) and hardware columns (status, RAM, latency, energy) |
| `optuna_history.json` | every proposal's parameters and the values told to Optuna |
| `config.txt` | the run's resolved settings; `dataset_drive_path` and `output_root` are replaced by `<drive>/...` (stated in its header) |

`separate/` holds trials 1-150 of the original separate run. Its Pi segment (101-150) failed on a
network outage, and the comparison uses `separate_Pi/` (trials 1-50) for the Pi instead. The host and
worker logs are not published (they contain machine paths and addresses); their relevant content is in
`nas_comparison/summary_tables.md`.

## [`nas_comparison/`](nas_comparison)

- [`summary.md`](nas_comparison/summary.md): the comparison, including a "what we can and cannot
  claim" section:
  - Q1 joint vs separate;
  - Q2 TPE vs Random;
  - Q3 skip_training;
  - Q4 window length.
- [`summary_tables.md`](nas_comparison/summary_tables.md): every generated table.
- [`trials.csv`](nas_comparison/trials.csv): one row per trial with a `run` column. It also has the
  energy each run wrote and the energy recomputed on two common bases:
  - A: datasheet power;
  - B: measured ESP32-S3 + datasheet.
- `q1_*` … `q4_*.png`: the figures. Each footer names its energy basis.

These files are copies of `analysis_scripts/nas_comparison/` in the worker submodule
([`hardware/crest`](../hardware/crest), tag `course-hil-2026-12`). The script that regenerates them,
`compare_runs.py`, is there too. Paths in `summary.md` (`analysis_scripts/...`) are relative to that
submodule. `~/hil3_results/` is the local backup of the run folders the script reads.

Energy caveat for every number here:
- ESP32-S3 active/listen power is measured (INA228).
- Sleep power (all boards), RP2040 power and Pi 4 power are datasheet values.
- Treat cross-board and absolute energies as model-dependent.
