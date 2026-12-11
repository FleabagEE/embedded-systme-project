# Results: HIL NAS runs (December 2026)

| Run folder | Design | Sampler | Seed | Measurement timeout | Differs from baseline1 in |
|---|---|---|---|---|---|
| baseline1 | joint board + architecture search, L = 1 s, S = 1 s, skip_training on | TPE (MOTPE) | 42 | 180 s | (reference) |
| separate | three independent studies, 50 trials per board | TPE (MOTPE) | 42 | 240 s | hw_selection |
| separate_Pi | separate's Pi segment, re-run (50 trials) | TPE (MOTPE) | 42 | 240 s | hw_selection |
| random | joint | Random | 42 | 240 s | sampler |
| NoSkip | joint, skip_training off | TPE (MOTPE) | 42 | 240 s | skip_training |
| half_L | joint, L = 0.5 s, S = 1 s | TPE (MOTPE) | 42 | 240 s | window length |
| baseline2 | joint, same settings as baseline1 | TPE (MOTPE) | 43 | 300 s | seed (a replicate) |
| NSGA2 | joint | NSGA-II (population 30) | 42 | 300 s | sampler |

Seven main runs contribute 150 trials each (1,050 compared). The 50 superseded Pi trials bring the archive to 1,100 slots. The table lists physical folders; the separate baseline below spans two folders.

## [`runs/`](runs)

One folder per run, as written by the host and the HIL worker:

| File | What |
|---|---|
| `report.csv` | one row per trial: host columns (architecture, training, F1, objectives) and hardware columns (status, RAM, latency, energy) |
| `optuna_history.json` | every proposal's parameters and the values told to Optuna |
| `config.txt` | the run's resolved settings; `dataset_drive_path` and `output_root` are replaced by `<drive>/...` (stated in its header) |

`separate/` holds trials 1-150 of the original separate run. A network outage affected its Pi segment (101–150): 46 rows record `connection_error`, and four completed. The comparison replaces all 50 with `separate_Pi/` trials 1–50. Together with `separate/` trials 1–100, these give 50 trials per board.

`NSGA2/` comes from the run folder's `rollback/`: after the run, an accidental "run all" of the
notebook's rollback cell cut the top-level copy back to 82 trials, and `rollback/` holds the complete
150-trial files (see [`runs/NSGA2/README.md`](runs/NSGA2/README.md)). NSGA2 also had one manual restart
from trial 82, which removed four failed trials; `nas_comparison/summary.md` section 0 has the details. The host and
worker logs are not published (they contain machine paths and addresses); their relevant content is in
`nas_comparison/summary_tables.md`.

## [`nas_comparison/`](nas_comparison)

- [`summary.md`](nas_comparison/summary.md): the comparison, including a "what we can and cannot
  claim" section:
  - Q1 joint vs separate;
  - Q2 TPE vs Random;
  - Q3 skip_training;
  - Q4 window length;
  - Q5 sampler, MOTPE vs NSGA-II.

  Q1 includes both joint seeds (baseline1 and baseline2).
- [`summary_tables.md`](nas_comparison/summary_tables.md): every generated table.
- [`trials.csv`](nas_comparison/trials.csv): one row per trial with a `run` column. It also has the
  energy each run wrote and the energy recomputed on two common bases:
  - A: datasheet power;
  - B: measured ESP32-S3 + datasheet.
- `q1_*` … `q5_*.png`: the figures. Each footer names its energy basis.

These files are copies of `analysis_scripts/nas_comparison/` in the worker submodule
([`hardware/crest`](../hardware/crest), commit `52ac715`). The wording of `summary.md` was edited in
this repository afterwards to describe the archive as seven main runs plus the superseded Pi segment,
and to state the skip-training saving exactly (438 epochs, about 10 % of NoSkip's total, instead of
about 440, 10–12 %); its data and tables are unchanged. The script that regenerates them,
`compare_runs.py`, is there too. Paths in `summary.md` (`analysis_scripts/...`) are relative to that
submodule. `~/hil3_results/` is the local backup of the run folders the script reads.

## [`e1_random_vs_trained/`](e1_random_vs_trained)

E1: does a random-weight (dummy) model measure the same as the trained one? Two figures; see its
[README](e1_random_vs_trained/README.md).

Energy caveat for every number here:
- ESP32-S3 active/listen power is measured (INA228).
- Sleep power (all boards), RP2040 power and Pi 4 power are datasheet values.
- Treat cross-board and absolute energies as model-dependent.
