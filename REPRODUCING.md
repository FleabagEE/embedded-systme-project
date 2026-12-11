# Reproducing the platform-aware NAS runs

A run has two halves that meet in one shared run folder (Google Drive in our runs):

- **Host (NAS):** Colab or local Python, using `nas/` in this repository. Proposes, trains and scores
  candidates. For each trial it publishes a dummy int8 model and a request.
- **Hardware (HIL worker):** a Linux machine with the boards attached. It measures each request on its
  board and writes the hardware columns of `report.csv`.

Either half can be restarted independently; the protocol (`nas/protocol.py`) is the contract between
them.

## Hardware (HIL worker)

### 1. What you need

- Linux (we used WSL2 Ubuntu on Windows; see [`hardware/wsl_usbipd.md`](hardware/wsl_usbipd.md)) with:
  - [Miniforge/conda](https://github.com/conda-forge/miniforge);
  - about 10 GB free for the Arduino cores and build cache;
  - the run folder mounted (we used Google Drive for desktop).
- Boards:
  - Arduino Nano RP2040 Connect and Seeed XIAO ESP32-S3 Sense on USB;
  - a Raspberry Pi 4 reachable by key-based SSH ([`hardware/pi4_setup.md`](hardware/pi4_setup.md)).
- Optional, for power calibration only: an INA228 breakout and USB breakouts
  ([`hardware/ina228_wiring.md`](hardware/ina228_wiring.md)).

### 2. Install the worker

```bash
git submodule update --init hardware/crest
cd hardware/crest
git submodule update --init                      # Chirale TensorFlowLite (RP2040 TFLM library)
make env-create && conda activate crest          # environment.yml
make install                                     # pip install -e . (no deps)
CREST_INSTALL_ESP32=1 make arduino-setup         # arduino-cli, mbed_nano + esp32 cores, TFLM; no sudo
CREST_NAS_REPO=<checkout of this repo with nas/> make test   # no boards needed; without it the
                                                             # worker/protocol tests are skipped
```

Then, once each:
- **RP2040 udev rules** (sudo, `post_install.sh` of the mbed core, see `hardware/wsl_usbipd.md`).
- **Pi:** create the two venvs and set up the SSH key (`hardware/pi4_setup.md`).
- **A 4-job arduino-cli wrapper** (`ARDUINO_CLI_BIN`) on memory-limited hosts.

### 3. Before each run

1. Attach both MCUs and confirm the ports:
   - `usbipd attach --wsl --busid <BUSID> --auto-attach` for each board (Windows, admin);
   - then `ls -l /dev/serial/by-id/` in WSL.
2. On the Pi, set the `performance` governor and check `vcgencmd get_throttled` is `0x0`.
3. Check that no other worker, bench or `arduino-cli` / `esptool` / `picotool` process is running.
   The worker also refuses to dispatch to a busy port.
4. Warm the MCU build cache (compile only): `python -m crest.hil_warm_cache --run-dir <run folder>`.

### 4. Start the worker

Start the worker once the host has written the run folder's `config.txt` (`measurement: HIL`).

```bash
cd hardware/crest && conda activate crest
export ARDUINO_CLI_BIN=<path to the 4-job arduino-cli wrapper>
python -m crest.hil_worker "<run folder>" \
  --protocol <checkout of this repo with nas/>/nas/protocol.py \
  --pi-host <pi-host> --pi-user <user>
```

- The protocol file must be the host's own `nas/protocol.py`. The worker loads the CSV schema, lock
  and commit rules from it at runtime, so the two halves cannot drift.
- RP2040 and ESP32-S3 are found by USB VID:PID. The Pi is reached over SSH.
- The worker keeps a per-run journal (`worker_journal.jsonl`, in its gitignored work directory) and logs
  to stderr. Keep both local; they contain host paths and the Pi's address.
- Stopping: Ctrl+C (or SIGTERM). The current bench process group is killed and the row stays
  `pending`, so the host's timeout decides. A restarted worker checks the current row and attempt before committing.
- No hardware: `--mock <mock.yaml>` replays scripted results
  (`analysis_scripts/hil_worker/results/mock_sample.yaml` from the worker repository root).

### 5. What the worker writes

The [HIL protocol](hardware/HIL_PROTOCOL.md) specifies the request identity, CSV schema, worker-owned fields, timeout and resume rules. The [hardware guide](hardware/README.md) gives the measurement definitions and board constants.

### 6. Settings of the published runs

Across the archived trials the worker used the following settings:

- measurement: 10 timed runs after 3 warm-up runs, median;
- Pi: 1 thread;
- ESP32-S3: measured active/listen power (`energy_source` = `measured` when S = L);
- RP2040 and Pi: datasheet power;
- the worker from the fork's `feat/hil-worker` branch. The worker logs do not record a commit, so the
  exact commit per run is not recorded. `half_L` (L = 0.5 s) ran after the 0.5 s log-mel windows and the
  S − L overlap energy model were merged (`259a468`); the tag `course-hil-2026-12` is that code plus the
  run analysis and a publishing cleanup (no worker code changes). The submodule now points at
  `52ac715`, which adds the baseline2 / NSGA2 analysis and the E1 figures (no worker code changes).

The comparison of the runs is in [`results/nas_comparison/summary.md`](results/nas_comparison/summary.md).

### Re-measuring the constants (optional)

| What | Tool (in `hardware/crest/`) |
|---|---|
| Log-mel window times, MCUs (and bit-exactness vs the host) | `analysis_scripts/rp2040_logmel/run_logmel_golden_board.py --board {rp2040,xiao_esp32s3} --seconds {0.5,1}` |
| Log-mel window times, Pi | `analysis_scripts/rpi4_latency_bench/run_pi_logmel_nas_timing.py` |
| Board power (INA228) | `analysis_scripts/energy/prepare_power_firmware.py`, `ina228_reader.py`, `record_power_measurement.py` |

## Host (NAS)

### 1. Start from the report checkout

Run the following from a shell with Git and Python 3.11. The published HIL hosts used Colab, Python 3.11.13, TensorFlow 2.15.1, Keras 2.15.0 and Optuna 4.5.0. The snapshots record the remaining package versions. The local CPU path supports setup, proxy tests and offline analysis. Full training used a GPU; the exact GPU model for each session is unverified.

```bash
git clone --branch final-report --recurse-submodules https://github.com/FleabagEE/embedded-systme-project.git
cd embedded-systme-project
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-training.txt
python run_nas.py check --config configs/nas.yaml
```

On Colab, open [run_nas.ipynb](run_nas.ipynb) with a GPU runtime. Fill in the experiment form, set `BRANCH` to the report branch and use a fresh checkout path and run name. Execute the form, Drive mount, checkout, environment setup and `nas("check")` cells in order. The setup cell provisions Python 3.11 and installs [requirements-colab.txt](requirements-colab.txt). Set the form from the chosen snapshot below. Form values and CLI defaults can differ.

### 2. Prepare UrbanSound8K

Download and extract [UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html). Point the host at the directory containing `metadata/UrbanSound8K.csv` and `audio/fold1/` through `audio/fold10/`. Keep the official fold assignments. Folds 1–8 supply three deterministic crops per clip, fold 9 supplies validation and fold 10 supplies test. Both evaluation folds use a single centre crop. The host mixes channels to mono, resamples to 16 kHz and symmetrically zero-pads short clips.

The front end uses a centred 512-point FFT, a 400-sample Hann window and a 160-sample hop. It takes the natural log of Slaney mel power floored at 1e−6 and normalises each band with its training mean and standard deviation plus 1e−8. L = 1 s gives 101 frames and L = 0.5 s gives 51. Cache identity covers the source inventory and front end. Each completed cache records its fingerprint and statistics in its manifest.

On Colab set `dataset_drive_path` and `output_root`, then run `nas("prepare")` once per required window and mel resolution setting. A compatible cache in the persistent store can be staged directly by `nas("run")`. An explicit `feature_cache_dir` selects the persistent store. Locally, after creating the settings file in step 3, the CLI accepts:

```bash
python run_nas.py prepare --config settings.yaml --dataset /path/to/UrbanSound8K
```

To transfer a completed feature cache, pass the directory containing its manifest to `package`:

```bash
python run_nas.py package --cache-dir /path/to/completed-cache --output portable-archives
```

Place the generated ZIP with its original name in the persistent feature store. The host checks the source inventory, fingerprint and file hashes before staging the arrays. Changing L changes crops, input shape and calibration. Changing only S allows the same features and compatible training artifacts to be reused.

### 3. Select the experiment and start the host

[configs/nas.yaml](configs/nas.yaml) supplies current defaults. For a published experiment use the **settings** mapping inside the corresponding [run snapshot](results/README.md). Passing the complete snapshot to the CLI includes provenance keys that the config loader rejects. This example creates a fresh settings file for the joint reference run. Set the dataset and output paths for your own mount.

```bash
python - <<'PY'
from pathlib import Path
import yaml
cfg = yaml.safe_load(Path("results/runs/baseline1/config.txt").read_text())["settings"]
cfg["environment"].update(run_name="reproduce_baseline1",
    dataset_drive_path="/content/drive/MyDrive/UrbanSound8K",
    output_root="/content/drive/MyDrive/NAS-reproductions")
Path("settings.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
python run_nas.py resolve --config settings.yaml
python run_nas.py check --config settings.yaml
# After mounting storage and arranging the HIL worker:
python run_nas.py run --config settings.yaml
```

For a local proxy run, change `environment.host` to `local`, set `local_dataset_path` and select `measurement: proxy`. Local runs write to `communications/<run_name>/`. The proxy estimates RAM, latency and energy and can exercise the host without boards. In Colab the equivalent search cell is `nas("run")`. For physical measurements use `measurement: HIL` and start the worker described above against the same run directory.

| Report question | Snapshot folders and settings |
|---|---|
| Q1, joint vs fixed board | `baseline1` and `baseline2` use joint MOTPE, sampler seeds 42 and 43, and 30 start-up trials. `separate` schedules 50 slots per board with 10 start-up trials per study. A network outage interrupted the original Pi segment. The archived comparison uses the first 100 slots of `separate` and all 50 replacement slots from `separate_Pi` (joint mode with only Pi4 available). |
| Q2 and Q5, samplers | Compare `baseline1`, `random` and `NSGA2` at seed 42. The recorded NSGA-II population was 30. |
| Q3, training cost | Compare `baseline1` with `NoSkip`, which disables `skip_training`. |
| Q4, audio window | Compare `baseline1` with `half_L`, which uses L = 0.5 s. Both use S = 1 s. |

Each of the seven main runs contributes 150 slots. Q1–Q5 exclude the original 50 Pi slots, giving 1,050 compared out of 1,100 recorded. Use each snapshot for the exact platform order, timeouts, host revision and cache fingerprints. The runs searched 64 and 128 mel bins and three stages, each choosing one or two blocks, an operator, kernel and width. Joint search also samples the board. Every scored feasible trial maximises validation INT8 macro-F1 and minimises energy per decision. Confirmed RAM or deadline violations receive F1 zero and the policy's energy penalty. The optional energy cap was unset. Infrastructure failures consume a slot with Optuna state FAIL.

The host publishes the dummy INT8 model, row and request JSON in the shared run directory. The worker measures the selected board and writes its fields to the same attempt in `report.csv`. Training can overlap measurement. With skipping enabled the host checks before training and at epoch boundaries. A completed training result can be reused for the same architecture and training inputs across boards. The published runs kept their training caches separate. Training used seed 42 and Adam with batch size 128 and learning rate 0.001. Early stopping monitored validation accuracy with patience 10 and a maximum of 55 epochs. Training restores the best weights before INT8 export. Both exports use the same 200 representative training rows for that cache. The test metrics are descriptive. [Host–worker protocol](hardware/HIL_PROTOCOL.md)

For an interrupted experiment, use `resume: true`, the same settings and the same run directory with a single active host. Reconnect Drive, repeat setup and run the search cell again. Completed outcomes replay into Optuna. An unfinished trial reuses its proposal with a new measurement attempt. Future proposals may differ after a restart. The published NSGA2 backup and the manual restart are described in [its archive note](results/runs/NSGA2/README.md).

For a controlled sampler comparison, use distinct run names for MOTPE, Random and NSGA-II. Keep platform order, budget, training seed, sampler seed, measurement mode and cache policy fixed. Set `population_size` for NSGA-II or `n_startup_trials` for MOTPE from the corresponding snapshot. Only the joint sampler proposes a board. Separate studies divide the total slot budget across boards in configuration order.

The Colab form accepts JSON lists in board order and `null` to inherit per-board settings. The host accepts L from 0.032 to 4 seconds in whole 16 kHz samples, and S from 1/16000 to 60 seconds. Actual HIL window support depends on the worker’s timing tables. Use a fresh run name when changing application or search settings. For intentional cross-run training reuse set the same `environment.training_cache_dir` and enable `training_cache`; match starting cache contents when comparing training cost.

### 4. Check the installation without training

From the repository root, the following smoke test validates configuration, instantiates the sampler and checks allocation, constraint handling and replay without boards or a fit:

```bash
python run_nas.py check --config configs/nas.yaml
python -m unittest validation.test_nas.Contract.test_allocation \
  validation.test_nas.Contract.test_ram_evidence_and_penalty \
  validation.test_nas.Contract.test_nsga2_population_and_replay
```

For an end-to-end **software** smoke test, use the two local proxy configurations. Run the fixture command once with its output path absent. Both configurations point at the same synthetic audio. Run from the repository root with the host dependencies installed:

```bash
python run_nas.py fixture --config configs/smoke.yaml
python run_nas.py prepare --config configs/smoke.yaml
python run_nas.py run --config configs/smoke.yaml
python run_nas.py run --config configs/smoke_separate.yaml
python run_nas.py analyze --runs communications/smoke_nas communications/smoke_nas_separate --output reproduction/smoke
```

During migration, two four-slot proxy fixtures each produced two feasible candidates and four actual training epochs. The joint fixture skipped two fits and the separate fixture reused two trained artifacts. These historical fixtures exercised Keras training, conversion, INT8 inference and replay before the earlier fixed-model sweep and training registry were retired. The two configurations differed in sampler and skip policy. Their counts verify host behavior and are separate from the final HIL results. The development acceptance run recorded 13 passing tests at that revision. The [current validation suite](validation/test_nas.py) also covers schema order, late measurements, restart recovery, operator shapes and cache integrity.

### 5. Reproduce results from recorded measurements

A live run stores `config.txt`, `report.csv`, `optuna_history.json`, `nas.log`, per-trial request JSON, dummy models and, after successful training or reuse, trained INT8 models. The public run folders contain the configuration, CSV and Optuna history. Model binaries, host logs and worker journals are outside the public archive. Offline analysis needs neither the original audio nor a GPU.

For a single run, this command generates a Pareto table, search-efficiency curves, board allocation figures and an experiment summary under a new output directory:

```bash
python run_nas.py analyze --runs results/runs/baseline1 --output reproduction/baseline1
```

The host analysis uses recorded objective energies and normalised hypervolume. For the **report figures**, the comparison script instead recomputes energy from recorded inference time on basis A (datasheet power) or B (measured ESP32-S3 active/listen power). It integrates the feasible front against F1 = 0 and 7,500 mJ without normalisation. Allocation counts every slot. The following example uses its plotting functions with the published comparison CSV to reproduce the Q1 allocation and front and calculate the final basis-B hypervolume for every main run:

```bash
python - <<'PY'
import csv, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, "hardware/crest/analysis_scripts/nas_comparison")
import compare_runs as c
groups = defaultdict(list)
with open("results/nas_comparison/trials.csv", newline="") as f:
    for r in csv.DictReader(f):
        if r["design"] != "excluded":
            r["eval_index"] = int(r["eval_index"])
            groups[r["design"]].append(r)
c.HERE = Path("reproduction/comparison")
c.HERE.mkdir(parents=True, exist_ok=True)
for design, rows in groups.items():
    print(design, len(rows), round(c.hypervolume(c.points(rows, "B"))))
series = [(key, groups[key]) for key in ("joint", "joint_seed43", "separate")]
c.choice_plot("q1_board_choice.png", "Cumulative trials per board", series)
c.fronts_plot("q1_fronts.png", "Joint and separate search", groups["joint"],
              groups["separate"], "Joint seed 42", "Separate", "B",
              extra=[(groups["joint_seed43"], c.AQUA, "Joint seed 43")])
after_start = lambda rows: sum(r["v3_outcome"] == "infeasible" for r in rows if r["eval_index"] > 30)
for key in ("joint", "random", "nsga2"):
    print(key, "infeasible in slots 31–150:", after_start(groups[key]))
for key in ("joint", "noskip"):
    rows = groups[key]
    print(key, "epochs (total, non-valid):", sum(int(r["epochs"] or 0) for r in rows),
          sum(int(r["epochs"] or 0) for r in rows if r["valid_candidate"] != "1"))
PY
```

[Published tables](results/nas_comparison/summary_tables.md) include per-board counts, cumulative hypervolume, training epochs and timing. The original figure/table generator is `python hardware/crest/analysis_scripts/nas_comparison/compare_runs.py`. Run it in a **disposable checkout** because it writes beside the script. Its full entry point expects the original backups in `~/hil3_results/`, including `separate_final/`, `NSGA2/rollback/` and each host's `nas.log`. It also expects a copy of the historical host protocol under `hardware/crest/analysis_scripts/hil_worker/results/crest_integration_6cba574/nas/protocol.py`; the corresponding host source can be read with `git show 6cba574:nas/protocol.py`. Detailed fault attribution uses worker journals. A fresh clone alone cannot regenerate those private log-derived tables. Reading the stored measurements or replaying a scripted worker response tests reporting and protocol behaviour. Fresh physical latency and RAM verdicts require the boards.

For Section 6.1, the worker repository contains the historical E1 measurements used by both plotting scripts. From the report checkout:

```bash
mkdir -p reproduction/e1
python hardware/crest/analysis_scripts/e1_random_vs_trained/make_e1_figure.py --out reproduction/e1/random_vs_trained.png
python hardware/crest/analysis_scripts/e1_random_vs_trained/make_e1_difference.py --out reproduction/e1/difference.png
```

For Section 6.6, `python docs/figures/mel_64_vs_128.py` reads the public comparison CSV and writes the mel-resolution figure in place. Use a disposable checkout and install pandas in addition to the host dependencies.

The archived active host times were 4.91 h for baseline1 and 11.38 h for NoSkip. GPU session speeds varied from 1.9 to 7.4 seconds per epoch. These times include different proposals, so they do not isolate skip-training speedup. The reported comparison uses epoch counts, with separate accounting for non-valid trials.


For host analysis of multiple compatible run directories, pass them together after `--runs`; use `--budget N` for an equal finalized prefix or `--comparison exploratory` to disclose differing settings. `--analysis-mode global` pools compatible runs for deployment selection. The CLI writes `experiment_summary.csv`, `progress.csv`, `pareto.csv`, `trial_outcomes.csv`, `selected_models.csv` and allocation, training and feasibility plots. The default efficiency axis counts finalized slots, including FAIL. Use `--x-axis training_hours` for recorded training effort. The optional `--e1` and `--e4` inputs require matched external measurements. Use `python run_nas.py --help` for the full CLI.
