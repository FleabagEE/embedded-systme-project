# Right Model, Right Board: Joint Model–Platform Selection for Acoustic Event Detection

**Project 5 (P05), ECE M202A, Fall 2026** · Ching-Yu Cheng and Ping-Hung Chen · Mentor: Joseph Zales

- **Website (final report):** <https://fleabagee.github.io/embedded-systme-project/>
- **Reproducing the results:** [REPRODUCING.md](REPRODUCING.md)
- **Who did what:** [CONTRIBUTIONS.md](CONTRIBUTIONS.md)
- **Slides:** [final presentation (Dec 10, 2026)](docs/slides/final-presentation.pdf) ·
  [midterm checkpoint (Nov 10, 2026)](docs/slides/midterm-checkpoint.pdf)

## What this project does

A hardware-in-the-loop neural architecture search for sound classification (UrbanSound8K) that chooses
the **architecture and the board together**: Arduino Nano RP2040 Connect, Seeed XIAO ESP32-S3 Sense or
Raspberry Pi 4. Every candidate is measured on the board it chose. Latency includes the on-board log-mel
front end; energy per decision combines measured time with per-board power (INA228-measured on the
ESP32-S3). It extends CREST (Zales et al., arXiv:2606.15004).

## Main findings (1,100 hardware evaluations, eight runs)

- With a 1 s window, no RP2040 model meets the 1 s deadline (the front end alone takes 475 ms); with a
  0.5 s window, two do, and ESP32-S3 median latency falls from 193 to 122 ms.
- Joint search spends 18–28 evaluations on the RP2040 (two seeds) vs a fixed 50 in per-board search.
- Constraint-aware MOTPE: 10 infeasible evaluations after start-up vs 44 for Random (one seed each).
- Stopping training for infeasible candidates saves about 10–12 % of training epochs.
- Random-weight and trained models match on the boards within 0.85 % (time) and 0.04 % (RAM).
- F1 gaps (up to 0.036) and hypervolume differences (about 1–2 %) between designs are within training noise and
  seed variation; we do not claim that one design finds better models.

Full results and caveats: [`results/nas_comparison/summary.md`](results/nas_comparison/summary.md).

## Implemented and tested

Joint and per-board search with MOTPE, Random and NSGA-II; skip-training; resume after host or worker
restarts; a three-board HIL worker; a bit-exact q31 log-mel front end on both MCUs; the energy model and
analysis. **Limitations:** mostly one seed per design; power measured on the ESP32-S3 only (sleep power
bounded, not measured); the final models were not re-measured with trained weights.

## Repository layout

| Path | Purpose | Entry point |
|---|---|---|
| [`nas/`](nas), `run_nas.py`, `run_nas.ipynb`, [`configs/`](configs) | Host: search, training, int8 export, protocol, analysis | `run_nas.ipynb` (Colab) or `python run_nas.py {check,prepare,run,analyze}` |
| [`hardware/`](hardware/README.md) | HIL worker, firmware, wiring and setup; worker code is the submodule `hardware/crest` | `python -m crest.hil_worker <run folder>` (see REPRODUCING.md) |
| [`results/`](results/README.md) | Run data for all eight runs, cross-run comparison, figures | `hardware/crest/analysis_scripts/nas_comparison/compare_runs.py` |
| `analysis_colab.ipynb` | Host-side offline analysis on Colab | |
| [`validation/`](validation) | Host unit tests and smoke fixtures | `python -m unittest -v validation.test_nas` |
| [`profiling/`](profiling), [`deployment/`](deployment), [`quantization/`](quantization) | Midterm-stage profiling and int8 validation of the 48 fixed models | |
| `docs/slides/`, `docs/figures/` | Presentation PDFs and sources; website figures | |
| `index.md` | Project website (GitHub Pages) | |
| `Hardware_Integration_Guide.md`, `HIL_write.md`, `IMPLEMENTATION_REPORT.md`, `Codex_NAS_Implementation.md` | Development notes: host–worker interface spec, implementation record | |

```bash
git clone --recurse-submodules https://github.com/FleabagEE/embedded-systme-project
```

Data: UrbanSound8K is not included (CC BY-NC 3.0); see REPRODUCING.md. Reused code: CREST
(BSD-3-Clause, `nas/LICENSE-CREST`).

---

# Host (NAS) guide: platform-aware audio NAS

Search UrbanSound8K architectures and target boards with two objectives, validation INT8 macro-F1 and energy per release period. The default search covers 110,592 architectures and 331,776 architecture–platform pairs. One host runs the configured trial budget sequentially. Both local and Colab use `run_nas.py` and the settings in `configs/nas.yaml`.

## Colab

Open `run_nas.ipynb` and select a GPU runtime. The kernel can use Colab's native Python version.

1. Edit the configuration form. Defaults match `configs/nas.yaml`. For platform-specific settings, JSON `null` inherits by board name. An explicit list follows the order in `search.platforms`. Optional paths accept JSON `null` or a double-quoted path. Disable `require_gpu` for an intentional CPU run.
2. Mount Drive, then run the checkout cell. Check the printed commit SHA. An existing checkout stays on its current revision by default. Enable `update_checkout` only when ready to fast-forward a clean checkout from the selected origin. The checkout must contain Phase 3; local unpushed edits must be available in the Colab checkout.
3. Run environment setup. uv 0.8.22 installs Python 3.11 separately, validates the form through the NAS CLI and prints the resolved per-board settings (RAM in KiB) and energy reference (mJ). Setup reuses a compatible venv, installs from the pinned requirements, checks dependencies, and prints TensorFlow 2.15.1 and visible GPUs. Keras is pinned to 2.15.0. A recognized incompatible venv is backed up alongside its replacement.
4. Run the check cell. It tests sampler initialization without training. Run the optional prepare cell to build or stage a cache. With a compatible cache already in Drive, skip prepare and run the experiment cell directly; the run stages the cache as needed.
5. After reconnecting, repeat the form, mount, checkout, setup and check cells using the same experiment settings, output root and run name, with resume enabled. Run the experiment cell again. The persistent study directory contains the resolved `config.txt` and trial history.

### Audio window and release period

Each study fixes `application.L_s` (audio history per prediction) and `application.S_s` (seconds between releases). Defaults are 1.0 and 1.0. L accepts 0.032–4 seconds in exact 1/16000-second increments. The lower bound covers a 512-sample FFT and two pooling stages; 4 seconds covers the UrbanSound8K clip duration. The host accepts S from 0.0000625 to 60 seconds, independently of L. Supported cadence is a host configuration range, not a hardware throughput claim.

| L (s) | PCM samples | Centered frames | INT8 model input, M mel bins |
|---|---:|---:|---|
| 0.5 | 8000 | 51 | [1, 51, M, 1] |
| 1.0 | 16000 | 101 | [1, 101, M, 1] |
| 1.5 | 24000 | 151 | [1, 151, M, 1] |
| 2.0 | 32000 | 201 | [1, 201, M, 1] |

L changes crops, normalization, representative tensors and model identity. S changes the cadence and hardware result. A new L or S requires a fresh run name. Compatible one-second archives retain their original name and fingerprint, including 128-mel archives. Other lengths use `v1_<sample-count>samples_<mel>_<fingerprint>`. To share completed training results across studies in the same software environment, set the same `environment.training_cache_dir` in both and enable `training_cache`. The default continues to use the run-local cache. Strict report comparisons distinguish shared and run-local training caches. For timing comparisons, also match their starting contents. Changing only S reuses compatible features/trained artifacts and still issues a new measurement. The offline crop policy is independent of cadence.

The proxy estimates frontend milliseconds as the one-second 64-mel reference times M/64 times frames/101, with full frontend computation at each release. Inference milliseconds use graph MACs divided by platform MACs/ms. Active seconds t include frontend plus inference; the compute deadline is S. Proxy energy (mJ) is active power (mW) times `t + 0.25 * max(0, S-t)`. Over-deadline energy is a diagnostic for one computation. Sustainable periodic average power uses `energy_mj/S_s` only when the hardware gate passes and the energy covers that release period.

The host RAM estimate includes graph-based live activations (including the INT8 log-mel input), optional RAM-resident weights, configured one-second baseline overhead, and an assumed extra `2 * max(0, audio_samples-16000)` bytes for growth of one PCM16 window. Shorter windows retain the baseline allowance. The estimate assumes direct/in-place frontend output into the model input and does not allocate another log-mel matrix. Separate float staging, ring-buffer duplication, allocator scratch, or platform-specific buffering need worker calibration. The 84580/79072-byte baselines have no verified decomposition for other lengths.

Offline reporting includes L/S, deadline fit and feasible per-release average power in the trial output, plus per-run Pareto fronts and per-platform feasibility counts. Strict comparison and global pooling require matched specifications. Exploratory plots label cadence; specify a common HV reference if the original energy references differ. Run `analyze --stride-sweep 0.25 0.5 1.5` (with the usual run and output arguments) or fill `STRIDES_JSON` to export `posthoc_stride_sweep.csv`. It checks each proposed deadline against a recorded consistent HIL frontend-plus-inference timing at the original L. It supplies neither new quality nor new energy measurements and does not predict thermal, concurrency or buffering effects.

### Prepare the complete feature cache locally

Use the local `tinyml-tf` environment and run these commands from the repository root. The first command resolves the metadata beside the audio directory, checks clip identities, labels, folds, headers and file contents, then prepares or reuses the configured cache. It prints the path to the completed manifest. Neither command starts a study or imports TensorFlow.

```sh
conda activate tinyml-tf
python run_nas.py prepare --dataset /Users/colin/sound_datasets/urbansound8k/audio --cache-dir communications/FeatureCache
python run_nas.py package --cache-dir communications/FeatureCache/v1_1s_64_637eb8a83399d8eb30f09dda08fe51e9266fcfe915f3a607f5f97f8bfbda4df9 --output communications/portable-archives
```

For another dataset, pass the manifest's parent directory to `package`. Upload the generated ZIP with its original filename into `MyDrive/EmbeddedSystem/FeatureCache/`. An unpacked cache directory with its original name also works. Each archive contains train, validation and test float32 arrays, their label/fold/clip indices, the source inventory, and the normalization manifest. The portable fingerprint covers the audio content hashes, clip identities, split, preprocessing settings, seeds and cache schema. Separate checksums protect the actual cached bytes.

In Colab, `feature_cache_dir` selects the persistent store and `local_cache_dir` defaults to `/content/feature-cache`. Keep one source dataset per store. The notebook's `prepare` and `run` cells validate and use the local staged arrays, including the same 200 representative training rows. A compatible cache can be used even when the raw audio path is unavailable. On a miss, supply `dataset_drive_path` with the UrbanSound8K root containing `metadata/UrbanSound8K.csv` and `audio/fold1/` through `fold10/`. An optional `raw_archive` setting points to a dataset ZIP; a sibling `UrbanSound8K.zip` is also detected. The host stages raw data on local disk before preprocessing and publishes the completed cache into the persistent store. Older caches without a portable source inventory require one rebuild. Study and worker files continue to use `<output_root>/<run_name>/`.

## Joint sampler ablation

The default sampler is MOTPE. To run NSGA-II from Colab:

1. Open `run_nas.ipynb` from the revision containing NSGA-II. In the first cell choose `BRANCH = "feature/nsga2-sampler"` before merge (or `crest_integration` after merge). Use a fresh checkout path if your current checkout is on a different branch.
2. Choose `hw_selection = "joint"`, `sampler = "NSGA-II"`, `population_size = 25`, `sampler_seed = 42` and `run_name = "audio_nas_nsga2"`. Population size is an integer of at least 2. The default name `audio_nas` resolves to `audio_nas_nsga2` for this sampler.
3. Mount Drive, select the checkout, run environment setup, then run `nas("check")`. Check the resolved sampler and run name. Skip `nas("prepare")` if the feature cache is ready. Run `nas("run")`. With Colab defaults the directory is `/content/drive/MyDrive/EmbeddedSystem/CREST/audio_nas_nsga2`. To resume, repeat setup with the same sampler, population size and run name.
4. For the two controls, use `MOTPE` and `Random` with distinct run names, for example `audio_nas_motpe` and `audio_nas_random`. Keep the checkout, platform order, budget, seed, measurement mode, skip policy, dataset and training settings identical. Match the initial training-cache contents if comparing computational cost. Pass all three run names to `analysis_colab.ipynb` in strict compare mode.

`configs/nsga2.yaml` is the equivalent minimal override for the CLI. Run `python run_nas.py check --config configs/nsga2.yaml` to validate it. NSGA-II uses the existing stage categories and the same feasible/infeasible flag as constrained MOTPE. The board is sampled in joint mode and fixed in each separate study. A scored infeasible trial counts toward population size; an infrastructure FAIL consumes a budget slot without becoming a parent. Offspring begin after one population of COMPLETE trials **per study**. The slot budget can end partway through a generation. Replay restores the recorded proposals, constraints and generation membership; the existing resume seed policy can change subsequent draws.

## Local proxy smoke test

Use Python 3.11 in the `tinyml-tf` environment. The fixture command generates 100 short WAV files across all ten folds. Run it once for a fresh fixture directory. The smoke search uses actual feature extraction, optimization, INT8 conversion, and interpreter evaluation. Its synthetic audio and proxy measurements serve as software tests.

```sh
conda activate tinyml-tf
python -m pip install -r requirements-training.txt
python run_nas.py check --config configs/smoke.yaml
python run_nas.py fixture --config configs/smoke.yaml
python run_nas.py prepare --config configs/smoke.yaml
python run_nas.py run --config configs/smoke.yaml
python run_nas.py run --config configs/smoke_separate.yaml
python run_nas.py analyze --runs communications/smoke_nas communications/smoke_nas_separate --output communications/smoke_comparison
python -m unittest -v validation.test_nas
```

For real data on a local host, copy the smoke YAML, set `local_dataset_path` and a fresh `run_name`, and choose budgets and search settings. Local outputs live in `communications/<run_name>/`. A small YAML can override individual settings. Set `search.platforms` to a nonempty ordered subset of RP2040, ESP32-S3 and Pi4. Each explicitly supplied platform list must have one entry per selected platform in that order. Omitted fields inherit defaults by board name. Named dictionaries remain supported: include each selected board and optionally other supported boards. Weights-in-RAM and fixed overhead entries can also be dictionaries keyed by mel count, covering the configured mel bins.

The default three-board configuration uses these units and values:

```yaml
search:
  platforms: [RP2040, ESP32-S3, Pi4]
application:
  platform_power_mw: [100, 225, 7500]
  ram_platform_kib: [219.7265625, 4096, 4194304]
  weights_in_ram: [false, false, true]
  fixed_runtime_overhead_bytes: [84580, 79072, 0]
proxy:
  macs_per_ms: [4500, 70000, 1500000]
  frontend_ms_64: [460, 67, 10]
```

A reordered two-board experiment can override only power and the common reference. Pi4 and ESP32-S3 inherit their respective memory and proxy settings.

```yaml
search:
  platforms: [Pi4, ESP32-S3]
application:
  platform_power_mw: [7500, 225]
  energy_reference_mj: 7500
```

Training defaults to `monitor: val_acc` (Keras `val_accuracy`, maximize) and `patience: 8`. Select `val_loss` to minimize validation loss. A patience of 15 is a recommended experiment option when allowing more epochs for improvement. NAS evaluates validation macro-F1 on the INT8 export after restoring the best FP32 weights. The two accuracy spellings share a training-cache key. Changing the effective monitor or patience requires a new run name.

## Data, model, and objectives

The frontend averages channels, resamples to 16 kHz, and takes a crop of the configured length. CREST's per-clip seed (1337) selects three fixed training crops. Evaluation uses the center crop. Short clips receive symmetric zero padding. Librosa computes centered 512-point FFTs with 400-sample Hann windows and 160-sample hops, Slaney mel filters from 0–8 kHz, power 2 and natural log with a 1e-6 floor. The default one-second crop gives 101 time frames. Per-bin means and standard deviations use all expanded training crops from folds 1–8. Validation uses fold 9, and test uses fold 10. Cache identity includes source WAV contents, labels, folds, frontend settings and cache format version. Cache loading checks file hashes, dtype, shape, crop membership and class mapping. Existing incompatible caches retain their own version. A rejected or damaged cache can be rebuilt in a new revision.

Each of three stages selects its block count, SC/DW/IR2/IR4 operator, time–frequency kernel and output width. Pooling follows the first two stages. An inverted residual adds the input when shapes match. Global average pooling and a ten-class softmax finish the graph. MAC counts include convolution, depthwise convolution, pointwise convolution and dense products for batch one. Parameter counts use Keras `count_params()`, including batch normalization state.

The host exports a fixed-batch INT8 dummy, publishes its SHA256 and tensor contract, then trains the same initialization. Both exports use the same 200 normalized training rows in deterministic class round-robin order, taking first crops before subsequent crop variants. Validation loss selects the checkpoint. The trained TFLite interpreter produces validation F1 and accuracy and, by default, test accuracy and macro-F1. F1 averages over all ten classes with zero for an undefined class score. Test metrics are reported after training.

Joint search samples the board. Separate search assigns each board its own study, splitting the same total budget with any remainder in configured board order. Constrained multiobjective TPE uses Optuna 4.5.0 with multivariate categorical sampling. Random uses the same objectives and validity flag. For confirmed RAM failure the objective is F1 zero and energy `2 * E_ref * max(1.01, r)` mJ, where `r = estimated_ram_bytes / (1024 * ram_platform_kib[platform])`. The 1.01 floor sets the penalty when the estimate understates a confirmed failure. Other confirmed hardware violations retain `E_ref * (2 + r)`. The effective reference E_ref (mJ) is the positive `application.energy_reference_mj` override or, with null, the maximum **selected** platform power (mW) times stride (s). Penalties and normalized hypervolume use this same study-wide reference. Raw measured fields and completed validation/test metrics remain in their own columns.

A terminal RAM flag overrides provisional fit. Missing RAM confirmation prevents a valid objective and leaves the overflow diagnosis unknown. Measurement errors and malformed or insufficient telemetry finalize the slot as Optuna FAIL with blank objectives and no constraint observation. A training or evaluation failure also yields FAIL unless an independent hardware constraint is confirmed. A proven hardware violation yields constrained COMPLETE even if training was skipped or failed. New studies use objective policy v3. Use a fresh run name when switching from v1 or v2. Offline analysis verifies historical results using their recorded policy. New `config.txt` files record `resolved_energy_reference_mj`. Historical settings without the reference field retain their original all-configured-board calculation. To resume a compatible Phase 1 subset study, explicitly select its original monitor (typically `val_loss`) and its historical reference if the automatic subset reference differs. A changed platform order, effective RAM limit, monitor, or reference requires a fresh run name. Comparative analysis requires matching effective references as well as matched experiment specifications.

RP2040 uses exactly 225000 bytes (219.7265625 KiB) with 84580 bytes of overhead. ESP32-S3 uses a 4194304-byte PSRAM arena (4096 KiB) with 79072 bytes of overhead. These conservative 128-mel overhead estimates are added once to live activations and any RAM-resident weights. ESP32 internal SRAM is a separate resource. Pi4 retains its 4 GiB reference and zero fixed overhead.

RAM estimation tracks live activations through the actual INT8 graph, including residual edges, and adds the exported file size when weights live in RAM plus configured overhead. If conversion fails, the host can estimate adjacent activation sizes from the Keras graph for flash-weight boards. It records a ratio of one when it cannot estimate RAM. Power, RAM references and zero fixed overhead are uncalibrated assumptions. Proxy latency uses configurable MAC throughput and mel-dependent frontend time. Proxy energy uses configured active power with 25% listening power during the rest of the release.

Phase 1 has no automatic measurement retry. Each terminal failure consumes one scheduled slot. Interruption recovery can republish the unfinished proposal with a fresh attempt ID. Analysis reports issued requests for finalized attempts, plus a known total including interrupted attempts whose published JSON matched the recorded attempt and hash. Missing evidence can undercount requests. Neither count measures physical invocations. Hardware error counts cover issued HIL requests; measurement errors also include host export failures. Training cost includes measured training time on failed slots and known interrupted training time from the journal.

## Requests, cancellation and resume

Worker implementers should use the exact request identity, column order, ownership and units in [the hardware guide](Hardware_Integration_Guide.md). Each trial uses one row. The host publishes the complete dummy file and row before the request JSON. It checks hardware status before training and at epoch boundaries. An infeasible/error result can cancel training with `skip_training: true`. A completed fit restores its best weights even when it exhausts the epoch budget. The measurement timeout starts after training finishes. The run-scoped training cache verifies completed artifacts and metrics and crosses board/study boundaries. Cache hits consume a new measurement attempt and zero training epochs or seconds.

Resolved settings, versions, git SHA and dataset fingerprints live in `config.txt`. The portable `optuna_history.json` stores proposals and committed outcomes by study and global trial. Resume reconstructs Optuna distributions, both objectives and constraint attributes, and can recover a missing history store from finalized CSV rows and request JSONs. An unfinished trial retains its architecture and receives a fresh attempt ID. Recorded restart identities and any available prior training time remain in the history. Interrupted training time can be unknown. Resume restores completed search evidence. Future draws can differ from an uninterrupted seeded sampler. After an interruption, reconnect to the same Drive folder, rerun notebook setup, and execute `nas("run")` with the same run name. A prepared cache can be reused directly. For example, with 36 finalized trials, the host replays those 36 and restarts Trial 037 from epoch 1 with the saved proposal and a new measurement attempt. The host regenerates unfinished trial artifacts. A durably committed final outcome is replayed without retraining. Keep the study directory intact. The notebook streams both output channels and includes recent child output in the exception on failure. The study appends progress to `nas.log`.

Resume checks dataset fingerprints, search, training, quantization, constraints, measurement mode, budget and objective policy. An incompatible field is named in the error. Changes to paths, Git SHA or installed package versions alone allow resume, and version differences appear in the log. The original snapshot in `config.txt` retains its provenance. Use a new run name for changes affecting experimental semantics.

CSV edits use compare-before-replace, local advisory locks, full-row identity checks and read-back verification. The OS releases the advisory lock when the host process exits. An existing lock file is reusable. A disconnected notebook can still have a live process holding the lock: stop that process or terminate its runtime before restarting. Keep one host per Drive study across runtimes. Separate Drive mounts cannot reliably enforce a distributed lock. Before HIL, the partner must coordinate exclusive host/worker ownership during timeout and restart or supply shared transactional locking. Resolve conflicting snapshots before continuing. HIL can start while the worker is offline. A still-pending measurement times out 120 seconds after training by default, consumes one failed slot and the study continues. The default frontend uses 64 mel bins. Users selecting additional mel bins are responsible for board support. The partner must confirm frontend parity, supported operators, board memory policy, repetitions, combined latency and per-window energy calibration. Run shared-folder failure/restart pilots and P5 E1 random-versus-trained latency and arena checks across the three boards first.

## Offline results

Use a CPU with Matplotlib 3.7 or newer and PyYAML. The analysis CLI reads finalized slots directly from disk. To analyze the two existing local proxy fixtures, run from the repository root:

```sh
python run_nas.py analyze --runs communications/verified_joint communications/verified_separate \
  --output communications/phase4_verified_report --min-f1 0.01 --max-energy 100
```

For one study, supply one directory. For global model selection, add `--analysis-mode global` and supply compatible studies. For a comparison with unequal budgets, use `--budget N` to analyze the first N finalized slots available in **every** study. For an explicitly unmatched comparison use `--comparison exploratory`. A common analysis reference can be set with `--reference MJ`; differing historical reference points require exploratory mode and an explicit common reference. Outcome verification always uses the original run's recorded policy and reference.

On Colab, open `analysis_colab.ipynb` in a CPU runtime. In the first cell set `ROOT` to the Drive experiment root, `RUNS_JSON` to a JSON list of its run directories, and `OUTPUT_NAME` to a separate results directory. Select the mode and optional shared budget, reference, thresholds, axes and paired CSV paths. Run the form, Drive/setup, generation and preview cells in order. Select a checkout containing Phase 4. The notebook prints the resolved analysis settings and compatibility warnings before rendering. Google Drive must contain the actual run folders, including their snapshots. A dataset cache is unnecessary.

### Inputs and accounting

| Artifact | Interpretation |
|---|---|
| `config.txt` | YAML snapshot containing run ID, resolved settings, dataset fingerprints, versions and objective policy. Older snapshots without a policy use the legacy numerical-penalty policy. |
| `report.csv` | One ordered row per global slot, including study, attempt, architecture, board, raw telemetry and energy source, validation/test metrics, training flags and times, objective pair and restart count. Only the finalized prefix participates. Missing or empty `peak_ram_bytes` is supported. The backend verifies each outcome against raw fields before analysis. |
| `optuna_history.json` | Optional run-identified journal with per-study proposals, before/final snapshots, and, when available, prior attempt IDs, verified publications and recorded fit durations. An overwritten attempt can lack all telemetry or timing. |
| `nas.log` | Human-readable append-only host events, possibly spanning sessions. No counters are inferred from console text. |
| `trial_NNN_config.json`, `trial_NNN_trained.tflite` | Final attempt's architecture, frontend, model and request identity. The selection checks request metadata and compares available dummy/trained SHA-256 records. A missing artifact remains explicitly marked. A legacy model without a trained hash remains unverified. |

Per-run fronts merge all selected platforms and separate-study slots. Only valid candidates with successful validation quality contribute area to normalized two-objective hypervolume. The ideal quality is 1, the energy reference is recorded in mJ, and points at or above it contribute zero area. FAIL slots with empty objectives and legacy scored penalties retain their evaluation costs. Select the X-axis with `--x-axis finalized_slots|known_requests_issued|hardware_completed|hardware_valid|proxy_completed|training_seconds|training_hours`. Known requests include published final requests and durably verified previous publications. Confirmed HIL outcomes include established resource violations. Valid HIL reports additionally require the worker's valid status. Physical worker starts, repetitions, and unreported outcomes have no complete ledger.

Recorded fit seconds exclude cache hits and include known interrupted fit durations once. Recovered positive durations also count as known fresh executions. Epoch counts cover fresh finalized attempts; prior epochs are unavailable. Slot durations cover the final attempts that recorded a duration. These counters cannot recover unrecorded fits, GPU utilization, continuous experiment wall time or counterfactual training savings.

Each slot contributes once to the feasibility breakdown. The recorded policy determines validity. A confirmed RAM failure takes priority, followed by a confirmed unsupported operator/flash limit, stride violation and energy limit in backend order. An errored published request enters the hardware measurement-error or proxy evaluation-error category according to the recorded backend. A training/export failure with a feasible gate or no published model enters training failure. Remaining unconfirmed or malformed telemetry is unknown. Separate skip curves show confirmed constraints and measurement errors.

### Comparisons and selection

Strict analysis compares normalized application, search, proxy, training, quantization, measurement mode, host, seeds, timeout/polling, training cache policy, recorded versions, dataset fingerprints and objective policy. Sampler, joint/separate scheduling and skip strategy may differ. Mixed proxy/estimated/measured energy is rejected for strict cross-study analysis and global pooling. Exploratory comparisons disclose differences and keep distinct window/stride configurations in separate latency panels. Equal nominal budgets and a single seed are insufficient to establish a statistically reliable method ranking.

Per-run fronts describe observed feasible trials. For recommendations, the first trial of each architecture–platform pair represents that pair, even when a later measurement looks better. Global mode orders by run ID then trial number before taking the first observation and rejects duplicate run IDs. This reproducible rule can exclude a pair whose representative failed. The pooled front serves deployment selection only. Recommendations use validation macro-F1 and energy. The balanced rule minimizes Euclidean distance from highest F1 and lowest energy after min–max scaling both objectives across the representative front; a constant dimension contributes zero. Ties retain the first representative. A missing threshold match or an unset energy budget has an explicit status. Trained artifacts require final trained-model HIL validation.

### Figures and tables

`search.png` provides the dashboard. Figures 01–08 cover Pareto fronts, search efficiency, hardware allocation, final distribution, training effort, skip fraction, latency/energy and feasibility breakdown. Each figure has a PNG, vector PDF and source-data CSV with the same basename. Use `--energy-scale log` for a logarithmic Pareto energy axis. `experiment_summary.csv`, `progress.csv`, `pareto.csv`, `pareto_by_platform.csv`, `trial_outcomes.csv`, `selected_models.csv` and `selected_models.json` retain the numerical results. Global mode adds `pareto_global.csv`. `analysis_settings.json` records the effective reference, run paths, provenance, comparison warnings, repeat policy and filenames.

Figures 09 and 10 require external paired observations. Supply `--e1 pairs.csv` or `--e4 energy.csv`. Long-form CSVs require **pair_id, variant, architecture_id, platform, runtime_id, quantization_id, L_s, S_s, scope**. Use identical identity fields across the two sides of each pair. Runtime and quantization IDs should identify the complete relevant settings; scope describes the measured interval and components. E1 variants are `random` and `trained`, with at least one paired metric from `latency_ms`, `peak_ram_bytes`, `RAM_pass` and `energy_mj`. E1 energy pairs also require a matching `energy_source` (measured, estimated or proxy). E4 variants are `estimated` and `ina228`, with `energy_mj` on both rows. Wide files may instead contain one row per pair with shared identity fields, `candidate_id` or `pair_id`, and prefixed columns such as `random_latency_ms` / `trained_latency_ms` or `estimated_energy_mj` / `measured_energy_mj`. Wide E4 files must identify `meter=INA228`. A bare pair of numbers cannot establish matching scope or identity.

The paired CSV exports include absolute difference, absolute relative error against the trained/INA228 value, and platform means within each metric, scope and L/S condition. Relative error is blank when the reference is zero. E1 RAM flags can still be compared by absolute difference. These plots use the submitted paired observations; NAS reports alone cannot supply trained-weight HIL or INA228 measurements.

See [the migration and verification record](IMPLEMENTATION_REPORT.md) for the source adaptations, cleanup and validation scope.
