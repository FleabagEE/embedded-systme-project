# Platform-aware audio NAS

Search UrbanSound8K architectures and target boards with two objectives, validation INT8 macro-F1 and energy per one-second release. The default search covers 110,592 architectures and 331,776 architecture–platform pairs. One host runs the configured trial budget sequentially. Both local and Colab use `run_nas.py` and the settings in `configs/nas.yaml`.

## Colab

Open `run_nas.ipynb` in a Python 3.11 or 3.12 Colab runtime. Set the checkout, run name, dataset path, and search overrides in its first code cell. The checkout on `crest_integration` must contain this implementation. The remaining cells mount Drive, check out the branch, install the pinned environment, print versions, prepare the selected caches if needed, and run or resume the search. Colab uses its runtime Python inside an isolated environment. Python 3.12 uses the legacy Keras API with TensorFlow 2.19.1.

### Prepare the complete feature cache locally

Use the local `tinyml-tf` environment and run these commands from the repository root. The first command resolves the metadata beside the audio directory, checks clip identities, labels, folds, headers and file contents, then prepares or reuses the configured cache. It prints the path to the completed manifest. Neither command starts a study or imports TensorFlow.

```sh
conda activate tinyml-tf
python run_nas.py prepare --dataset /Users/colin/sound_datasets/urbansound8k/audio --cache-dir communications/FeatureCache
python run_nas.py package --cache-dir communications/FeatureCache/v1_1s_64_637eb8a83399d8eb30f09dda08fe51e9266fcfe915f3a607f5f97f8bfbda4df9 --output communications/portable-archives
```

For another dataset, pass the manifest's parent directory to `package`. Upload the generated ZIP with its original filename into `MyDrive/EmbeddedSystem/FeatureCache/`. An unpacked cache directory with its original name also works. Each archive contains train, validation and test float32 arrays, their label/fold/clip indices, the source inventory, and the normalization manifest. The portable fingerprint covers the audio content hashes, clip identities, split, preprocessing settings, seeds and cache schema. Separate checksums protect the actual cached bytes.

In Colab, `feature_cache_dir` selects the persistent store and `local_cache_dir` defaults to `/content/feature-cache`. Keep one source dataset per store. The notebook's `prepare` and `run` cells validate and use the local staged arrays, including the same 200 representative training rows. A compatible cache can be used even when the raw audio path is unavailable. On a miss, supply `dataset_drive_path` with the UrbanSound8K root containing `metadata/UrbanSound8K.csv` and `audio/fold1/` through `fold10/`. An optional `raw_archive` setting points to a dataset ZIP; a sibling `UrbanSound8K.zip` is also detected. The host stages raw data on local disk before preprocessing and publishes the completed cache into the persistent store. Older caches without a portable source inventory require one rebuild. Study and worker files continue to use `<output_root>/<run_name>/`.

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

For real data on a local host, copy the smoke YAML, set `local_dataset_path` and a fresh `run_name`, and choose budgets and search settings. Local outputs live in `communications/<run_name>/`. A small YAML can override individual settings. Each supplied platform map must cover all three boards. For mel-specific policies, set a board's `fixed_runtime_overhead_bytes` or `weights_in_ram` to a mapping keyed by 64 and 128.

## Data, model, and objectives

The frontend averages channels, resamples to 16 kHz, and takes a one-second crop. CREST's per-clip seed (1337) selects three fixed training crops. Evaluation uses the center crop. Short clips receive symmetric zero padding. Librosa computes centered 512-point FFTs with 400-sample Hann windows and 160-sample hops, Slaney mel filters from 0–8 kHz, power 2 and natural log with a 1e-6 floor. This gives 101 time frames in software. Per-bin means and standard deviations use all expanded training crops from folds 1–8. Validation uses fold 9, and test uses fold 10. Cache identity includes source WAV contents, labels, folds, frontend settings and cache format version. Cache loading checks file hashes, dtype, shape, crop membership and class mapping. Existing incompatible caches retain their own version. A rejected or damaged cache can be rebuilt in a new revision.

Each of three stages selects its block count, SC/DW/IR2/IR4 operator, time–frequency kernel and output width. Pooling follows the first two stages. An inverted residual adds the input when shapes match. Global average pooling and a ten-class softmax finish the graph. MAC counts include convolution, depthwise convolution, pointwise convolution and dense products for batch one. Parameter counts use Keras `count_params()`, including batch normalization state.

The host exports a fixed-batch INT8 dummy, publishes its SHA256 and tensor contract, then trains the same initialization. Both exports use the same 200 normalized training rows in deterministic class round-robin order, taking first crops before subsequent crop variants. Validation loss selects the checkpoint. The trained TFLite interpreter produces validation F1 and accuracy and, by default, test accuracy and macro-F1. F1 averages over all ten classes with zero for an undefined class score. Test metrics are reported after training.

Joint search samples the board. Separate search assigns each board its own study, splitting the same total budget with any remainder in configured board order. Constrained multiobjective TPE uses Optuna 4.5.0 with multivariate categorical sampling. Random uses the same objectives and validity flag. For confirmed RAM failure the objective is F1 zero and energy `2 * max(platform_power_mw) * S_s * max(1.01, r)` mJ, where `r = estimated_ram_bytes / (1024 * ram_platform_kib[platform])`. The 1.01 floor sets the penalty when the estimate understates a confirmed failure. Other invalid outcomes retain `max(platform_power_mw) * S_s * (2 + r)`. The maximum uses the fixed study configuration. Raw measured fields and completed validation/test metrics remain in their own columns.

A terminal RAM flag overrides provisional fit. Missing RAM confirmation prevents a valid objective and leaves the overflow diagnosis unknown. New studies use objective policy v2. Use a fresh run name when switching from v1. Offline analysis verifies historical results using their recorded policy.

RAM estimation tracks live activations through the actual INT8 graph, including residual edges, and adds the exported file size when weights live in RAM plus configured overhead. If conversion fails, the host can estimate adjacent activation sizes from the Keras graph for flash-weight boards. It records a ratio of one when it cannot estimate RAM. Power, RAM references and zero fixed overhead are uncalibrated assumptions. Proxy latency uses configurable MAC throughput and mel-dependent frontend time. Proxy energy uses configured active power with 25% listening power during the rest of the release.

## Requests, cancellation and resume

Worker implementers should use the exact request identity, column order, ownership and units in [the hardware guide](Hardware_Integration_Guide.md). Each trial uses one row. The host publishes the complete dummy file and row before the request JSON. It checks hardware status before training and at epoch boundaries. An infeasible/error result can cancel training with `skip_training: true`. A completed fit restores its best weights even when it exhausts the epoch budget. The measurement timeout starts after training finishes. The run-scoped training cache verifies completed artifacts and metrics and crosses board/study boundaries. Cache hits consume a new measurement attempt and zero training epochs or seconds.

Resolved settings, versions, git SHA and dataset fingerprints live in `config.txt`. The portable `optuna_history.json` stores proposals and committed outcomes by study and global trial. Resume reconstructs Optuna distributions, both objectives and constraint attributes, and can recover a missing history store from finalized CSV rows and request JSONs. An unfinished trial retains its architecture and receives a fresh attempt ID. Recorded restart identities and any available prior training time remain in the history. Interrupted training time can be unknown. Resume restores completed search evidence. Future draws can differ from an uninterrupted seeded sampler. After an interruption, reconnect to the same Drive folder, rerun notebook setup, and execute `nas("run")` with the same run name. A prepared cache can be reused directly. For example, with 36 finalized trials, the host replays those 36 and restarts Trial 037 from epoch 1 with the saved proposal and a new measurement attempt. The host regenerates unfinished trial artifacts. A durably committed final outcome is replayed without retraining. Keep the study directory intact. The notebook streams both output channels and includes recent child output in the exception on failure. The study appends progress to `nas.log`.

Resume checks dataset fingerprints, search, training, quantization, constraints, measurement mode, budget and objective policy. An incompatible field is named in the error. Changes to paths, Git SHA or installed package versions alone allow resume, and version differences appear in the log. The original snapshot in `config.txt` retains its provenance. Use a new run name for changes affecting experimental semantics.

CSV edits use compare-before-replace, local advisory locks, full-row identity checks and read-back verification. The OS releases the advisory lock when the host process exits. An existing lock file is reusable. A disconnected notebook can still have a live process holding the lock: stop that process or terminate its runtime before restarting. Keep one host per Drive study across runtimes. Separate Drive mounts cannot reliably enforce a distributed lock. Before HIL, the partner must coordinate exclusive host/worker ownership during timeout and restart or supply shared transactional locking. Resolve conflicting snapshots before continuing. HIL can start while the worker is offline. A still-pending measurement times out 120 seconds after training by default, receives the configured penalty and the study continues. The default frontend uses 64 mel bins. Users selecting additional mel bins are responsible for board support. The partner must confirm frontend parity, supported operators, board memory policy, repetitions, combined latency and per-window energy calibration. Run shared-folder failure/restart pilots and P5 E1 random-versus-trained latency and arena checks across the three boards first.

## Offline results

Pass one or more run directories to `analyze`. It writes `pareto.csv`, `progress.csv` and `search.png`. The front merges feasible candidates across separate studies. Hypervolume uses validation F1 in [0,1] and energy divided by the fixed global energy reference, with reference point (0,1). Points above the energy reference contribute zero area. Progress includes all finalized budget attempts, issued requests for those attempts, completed hardware or proxy evaluations, errors and restarts. Hardware evaluation counts include confirmed infeasibility. Allocation, actual epochs/seconds, skip fraction and latency–energy results accompany the front. Compare equal budgets, seeds, inputs, energy limits and training-cache policy across runs. A cancellation count alone does not quantify counterfactual training time.

See [the migration and verification record](IMPLEMENTATION_REPORT.md) for the source adaptations, cleanup and validation scope.
