# Codex implementation specification — Platform-Aware Audio NAS

## 1. Mission and scope

Implement the software-side platform-aware audio NAS on `crest_integration` in `https://github.com/FleabagEE/embedded-systme-project.git`. Use the full CREST audio NAS as the starting point, preserving reusable dataset/task/optimizer/export utilities and BSD-3-Clause attribution. Reference `crest-main.zip`, CREST arXiv:2606.15004 §§3–5, and P5 Final Scope: Platform-Aware NAS (especially pp. 2–4). This specification supersedes conflicting earlier scope details. Do not implement firmware, flashing, physical measurement, or CREST ZeroMQ HIL server: the hardware partner owns those. Implement the host-side exchange only. Do not push or change other branches without permission.

Inspect existing imports, notebook, datasets and CREST modules before editing. Reuse compatible code instead of maintaining two NAS pipelines. The model builder is NEW, not CREST's audio DS-CNN model family. Relevant upstream files: `src/crest/datasets/urbansound8k_common.py`, `urbansound8k_mel.py`, `data/dataset_download_and_splits/urbansound8k/prepare_urbansound8k.py`, `src/crest/tasks/sound_classification.py`, `src/crest/optimizers/optuna.py`, audio case study YAMLs. The supplied CREST cache defaults are 2 seconds, 64 mel, 201 frames, so do not blindly reuse it for the new input. Preserve license notices. Remove obsolete code and unused files in old `profiling/`, `quantization/`, `training/`, `data/`, `evaluation/` after migration/tests; retain only dependencies actually needed by the new workflow. Do not delete dataset contents, partner firmware or external Drive results. Old branch is the user's backup. Document deletions and remaining dependencies.

## 2. Configuration and entry points

One Python CLI for both local and Colab, one config schema, one orchestration loop. Provide `run_nas.ipynb` with cells for Drive mount, repository clone/checkout, dependency setup/version checks, config editing, cache preparation, run/resume. Keep editable settings together; no credentials in code. Local uses conda `tinyml-tf`; Colab uses its Python and compatible pinned dependencies; record actual versions and git SHA. Avoid unnecessary odometry/LLM/firmware dependencies. Verify installed Optuna supports multiobjective TPESampler with constraints_func (upstream pyproject requests >=5.1.0; choose and test a compatible version rather than assuming old MOTPESampler exists). Colab is primary validation target; local is extension, not required to validate end-to-end.

Suggested YAML schema (implement and validate; write resolved config to `config.txt` as readable YAML, plus environment versions therein):

```yaml
application:
  L_s: 1.0
  S_s: 1.0
  energy_limit_mj: null
  platform_power_mw: {RP2040: 100, ESP32-S3: 225, Pi4: 7500}
  ram_platform_kib: {RP2040: 219.7265625, ESP32-S3: 4096, Pi4: 4194304}
  # Estimates only; obtain actual backend policy from partner before HIL.
  weights_in_ram: {RP2040: false, ESP32-S3: false, Pi4: true}
  fixed_runtime_overhead_bytes: {RP2040: 84580, ESP32-S3: 79072, Pi4: 0}
environment:
  host: colab                 # colab | local
  measurement: proxy          # proxy | HIL; explicit HIL for real runs
  hw_selection: joint         # joint | separate
  trials: 150
  skip_training: true
  sampler: MOTPE              # MOTPE | Random | NSGA-II
  population_size: 25         # NSGA-II only
  sampler_seed: 42
  n_startup_trials: 10
  measurement_timeout_s: 120  # starts after training finishes
  poll_interval_s: 2
  resume: true
  training_cache: true
  run_name: XXX
  dataset_drive_path: /content/drive/MyDrive/EmbeddedSystem/UrbanSound8K
  output_root: /content/drive/MyDrive/EmbeddedSystem/CREST
  local_dataset_path: null    # required for local mode
search:
  platforms: [RP2040, ESP32-S3, Pi4]
  mel_bins: [64, 128]
  depth: 3
  blocks_per_stage: [1, 2]
  conv_types: [SC, DW, IR2, IR4]
  kernels: [[3,3], [5,1], [1,5]]
  widths_by_stage: [[16,24], [24,32], [32,48]]
training:
  epochs: 55
  patience: 8
  monitor: val_acc
  batch_size: 128
  optimizer: Adam
  learning_rate: 0.001
  training_seed: 42
  online_augmentation: false
  training_crops: 3
  test_every_trial: true
quantization:
  mode: int8_ptq
  representative_samples: 200
```

`fixed_runtime_overhead_bytes=0` is explicitly an uncalibrated fallback, not a measured value; warn and record estimate assumptions. Confirm weights placement and overhead with partner, allow per-platform and mel-specific overrides. Use S as cadenced release period; remove runtime mode config. Default L=S=1. The host supports sample-aligned L from 0.032 to 4 seconds and independent S from 0.0000625 to 60 seconds. Confirm the requested configuration with the hardware worker. For local use `<repo>/communications/<run_name>/` and configured dataset path. Colab output is `<output_root>/<run_name>/`. Refuse accidental overwrite or resume with changed resolved settings (allow only nonsemantic host/path changes if verified). Record run ID.

## 3. Data and cache

Inspect the existing Drive cache schema, shape, dtype, preprocessing, labels, fold split and normalization. Reuse only exact matches, else create new versioned caches per (L, mel_bins, preprocessing fingerprint). Do not overwrite existing cache. Prepare once, persist on Drive, copy to Colab local disk once per session; load/cache two datasets once and select by sampled mel bins per trial. Use tf.data batching, training shuffle, prefetch; no repeated audio decoding or augmentation per epoch. Fixed offline 3 training crop variants per clip, deterministic crop seed 1337; validation/test deterministic, no random augmentation. Train folds 1–8, validation fold 9, test fold 10, 10 classes in CREST class order. Training-only normalization and calibration; no leakage. Preserve clip IDs and class mapping. Keep sample rate 16000, 400-sample window (25ms), 160-sample hop (10ms), FFT 512, power 2, log floor 1e-6, float32 features. CREST center=True yields 101 frames for 1 second; VERIFY exact integer frontend frame count, window, mel filterbank/range, log transform, scaling/normalization and padding with partner before HIL. Do not silently force 101 frames if deployed frontend differs; version caches and export metadata accordingly. Use CREST preprocessing defaults where compatible, document any changes. Default to 64 mel bins. Users selecting 128 mel bins are responsible for hardware frontend compatibility. No test data enters model training, early stop, representative calibration, optimizer, or selection.

## 4. Model builder

Input NHWC `[batch,time,mel,1]`, sampled mel bins. Exactly three stages, each independently selects block count 1 or 2, conv type, kernel (time,freq) and output width. Stage 1 width 16/24; stage 2 width 24/32; stage 3 width 32/48. Both blocks in a stage share sampled settings; input channels come from prior layer, each block outputs sampled width. No extra stem. MaxPool2D(2,2), stride (2,2), valid padding after stages 1 and 2 only. All conv strides 1, same padding, no bias when followed by BN; BN momentum .99 epsilon .001; ReLU; depth multiplier 1. SC = Conv2D(k,Cout)->BN->ReLU. DW = DepthwiseConv2D(k)->BN->ReLU->Conv2D(1,Cout)->BN->ReLU. IR2/IR4 = Conv2D(1,E*Cin)->BN->ReLU->DepthwiseConv2D(k)->BN->ReLU->Conv2D(1,Cout)->BN (linear projection); Add input only if shapes equal, no post-add activation. Head GAP2D->Dense(10, bias=True)->Softmax. No dropout. 221184 architecture combinations, 663552 architecture-platform pairs with default choices. Use explicit stable Optuna parameter names `mel_bins`, `s1_blocks`, `s1_conv`, `s1_kernel` (string enum), `s1_width`, etc. Test graph shapes and export for every block type and both mel counts.

Compute MACs from actual shapes (batch 1), conv Hout*Wout*Cin*Cout*Kh*Kw, depthwise Hout*Wout*Cin*depth_multiplier*Kh*Kw, pointwise and Dense normally; exclude BN/ReLU/pool/add from MAC count and state convention. Record parameter count and architecture hash (canonical architecture + frontend settings, independent of board). Use graph-based peak activation estimate: max simultaneous input/output activation bytes across adjacent ops, account for residual skip tensor lifetime if possible. Use actual INT8 tensor shapes, exclude constants from activations. Model weights estimate from exported constant buffers (or TFLite size as documented fallback) only when platform config puts weights in RAM. Add configured fixed runtime overhead. This is a rough estimator, not a true tensor arena or measured peak RAM; scratch/allocator overhead can differ. Never use it instead of HIL pass/fail. Estimate for every trial including conversion failure where possible; if unavailable use ratio=1 and log fallback.

## 5. Quantization and training

Build randomly initialized model with deterministic seed; before training export fully integer INT8 TFLite (INT8 input and output, integer builtins only, int32 bias/shape tensors allowed). Use representative calibration examples from training cache only, identical selection rule for dummy and trained models. Verify interpreter allocation, input/output shapes, quantization parameters and operator list. Export dummy and config before hardware dispatch; same builder/converter settings for final trained artifact. Save best weights by the configured validation monitor (default validation accuracy, maximize; optional validation loss, minimize), Adam lr=.001, sparse categorical crossentropy, batch128, max55 epochs, patience8, restore best weights; normal early stop distinct from hardware cancellation. Train from same initialized architecture. After training export trained INT8; evaluate actual TFLite on validation and test, dequantize as necessary, argmax, macro-F1 over all 10 labels with zero_division=0, accuracy as fraction 0–1. Record FP32 validation accuracy separately. Test metrics never affect search or checkpoint selection; preferably hide test metrics during search except final reporting. User requests test each completed training, including skip=false infeasible models where export/eval succeeds. No test on canceled incomplete training. Save trained INT8 for completed models; do not substitute dummy as final model. P5 E1 must compare random-vs-trained latency/arena on selected architectures before claiming equivalence.

Training cache is run-scoped, shared across boards and separate studies within one run, keyed by architecture, preprocessing/dataset fingerprint, training/quantization settings, seeds (not platform). Cache only successfully completed training/evaluation/artifact, never partial. On hit reuse trained model and metrics, count zero new training epochs/time; still issue new hardware measurement. Skip=false can also reuse cache; for strict naive baseline disable cache in BOTH compared modes or disclose it. Independently compared runs start empty. Record cache hit, actual epochs executed, training duration and original cached metrics. Cache corruption => retrain.

## 6. Search and penalties

Two objectives: maximize validation INT8 macro-F1, minimize per-window energy in mJ. Joint: one Optuna study samples platform + architecture for N total attempts. Separate: independent studies/samplers per platform (platform fixed), total N across all boards; floor(N/X) each, remainder allocated in platform order. Global trial_num 1..N across all substudies; N=150 gives 50 each. Every finalized attempt including invalid/error/canceled counts; interrupted replay of same trial does not. One active trial only. MOTPE = multiobjective TPESampler(multivariate=True, seed, n_startup_trials, constraints_func); independent categorical stage parameters; RandomSampler and constrained NSGAIISampler alternatives. Save `constraint_violation` user attr before tell, 0 for valid, 1 for invalid/error; random still reports same values, no constraints API assumed. Use Optuna ask/tell with finite numeric objectives rather than unsupported multiobjective intermediate pruning. Do not reject duplicates silently or consume hidden extra attempts.

Actual constraints: successful measurement, RAM_pass=1, total logmel+inference latency_ms <= S_s*1000, nonnegative finite energy, optional energy_limit_mj (null by default). Check on host even if hardware says valid. Hardware supplies platform-specific feasibility (including actual memory/backend failures). Set valid_candidate=1 only if all hardware conditions AND final training/INT8 eval succeed. Measurement errors and malformed or insufficient telemetry finalize the slot as Optuna FAIL with blank objectives and no constraint observation. A training or evaluation failure also yields FAIL unless an independent hardware constraint is confirmed. A proven hardware violation yields constrained COMPLETE even if training was skipped or failed. Preserve measured energy/actual trained F1 in separate columns. Resolve one energy reference for the whole study, including separate platform searches. For confirmed RAM failure the objective is F1 zero and energy `2 * E_ref * max(1.01, r)` mJ, where `r = estimated_ram_bytes / (1024 * ram_platform_kib[platform])`. The 1.01 floor sets the penalty when the estimate understates a confirmed failure. Other confirmed hardware violations retain `E_ref * (2 + r)`. The effective reference E_ref (mJ) is the positive `application.energy_reference_mj` override or, with null, the maximum **selected** platform power (mW) times stride (s). Penalties and normalized hypervolume use this same study-wide reference. Label power values user assumptions not verified datasheet/upper bounds. Constraint flag and feasible-only analysis prevent invalid points contaminating results. For the three default boards at S=1, the automatic reference is 7500 mJ. Exclude all invalid results from reported Pareto/HV.

## 7. Shared file protocol and lifecycle

Follow the companion Hardware_Integration_Guide.md EXACTLY for field names, statuses, filenames, units, ownership, and request identity. Use ONE report.csv, no per-trial result JSON. Host writes initial row, exports `trial_001_dummy.tflite` and `trial_001_config.json` (JSON published last, after complete model and row). JSON includes run_id, trial_num, attempt_id, platform, L_s, S_s, mel_bins, architecture per stage, MACs, params, input shape/layout, class order, input/output quantization, frontend/cache fingerprint, dummy SHA256, estimated RAM and optional energy limit. Save `trial_001_trained.tflite` after training. All files lowercase extensions. Config JSON is immutable for one attempt; resume may replace with fresh attempt identity.

Immediately start training after publishing dummy (unless cached or already confirmed invalid and skip=true); hardware partner starts measurement on request. Host polls CSV at start and every epoch boundary (read only during pending); skip=true stops at next epoch boundary for infeasible/error; skip=false completes normal training regardless of hardware status. Early stopping patience remains enabled in both. After training ends/cancels/cache hit, if measurement still pending, poll up to 120 seconds; timeout host sets error, reason timeout; finalize and move to next trial. If hardware result arrives earlier, no wait. No new trial until current final. Hardware writes all measurement fields as one logical transaction and terminal status last. Host writes final results once terminal or timeout, not every epoch; print live progress instead. CSV blanks for unavailable raw values, never use zero as missing. No replacement of measured data with penalties.

Shared CSV concurrency: use fresh read-modify-write, unique run/trial/attempt IDs, verify identities and terminal status, preserve other writer columns, temp-file replacement where supported, read-back verification. Host and hardware must agree on a genuinely shared lock/transaction mechanism if possible; Drive sync/local locks are not distributed locking. Minimize write overlap via phase ownership; hardware must re-read before committing, never update finalized/obsolete/expired attempts. Timeout/resume can still race on Drive without distributed coordination; document limitation, implement conflict detection/retry, test simulated late writes and never finalize inconsistent row silently. If safe shared locking unavailable, require partner coordination at timeout/resume or a transactional shared service before claiming robust HIL. No extra permanent per-trial results files.

Proxy mode runs entirely on host, deterministic synthetic per-platform latency/energy from configurable MAC scaling and RAM estimator, labels energy_source=proxy, intentionally exercise both pass/fail; no real hardware required, no claims of physical accuracy. Use same reporting and lifecycle, no real sleep required. Provide small smoke-test config.

## 8. Resume (simple trial-level)

Keep report.csv + resolved config.txt + per-trial config + one persistent Optuna history store. Use SQLite on local disk with consistent SQLite backup to Drive at each finalized trial (do not live-write SQLite over mounted Drive); alternatively rebuild studies from finalized CSV/configs with exact distributions, objectives and constraint attrs. No epoch checkpoints required. On resume load prior completed history for correct study; reconcile database/report if one was committed before the other, idempotently replay finalized records, never tell twice. Reconstruct missing finalized history from CSV + trial JSON if needed. Preserve original sampled architecture for first unfinished trial from config or persisted Optuna ask params; persist proposal before publishing request. If interrupted before proposal persisted and no request exists, sample that trial anew. Start same trial from scratch with fresh attempt_id, reset prior incomplete measurement/training fields, regenerate the dummy and rerun measurement. When training proceeds on a recovered proposal, start at epoch 1 and bypass the training cache for that attempt. No duplicate row or new budget increment. Keep completed trials unchanged. Resume at correct separate-study board and global trial index. Exact RNG continuation not mandatory; preserve completed search evidence and seeds, document non-bitwise reproducible future draws. Detect run config mismatch. Do not silently discard history. Record restarted attempts and accumulated wasted training time if available (unrecorded interrupted runtime may be unknown).

## 9. Console, results, and acceptance tests

Print run/study, sampler, trial x/N, board, mel, MACs, architecture, export status, per-epoch loss/val accuracy/elapsed, HW status and metrics when received, early stop reason, final INT8 val F1/test accuracy, penalty/objectives, trial elapsed, cumulative training/elapsed, valid/skipped/cache counts. No test-driven decisions. Record report schema from companion. Provide offline analysis script generating feasible-only joint/merged-separate Pareto, hypervolume vs finalized hardware evaluation attempts (common fixed reference/normalization, all modes), allocation cumulative per board, training seconds/epochs and skip rate, latency-energy scatter. Distinguish actual hardware completed evaluations vs attempts/errors; plot/report clearly. Compare equal N, same seeds/config/cache policy; do not claim causal savings from one run alone. Optional energy limit and 64/128 conditions must be matched. For skip savings distinguish actual canceled epochs from hypothetical full training; no invented GPU-hour totals.

Acceptance: (1) inspect exact cache match and test 64/128 selection; (2) model shape/MAC/INT8 tests across all ops; (3) proxy joint + separate small runs with pass/fail, skip true/false, both samplers; (4) mock external CSV valid/infeasible/error/timeout, late result, stale attempt, no lost fields; (5) resume mid-training and after finalization, same trial ID and config, no extra budget, prior history preserved; (6) verify all final metrics and report schema, feasible-only HV; (7) notebook setup/run cell reproducibility on Colab where available; (8) remove obsolete code only after import/test checks. Do not claim real HIL or Colab tests were performed unless actually executed. Return changed files, test commands/results, unresolved issues and partner prerequisites. Do not implement physical hardware side.
