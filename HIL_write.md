# HIL worker interface for audio NAS

## Window and cadence contract

For each attempt, check `audio_samples = 16000 * L_s`, `time_frames = 1 + floor(audio_samples/160)` (centered FFT 512), and interpreter input `[1, time_frames, mel_bins, 1]`. Legacy one-second requests can derive the sample count from `frontend.L_s` and the frame count from `frontend.frames`. Apply that cache's per-bin mean, standard deviation and epsilon before quantizing with this model's scale and zero point.

Acquire L seconds for the first prediction and release every S seconds thereafter. For S<L retain the overlapping samples in a rolling buffer; for S>L skip the gap between windows. Measure frontend and inference computation for the full requested input, excluding initial audio acquisition wait. Compare their summed milliseconds with `1000*S_s`. Integrate energy over the agreed release period, including listening/idle time, and identify measured versus estimated energy. Over-deadline work cannot sustain that cadence. Check the actual allocation, including live PCM, FFT/log-mel buffers and arena; the host estimate assumes only extra PCM16 capacity beyond one second plus the actual graph and baseline overhead.

Verify supported input lengths, mel sizes, buffering and timing with the selected worker before a HIL campaign. This protocol has no machine-readable capability handshake. If the requested frontend or cadence is unsupported, return terminal `error` with reason `unsupported_frontend_configuration`; leave RAM_pass empty unless allocation was independently verified. Never substitute a one-second frontend or classify an unsupported configuration as a RAM overflow.


The NAS process owns the study. The measurement worker is the program on the hardware teammate’s computer that dispatches a dummy INT8 model to the requested board and returns one result per attempt. Run the worker only for studies with `settings.environment.measurement: HIL` in `config.txt`. In proxy studies NAS supplies its own results. This document describes the production interface under objective policy v3. The final section identifies possible extensions.

## Receive and commit one request

1. Use the shared study directory. In Colab this is `<output_root>/<run_name>/`. On the board computer use the corresponding synchronized folder. For local NAS it is `communications/<run_name>/`. Read the run ID and settings from `config.txt`.
2. Read the fixed-header `report.csv`. Only its last row can be active. Select `trial_status=active` and `measurement_status=pending`. The NAS process creates this row, writes `trial_NNN_dummy.tflite`, then publishes `trial_NNN_config.json` last. Pad the global trial number to at least three digits for filenames. A row by itself is insufficient to start work.
3. Match run ID, trial number, attempt ID, platform, mel bins and architecture ID between row and request. Match the actual model SHA-256 against both CSV `model_hash` and JSON `dummy_sha256`. Wait for matching files if sync is incomplete. Dispatch to the exact platform named in the request. Deduplicate using `(run_id, trial_num, attempt_id)`; resuming an unfinished trial can reuse its filenames and model hash while changing its attempt ID.
4. Use the request’s `L_s`, `S_s`, input shape/layout, operators, and input scale and zero point. Follow its relative `feature_manifest`, check its cache fingerprint, and apply its frontend and per-bin training normalization. For INT8 input, round normalized input divided by scale to nearest even, add zero point and clip to [-128, 127]. Time the deployed frontend and inference on the dummy model. Record the board, runtime, thread/memory policy, repetitions, aggregation and energy method in the worker’s measurement records. The later trained model is not a new request.
5. Collect results privately while pending. Keep all ten fields following `measurement_status` empty on the pending row. Publish one terminal update with every available trustworthy metric. Silence from an MCU cannot distinguish RAM exhaustion, a crashed invocation and a disconnected cable. Use host-side compiler diagnostics, uploader exit status, device output and a bounded response timer to classify failures. When the cause is unknown, report `error` and describe what the worker actually observed.
6. On a common filesystem use the existing reporter as below. Keep the original pending snapshot during measurement so the identity check covers the attempt you actually timed. For another language, implement the same fresh-read, identity comparison, exclusive writer lock, whole-file temporary write, flush, replace and read-back checks. Preserve the header, every other row and all NAS-owned fields.

```python
from nas.protocol import Report

report = Report(study_folder, run_id)  # study_folder is a pathlib.Path
pending = report.read()[-1]           # perform steps 2–4 before measuring
# 'result' contains only worker-owned columns, including a terminal status.
report.measurement(pending, result)
```

If the row has been replaced, finalized, or timed out, discard the obsolete result. A duplicate notification after a verified commit needs no write. A worker may retry a transient operation or take repeated timings while the *same* attempt remains active and pending. Publish one aggregate. The protocol has no retry counter, progress heartbeat, post-terminal correction or automatic resampling for measurement errors.

`Report.change` uses `.report.lock` and compares the full expected row before replacing the file. The NAS process separately holds `.host.lock`. Use one NAS host and one dispatching worker per study. Atomic replacement prevents local readers from seeing half a CSV. Separate Google Drive mounts do not share a reliable distributed lock or atomic compare-and-swap. Coordinate the timeout/restart handoff across machines. On a conflicting snapshot, stop that write and reconcile ownership. A late writer overwriting Drive from a stale local copy can destroy newer results.

## Column ownership

| NAS-owned group | Exact columns | Worker use |
|---|---|---|
| Identity and lifecycle | `run_id`, `study_id`, `trial_num`, `attempt_id`, `platform`, `architecture_id`, `model_hash`, `trial_status`, `restart_count` | Read for dispatch and freshness. Platform tokens are `RP2040`, `ESP32-S3`, `Pi4`. Study ID is `joint` or the separate platform. |
| Requested configuration and software estimates | `L_s`, `S_s`, `mel_bins`, `MACs`, `params`, `estimated_ram_bytes`, `violation_ratio`, `penalty_energy_mj` | Use the window/stride in seconds. Leave machine estimates and penalty untouched even if physical memory differs. |
| Training, scoring and finalization | `valid_candidate`, `skipped`, `training_status`, `training_cache_hit`, `val_accuracy_fp32`, `val_accuracy`, `macro_f1`, `test_accuracy`, `test_macro_f1`, `epochs`, `training_time_s`, `total_trial_time_s`, `objective_f1`, `objective_energy_mj`, `training_failure_reason` | NAS writes these after training/measurement. A hardware-terminal row may still have `trial_status=active`. |

### Worker-owned fields

CSV cells are strings on disk. Use decimal numbers with a period, exact case for tokens, and an empty cell for unavailable values. Avoid `NaN`, `null`, `-1`, fabricated zeroes and unit suffixes. Required-for-valid fields may be blank on failure. Optional diagnostics can be blank on success.

| Column | Type and unit | When to write and where it comes from | Backend interpretation |
|---|---|---|---|
| `measurement_status` | enum, unitless | Always set on commit. Worker chooses `valid`, `infeasible` or `error`. NAS initially sets `pending`. | Only these four tokens parse. All except pending are terminal. Only valid can pass feasibility. |
| `RAM_pass` | integer flag, unitless | Required for valid. Write literal `1` for confirmed fit under the board’s complete deployment policy, `0` for confirmed memory failure, blank if unknown. | Use `1` or `0` on the wire. Boolean text `True` and `False` is also accepted case-insensitively. Empty means unconfirmed and cannot qualify a candidate as valid. |
| `peak_ram_bytes` | integer ≥0, bytes | Optional cell and optional column. Supply actual peak for an agreed RAM scope when instrumented. Record scope externally. Leave blank when only a static estimate or a partial component is known. | Diagnostic. NAS does not derive RAM_pass or its penalty ratio from this value. |
| `flash_bytes` | integer ≥0, bytes | Optional. Record known deployed image footprint from build output (or model-file size under the documented Pi policy). Leave blank if unknown. | Diagnostic. Worker enforces the actual partition/device limit; NAS has no flash threshold. |
| `logmel_latency_ms` | finite number ≥0, ms per window | Required for valid. Time the frontend computation on target, excluding the acquisition wait. | One of the two required components of total latency. |
| `inference_latency_ms` | finite number ≥0, ms per window | Required for valid. Time the actual invocation after warm-up. Convert profiler microseconds to milliseconds by dividing by 1000. | Second required latency component. |
| `latency_ms` | finite number ≥0, ms per window | Required for valid. Sum both components using the agreed aggregation. Leave blank if either component is unknown. | Must agree with their sum (`math.isclose`, relative tolerance 1e-5, absolute tolerance 0.01 ms), and be ≤ `1000 * S_s`. |
| `energy_mj` | finite number ≥0, mJ per release window | Required for valid. Integrate power over the stride or apply a calibrated mode model including active and remaining listening/sleep time. Example for two modes: active mW × active seconds + listening mW × listening seconds. | Compared with optional `application.energy_limit_mj`. Used as objective energy only for valid completed candidates. |
| `energy_source` | enum, unitless | Required with energy. `measured` for direct integration, `estimated` for a documented mode model. Blank if no energy. | HIL accepts these two sources. `proxy` is reserved for software proxy mode. |
| `measurement_time_s` | finite number ≥0, seconds | Optional. Use a host monotonic timer for elapsed hardware work on this attempt, including failed work when timed. | Diagnostic duration. Does not set the NAS timeout or contribute to latency or energy. |
| `measurement_failure_reason` | string, unitless | Supply a short stable reason for infeasible/error; blank on success. Examples below. NAS itself uses `timeout` and `dummy_export_error`. | Diagnostic text, no enforced reason-code enum. The status and feasibility checks determine workflow. |

## What the existing profilers can supply

The recorded benchmarks use synthetic input and time invocation. Their `preprocess_us=-1` indicates unavailable frontend timing. Their `fits_stride` uses inference alone. A historical profiler `status=ok` establishes neither complete HIL timing nor energy for a new trial. Measure the actual requested model. The repository contains raw runs, summaries and descriptions of the board-specific benchmark tooling.

| Platform | Available evidence | Mapping and limits |
|---|---|---|
| RP2040 (Nano RP2040 Connect) | Serial `invoke_us`, median/p95, build-summary program flash and static RAM, runtime TFLM arena used after allocation | Median µs / 1000 can supply inference ms under a median policy. Program flash includes sketch, runtime and model. Static RAM already includes the reserved arena. Neither static allocation nor arena use alone measures total runtime peak including stack, heap and frontend. |
| ESP32-S3 (XIAO) | Invocation timings, build-summary program flash/static DRAM, actual arena use and placement | Compare program bytes with the configured app partition. The recorded runs used internal SRAM with PSRAM disabled. Apply the current allocation policy and avoid adding arena use to static DRAM a second time. |
| Pi4 | LiteRT invocation timings, thread/delegate configuration, model file size, sampled peak process RSS increase over baseline | `flash_bytes` in the benchmark is the TFLite file size. Its `static_ram_bytes` is RSS growth, with sampling and baseline limitations. Only report that value as a peak if the agreed scope explicitly uses that definition. |

All three lack measured per-window energy and timed log-mel in the supplied runs. A complete valid result needs additional frontend timing and either energy instrumentation or an appropriate energy model. If those are unavailable, publish the known values with the corresponding error. See the [RP2040](profiling/rp2040/README.md), [ESP32-S3](profiling/esp32s3/README.md) and [Pi4](profiling/rpi4/README.md) profiling records.

## Classifying a completed attempt

For every case below, preserve known scoped metrics in their own cells, write worker elapsed time if known, and leave other unknown hardware cells empty. These rules and the field table together specify the update even if the device returns no bytes. Reason strings below are worker conventions supported by the existing text field.

| Observation | Terminal status / reason | RAM and metric handling |
|---|---|---|
| Successful deployment, complete measurements and constraints satisfied | `valid` / blank | RAM_pass=1; provide both times, sum, energy and source. Optional memory footprints may be blank. |
| Confirmed RAM or arena overflow under board policy | `infeasible / ram_limit` | RAM_pass=0; retain any known flash/peak. An arbitrary build or invoke failure does not establish overflow. |
| Linker or partition reports image too large | `infeasible / flash_limit` | Supply known image bytes. RAM_pass blank unless independently established. |
| Compilation fails, cause unresolved or toolchain unavailable | `error / compile_error` | No device metrics expected. Classify a proven resource limit or unsupported op by its specific cause instead. |
| Deployment/upload/flashing fails | `error / deployment_error` | Preserve reliable build footprint. Leave unobserved runtime metrics blank. |
| Invocation fails or device resets | `error / inference_error` | Keep confirmed fit and any completed frontend timing. Leave failed invocation, sum and unavailable energy blank. |
| Verified unsupported architecture, kernel or operator on selected backend | `infeasible / unsupported_operator` | RAM_pass blank unless tested. No inference or energy required. |
| Worker observes its own bounded operation timeout | `error / device_timeout` | Commit only while the captured attempt is still pending. If NAS times out first, NAS writes `error / timeout`; discard late results. |
| USB, serial, SSH or transport failure | `error / connection_error` | No numeric device output required. Host elapsed time may be known. |
| Partial success, required metric unavailable | `error / missing_frontend_latency` or `error / missing_energy` | Keep trustworthy measurements; omit unknown totals/source. Missing only optional diagnostics still permits valid. |
| Invalid, nonfinite, negative or inconsistent readings | `error / invalid_measurement` | Drop invalid values; retain independent valid components. No special numeric sentinel. |
| Measured latency or energy exceeds its limit | `infeasible / latency_limit` or `infeasible / energy_limit` | Keep actual measurements, including the violating value and its units/source. |

## Effect on NAS

NAS starts training concurrently. It checks the CSV before training and at epoch boundaries. With `skip_training=true`, an observed failed feasibility check skips training before epoch 1 or stops it at the next boundary. With `skip_training=false`, training can complete and produce real validation/test metrics despite the failed measurement. Normal early stopping and the training cache also apply. Once training has ended, NAS waits for any still-pending measurement up to `measurement_timeout_s` (default 120 seconds). A timeout does not undo completed epochs.

Only a feasible result **and** completed training/INT8 evaluation yields `valid_candidate=1`. NAS maximizes validation macro-F1 and minimizes the reported window energy. Measurement errors and malformed or insufficient telemetry finalize the slot as Optuna FAIL with blank objectives and no constraint observation. A training or evaluation failure also yields FAIL unless an independent hardware constraint is confirmed. A proven hardware violation yields constrained COMPLETE even if training was skipped or failed. The host sets the final penalty after receiving the terminal row. Let `r = estimated_ram_bytes / (1024 * ram_platform_kib[platform])`. The estimate sums live INT8 activation bytes, configured fixed overhead and, when weights reside in RAM, the exported model size as the backend’s weight-size estimate. While pending, the host uses the estimate for a provisional fit and the proxy uses it for its RAM decision. HIL requests still go to the board even when the estimate exceeds the reference. A terminal RAM pass overrides that estimate for the RAM decision. Latency, energy, measurement status and training completion remain independent requirements.

For explicit RAM failure the host sets `violation_ratio = max(1.01, r)`, objective F1 to zero and objective energy to `2 * E_ref * violation_ratio`. The floor is a scoring convention. For the RAM-overflow example below, the worker snapshot still shows the provisional ratio 0.9493511. NAS finalization writes ratio 1.01 and energy 15150 mJ (7500 mW, 1 s). Other confirmed constraint violations retain the generic penalty `E_ref * (2 + r)`. An empty RAM flag on timeout leaves RAM unconfirmed. The host uses the explicit energy reference in mJ or derives E_ref from the largest selected platform power times stride; mW × s gives mJ. Raw metrics stay separate from objectives and only valid candidates enter the feasible Pareto front.

## Complete CSV examples

Each block is a separate **one-row alternative** for the same pending request from the shipped sample. The identity, estimates and restart count come from that request. All measurement values below are illustrative. These snapshots show a terminal hardware result before NAS finalizes training and objectives. The timeout block shows the host’s own timeout write. Never concatenate the alternatives or replace a live report with an example.

### Successful measurement

```csv
run_id,study_id,trial_num,attempt_id,platform,architecture_id,L_s,S_s,mel_bins,MACs,params,model_hash,estimated_ram_bytes,violation_ratio,penalty_energy_mj,trial_status,measurement_status,RAM_pass,peak_ram_bytes,flash_bytes,logmel_latency_ms,inference_latency_ms,latency_ms,energy_mj,energy_source,measurement_time_s,measurement_failure_reason,valid_candidate,skipped,training_status,training_cache_hit,val_accuracy_fp32,val_accuracy,macro_f1,test_accuracy,test_macro_f1,epochs,training_time_s,total_trial_time_s,objective_f1,objective_energy_mj,training_failure_reason,restart_count
deef3621-f8ea-49f5-8dec-8834ea2fbf06,RP2040,1,231b60a3-5283-4aa2-bf4b-2469a979166f,RP2040,c1f819c0e5e1366b1abe6e53cc6aa04f5daa60d30fafebb2134fd44500e45af5,1.0,1.0,64,1400320,2319,7ff9dae097f5d70bab04664df698e5d283e538e65726fed17a424bb29a3c3d3a,213604,0.9493511111111111,22120.13333333333,active,valid,1,,350000,55,145,200,60,estimated,8.2,,,,,,,,,,,,,,,,,0
```

### RAM overflow

```csv
run_id,study_id,trial_num,attempt_id,platform,architecture_id,L_s,S_s,mel_bins,MACs,params,model_hash,estimated_ram_bytes,violation_ratio,penalty_energy_mj,trial_status,measurement_status,RAM_pass,peak_ram_bytes,flash_bytes,logmel_latency_ms,inference_latency_ms,latency_ms,energy_mj,energy_source,measurement_time_s,measurement_failure_reason,valid_candidate,skipped,training_status,training_cache_hit,val_accuracy_fp32,val_accuracy,macro_f1,test_accuracy,test_macro_f1,epochs,training_time_s,total_trial_time_s,objective_f1,objective_energy_mj,training_failure_reason,restart_count
deef3621-f8ea-49f5-8dec-8834ea2fbf06,RP2040,1,231b60a3-5283-4aa2-bf4b-2469a979166f,RP2040,c1f819c0e5e1366b1abe6e53cc6aa04f5daa60d30fafebb2134fd44500e45af5,1.0,1.0,64,1400320,2319,7ff9dae097f5d70bab04664df698e5d283e538e65726fed17a424bb29a3c3d3a,213604,0.9493511111111111,22120.13333333333,active,infeasible,0,,350000,,,,,,3.1,ram_limit,,,,,,,,,,,,,,,,0
```

### Flash overflow

```csv
run_id,study_id,trial_num,attempt_id,platform,architecture_id,L_s,S_s,mel_bins,MACs,params,model_hash,estimated_ram_bytes,violation_ratio,penalty_energy_mj,trial_status,measurement_status,RAM_pass,peak_ram_bytes,flash_bytes,logmel_latency_ms,inference_latency_ms,latency_ms,energy_mj,energy_source,measurement_time_s,measurement_failure_reason,valid_candidate,skipped,training_status,training_cache_hit,val_accuracy_fp32,val_accuracy,macro_f1,test_accuracy,test_macro_f1,epochs,training_time_s,total_trial_time_s,objective_f1,objective_energy_mj,training_failure_reason,restart_count
deef3621-f8ea-49f5-8dec-8834ea2fbf06,RP2040,1,231b60a3-5283-4aa2-bf4b-2469a979166f,RP2040,c1f819c0e5e1366b1abe6e53cc6aa04f5daa60d30fafebb2134fd44500e45af5,1.0,1.0,64,1400320,2319,7ff9dae097f5d70bab04664df698e5d283e538e65726fed17a424bb29a3c3d3a,213604,0.9493511111111111,22120.13333333333,active,infeasible,,,18000000,,,,,,2.4,flash_limit,,,,,,,,,,,,,,,,0
```

### Compilation failure

```csv
run_id,study_id,trial_num,attempt_id,platform,architecture_id,L_s,S_s,mel_bins,MACs,params,model_hash,estimated_ram_bytes,violation_ratio,penalty_energy_mj,trial_status,measurement_status,RAM_pass,peak_ram_bytes,flash_bytes,logmel_latency_ms,inference_latency_ms,latency_ms,energy_mj,energy_source,measurement_time_s,measurement_failure_reason,valid_candidate,skipped,training_status,training_cache_hit,val_accuracy_fp32,val_accuracy,macro_f1,test_accuracy,test_macro_f1,epochs,training_time_s,total_trial_time_s,objective_f1,objective_energy_mj,training_failure_reason,restart_count
deef3621-f8ea-49f5-8dec-8834ea2fbf06,RP2040,1,231b60a3-5283-4aa2-bf4b-2469a979166f,RP2040,c1f819c0e5e1366b1abe6e53cc6aa04f5daa60d30fafebb2134fd44500e45af5,1.0,1.0,64,1400320,2319,7ff9dae097f5d70bab04664df698e5d283e538e65726fed17a424bb29a3c3d3a,213604,0.9493511111111111,22120.13333333333,active,error,,,,,,,,,1.2,compile_error,,,,,,,,,,,,,,,,0
```

### NAS measurement timeout

```csv
run_id,study_id,trial_num,attempt_id,platform,architecture_id,L_s,S_s,mel_bins,MACs,params,model_hash,estimated_ram_bytes,violation_ratio,penalty_energy_mj,trial_status,measurement_status,RAM_pass,peak_ram_bytes,flash_bytes,logmel_latency_ms,inference_latency_ms,latency_ms,energy_mj,energy_source,measurement_time_s,measurement_failure_reason,valid_candidate,skipped,training_status,training_cache_hit,val_accuracy_fp32,val_accuracy,macro_f1,test_accuracy,test_macro_f1,epochs,training_time_s,total_trial_time_s,objective_f1,objective_energy_mj,training_failure_reason,restart_count
deef3621-f8ea-49f5-8dec-8834ea2fbf06,RP2040,1,231b60a3-5283-4aa2-bf4b-2469a979166f,RP2040,c1f819c0e5e1366b1abe6e53cc6aa04f5daa60d30fafebb2134fd44500e45af5,1.0,1.0,64,1400320,2319,7ff9dae097f5d70bab04664df698e5d283e538e65726fed17a424bb29a3c3d3a,213604,0.9493511111111111,22120.13333333333,active,error,,,,,,,,,,timeout,,,,,,,,,,,,,,,,0
```

### Partial measurement, energy unavailable

```csv
run_id,study_id,trial_num,attempt_id,platform,architecture_id,L_s,S_s,mel_bins,MACs,params,model_hash,estimated_ram_bytes,violation_ratio,penalty_energy_mj,trial_status,measurement_status,RAM_pass,peak_ram_bytes,flash_bytes,logmel_latency_ms,inference_latency_ms,latency_ms,energy_mj,energy_source,measurement_time_s,measurement_failure_reason,valid_candidate,skipped,training_status,training_cache_hit,val_accuracy_fp32,val_accuracy,macro_f1,test_accuracy,test_macro_f1,epochs,training_time_s,total_trial_time_s,objective_f1,objective_energy_mj,training_failure_reason,restart_count
deef3621-f8ea-49f5-8dec-8834ea2fbf06,RP2040,1,231b60a3-5283-4aa2-bf4b-2469a979166f,RP2040,c1f819c0e5e1366b1abe6e53cc6aa04f5daa60d30fafebb2134fd44500e45af5,1.0,1.0,64,1400320,2319,7ff9dae097f5d70bab04664df698e5d283e538e65726fed17a424bb29a3c3d3a,213604,0.9493511111111111,22120.13333333333,active,error,1,,350000,55,145,200,,,8.2,missing_energy,,,,,,,,,,,,,,,,0
```

### Hardware communication failure

```csv
run_id,study_id,trial_num,attempt_id,platform,architecture_id,L_s,S_s,mel_bins,MACs,params,model_hash,estimated_ram_bytes,violation_ratio,penalty_energy_mj,trial_status,measurement_status,RAM_pass,peak_ram_bytes,flash_bytes,logmel_latency_ms,inference_latency_ms,latency_ms,energy_mj,energy_source,measurement_time_s,measurement_failure_reason,valid_candidate,skipped,training_status,training_cache_hit,val_accuracy_fp32,val_accuracy,macro_f1,test_accuracy,test_macro_f1,epochs,training_time_s,total_trial_time_s,objective_f1,objective_energy_mj,training_failure_reason,restart_count
deef3621-f8ea-49f5-8dec-8834ea2fbf06,RP2040,1,231b60a3-5283-4aa2-bf4b-2469a979166f,RP2040,c1f819c0e5e1366b1abe6e53cc6aa04f5daa60d30fafebb2134fd44500e45af5,1.0,1.0,64,1400320,2319,7ff9dae097f5d70bab04664df698e5d283e538e65726fed17a424bb29a3c3d3a,213604,0.9493511111111111,22120.13333333333,active,error,,,,,,,,,4.2,connection_error,,,,,,,,,,,,,,,,0
```

## Interface limits and proposed extension

The schema supports four measurement states. It has no structured failure stage, retryability flag, dedicated flash-fit flag, board-specific memory-scope field or terminal “partial” state. The worker must use diagnostic reason text and empty cells to preserve those distinctions. The host checks RAM_pass, timing and energy for validity. It does not cross-check reported peak or flash bytes against physical limits, validate the optional duration, or schedule retries based on reason text. Multiple failed causes cannot be queried as separate fields.

**Proposed for a future protocol revision:** agree on a versioned diagnostic vocabulary with stage, cause, retryability and metric scope. If a future scheduler needs automatic retries, define ownership, attempt limits and stale-result handling before adding fields. The parser accepts the documented header or that same header with only `peak_ram_bytes` omitted; implement the current worker using the existing fields.

**Implementation references:** [CSV states, ownership, atomic updates and constraints](nas/protocol.py), [request publication, timeout and objective assignment](nas/run.py), [training cancellation](nas/train.py), [feasible-front analysis](nas/analysis.py), [hardware integration guide](Hardware_Integration_Guide.md), [measurement-only sample](deployment/sample_64/README.md).
