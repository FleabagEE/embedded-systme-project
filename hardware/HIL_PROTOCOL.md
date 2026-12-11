# Host–worker protocol for HIL NAS

The NAS host proposes an architecture and board, trains the model and reports the objectives to Optuna. One worker polls the shared run directory and returns a measurement for the dummy INT8 model. This interface describes objective policy v3 and the CREST worker pinned at `52ac715`. For board setup and launch commands, see the [reproduction guide](../REPRODUCING.md) and [hardware guide](README.md).

## One request, from publication to finalization

1. Read `config.txt` in the shared run directory. The worker handles studies with `settings.environment.measurement: HIL`. Colab uses `<output_root>/<run_name>/`. Local runs use `communications/<run_name>/`. Proxy mode fills in the measurement on the host.
2. The host writes the active row to `report.csv`, writes `trial_NNN_dummy.tflite`, then publishes `trial_NNN_config.json` last. NNN is the one-based global slot, padded to at least three digits. Only the last row can be active. Dispatch requires both `trial_status=active` and `measurement_status=pending`; the remaining hardware fields are empty. A dummy export failure can produce an error row without a usable model.
3. The worker matches `run_id`, `trial_num`, `attempt_id`, `platform`, `mel_bins` and `architecture_id` between request and row. SHA-256 of the file must equal both JSON `dummy_sha256` and CSV `model_hash`. It also checks the shared feature manifest and cache fingerprint. Files can arrive out of order through Drive. The worker polls again for missing or mismatched request files and dispatches only to the named board.
4. The worker benchmarks the dummy, assembles the available measurements locally and calls the host protocol’s `Report.measurement(initial, updates)` once for the captured pending attempt. The worker maintains a local journal. The tuple `(run_id, trial_num, attempt_id)` distinguishes a new attempt from a duplicate notification. A trained model or updated result row never triggers another request.
5. The host may train concurrently. With `skip_training` enabled it checks for a terminal, unsuccessful measurement before fitting and at epoch boundaries. With skipping disabled it can retain real training metrics even for an infeasible model. A verified training-cache hit reuses the trained artifact and incurs zero fresh epochs. The board measurement still applies to the current attempt.
6. If measurement remains pending, the host waits until the recorded training-end time plus `measurement_timeout_s`, polling at the configured interval. At expiry it attempts a guarded `error / timeout` commit. If a terminal result won the race, the host uses it. The host records the outcome in its journal and finalizes the CSV row. Each finalized slot, including FAIL, consumes budget.

### Input and frontend

The request specifies window length `L_s`, release period `S_s` (seconds), architecture, input shape, dtype, layout and quantization. The manifest path is relative to the run folder, normally `features_<mel_bins>/manifest.json`. At 16 kHz the window has `16000 × L_s` samples. Centred frames with hop 160 give `1 + floor(samples / 160)` time steps. Input layout is NHWC, with shape `[1, frames, mel_bins, 1]`. The reported runs used 64 and 128 mel bins.

For each bin the host normalises log-mel values with `(value − mean) / (std + epsilon)`, using training-fold statistics from the manifest (epsilon 1e−8, no standard-deviation clipping). For an INT8 input, round the normalised value divided by the model scale to nearest even, add the zero point and clip to [−128, 127]. The worker checks the dummy model’s actual input scale and zero point against the request and prepares the board normalization tables. The host records the calibration digest and checks input parameters against its per-cache reference. A completed trained export has separate input metadata at the request’s `trained_input_metadata` path. For a deployment-only example see the [64-mel sample](../deployment/sample_64/README.md).

## CSV schema and ownership

The host creates this header in order. Readers also accept the same sequence with only `peak_ram_bytes` omitted. Empty cells denote unavailable values. Quality metrics are fractions in [0, 1]. Platform names on the wire are `RP2040`, `ESP32-S3` and `Pi4`.

```csv
run_id,study_id,trial_num,attempt_id,platform,architecture_id,L_s,S_s,mel_bins,MACs,params,model_hash,estimated_ram_bytes,violation_ratio,penalty_energy_mj,trial_status,measurement_status,RAM_pass,peak_ram_bytes,flash_bytes,logmel_latency_ms,inference_latency_ms,latency_ms,energy_mj,energy_source,measurement_time_s,measurement_failure_reason,valid_candidate,skipped,training_status,training_cache_hit,val_accuracy_fp32,val_accuracy,macro_f1,test_accuracy,test_macro_f1,epochs,training_time_s,total_trial_time_s,objective_f1,objective_energy_mj,training_failure_reason,restart_count
```

The worker owns the eleven consecutive fields from `measurement_status` through `measurement_failure_reason` during a pending HIL request. The host initializes those fields and also writes them for proxy, timeout or export failure. The host owns all other columns, including identifiers, stage estimates, training metrics, objective pair, restart count and finalization. Only the host appends or replaces a trial row.

| Worker field | Meaning on the wire |
|---|---|
| `measurement_status` | Host initializes `pending`. A terminal update is `valid`, `infeasible` or `error`. |
| `RAM_pass` | Confirmed fit = 1, confirmed RAM failure = 0, unknown = empty. The host also accepts case-insensitive boolean text. |
| `peak_ram_bytes`, `flash_bytes` | Optional byte counts. Peak RAM scope differs by backend. The worker normally leaves peak RAM blank in the CSV and journals available measurements. |
| `logmel_latency_ms` | Measured frontend time per window from the worker's table for the board, thread count, mel resolution and window length. Excludes audio acquisition. |
| `inference_latency_ms` | On-board invocation time in milliseconds. The published runs used the median of ten timed invocations after three warm-ups. |
| `latency_ms` | Frontend plus inference time. Host tolerance for their sum is 0.01 ms absolute or 1e−5 relative. |
| `energy_mj`, `energy_source` | Energy per release period in mJ. The worker combines inference time and mode power. HIL accepts `measured` or `estimated`. In the reported runs the measured label reflects ESP32-S3 power calibration; individual trials were not metered. Software proxy uses `proxy`. |
| `measurement_time_s` | Elapsed worker time in seconds, including deployment work when timed. |
| `measurement_failure_reason` | Empty on success. Records the cause when known, for example `ram_limit`, `flash_limit`, `latency_limit`, `energy_limit`, `connection_error` or `timeout`. |

## Feasibility and Optuna outcomes

While pending, the host estimates RAM fit from live activations, runtime overhead and RAM-resident weights. A HIL request can proceed even above this estimate. For a terminal valid or infeasible measurement, the explicit RAM verdict determines fit. Missing peak RAM has no effect on acceptance or scoring.

| Evidence under policy v3 | Host outcome |
|---|---|
| `valid`, confirmed RAM fit, finite nonnegative consistent latency within `1000 × S_s`, finite nonnegative energy with accepted source and within any configured cap, and completed training with required metrics | Feasible COMPLETE. Maximise validation INT8 macro-F1 and minimise reported energy. |
| Confirmed RAM failure, confirmed `infeasible` with reason `flash_limit` or `unsupported_operator`, or a verified latency or energy limit violation | Constrained COMPLETE, objective F1 = 0 and penalty energy. A proven resource violation can be scored even with incomplete training. |
| Worker `error`, timeout, unconfirmed infeasibility, or missing evidence needed for a feasible result | FAIL with blank objectives. An unrelated deployment or transport error does not establish RAM overflow. A training/export failure without an independent confirmed constraint also yields FAIL. |

For penalties let `r = estimated_ram_bytes / (1024 × ram_platform_kib[platform])` (fallback 1 when the estimate is absent). A confirmed RAM failure receives `2 × E_ref × max(1.01, r)` mJ. The floor is a penalty convention. Other confirmed violations receive `E_ref × (2 + r)` mJ. The run-wide reference is the configured positive energy reference or the largest selected platform power in mW times stride in seconds. Historical reports are evaluated under their saved policy. The worker leaves estimates, penalties and objectives to the host.

## Stale results, restart and locking

The worker’s CSV sink passes only hardware fields through the host’s own protocol module. It rejects stale or replaced attempts. The reporter checks the expected row and finalized prefix, uses a local advisory lock, writes and flushes a temporary file, replaces the CSV and verifies the resulting snapshot. A terminal row belongs to its original attempt. Discard a late measurement when the row is finalized, timed out or replaced.

Use one active host and one worker for a run. Local locks on different Drive mounts do not form a distributed lock. On conflicting copies reconcile the shared state before restarting. With resume enabled the host replays committed outcomes. An unfinished proposal may reuse the slot and filenames with a new attempt ID and restart its training. A host restart can change subsequent proposals. See the [host implementation](../nas/run.py), [CSV and outcome rules](../nas/protocol.py), [training checks](../nas/train.py) and [pinned worker implementation](https://github.com/FleabagEE/crest/blob/52ac715/src/crest/hil_worker.py).
