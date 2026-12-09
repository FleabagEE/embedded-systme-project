# Hardware integration guide — Platform-Aware Audio NAS

## Window and cadence contract

For each attempt, check `audio_samples = 16000 * L_s`, `time_frames = 1 + floor(audio_samples/160)` (centered FFT 512), and interpreter input `[1, time_frames, mel_bins, 1]`. Legacy one-second requests can derive the sample count from `frontend.L_s` and the frame count from `frontend.frames`. Apply that cache's per-bin mean, standard deviation and epsilon before quantizing with this model's scale and zero point.

Acquire L seconds for the first prediction and release every S seconds thereafter. For S<L retain the overlapping samples in a rolling buffer; for S>L skip the gap between windows. Measure frontend and inference computation for the full requested input, excluding initial audio acquisition wait. Compare their summed milliseconds with `1000*S_s`. Integrate energy over the agreed release period, including listening/idle time, and identify measured versus estimated energy. Over-deadline work cannot sustain that cadence. Check the actual allocation, including live PCM, FFT/log-mel buffers and arena; the host estimate assumes only extra PCM16 capacity beyond one second plus the actual graph and baseline overhead.

Verify supported input lengths, mel sizes, buffering and timing with the selected worker before a HIL campaign. This protocol has no machine-readable capability handshake. If the requested frontend or cadence is unsupported, return terminal `error` with reason `unsupported_frontend_configuration`; leave RAM_pass empty unless allocation was independently verified. Never substitute a one-second frontend or classify an unsupported configuration as a RAM overflow.


Audience: hardware measurement partner. This is the host/hardware interface contract, not a request to rewrite firmware. The NAS host runs in Colab; the hardware worker runs on the computer connected to RP2040, ESP32-S3 and Raspberry Pi 4. The NAS host handles training and Optuna. Your worker only receives a dummy INT8 model and returns hardware measurements. Both sides use the same `report.csv`.

## 1. Setup and paths

Shared Google Drive run folder: `/content/drive/MyDrive/EmbeddedSystem/CREST/XXX/` on Colab. On the hardware computer, configure the equivalent synchronized folder (do not use the literal Colab path on your computer). `XXX` is the run name agreed with the host. For local testing, the shared folder is `<repo>/communications/XXX/`. Use one worker per run, dispatch to the selected board, and keep the worker running while NAS runs. Only one trial is active at a time. Proxy runs do not need the hardware worker.

Example folder:

```text
XXX/
  config.txt
  report.csv
  trial_001_config.json
  trial_001_dummy.tflite
  trial_001_trained.tflite  # optional, written later by host
  trial_002_config.json
  trial_002_dummy.tflite
  ...
```

Host also keeps search state and training cache; hardware should ignore them. Do not edit config.txt, architecture JSON, model files or Optuna state. No per-trial result JSON is required. Never watch trained TFLite files as new measurement requests.

## 2. Worker loop

1. Read `config.txt` and `report.csv` to discover active run. Poll approximately every 2 seconds (configurable).
2. Find a row with `trial_status=active` and `measurement_status=pending`. Read its matching `trial_NNN_config.json` only when present. The host publishes JSON after initializing the CSV row and completing dummy export.
3. Match `run_id`, `trial_num`, `attempt_id`, platform, and SHA256 of the dummy TFLite against JSON and CSV. If Drive has not synchronized all files, retry; never benchmark an incomplete or stale model. Deduplicate by `(run_id, trial_num, attempt_id)`.
4. Dispatch to the exact selected board. Check operator support, build/flash/load, memory fit and latency. Use the supplied mel bins, window L, stride S and input tensor layout/quantization. Perform cadenced measurement with release period S. Return combined log-mel + inference time and per-window energy. Do not wait for trained model.
5. When measurements finish (or a genuine failure occurs), reread the latest CSV. Confirm row still active and pending, same attempt ID and hash. Update only hardware columns in one logical write, setting terminal measurement_status with metrics. Verify row read-back. If expired/finalized or replaced by a new attempt, discard old result; no overwrite.
6. Continue polling for next trial. Host trains concurrently and may stop at the next epoch boundary when result is infeasible/error. If training completes first, host waits at most 120 seconds, then writes timeout/error and moves on. The timeout starts AFTER training ends, not when dummy appears. A canceled/resumed attempt may therefore be stale even if its physical measurement finishes later.

## 3. Request JSON example (illustrative, not actual measurements)

```json
{
  "run_id": "example-run",
  "trial_num": 1,
  "attempt_id": "example-attempt-1",
  "platform": "RP2040",
  "L_s": 1.0,
  "S_s": 1.0,
  "mel_bins": 64,
  "architecture": [
    {"blocks": 1, "conv": "DW", "kernel": [3,3], "width": 16},
    {"blocks": 2, "conv": "SC", "kernel": [5,1], "width": 24},
    {"blocks": 1, "conv": "IR2", "kernel": [1,5], "width": 32}
  ],
  "MACs": 123456,
  "params": 1234,
  "input_shape": [1,101,64,1],
  "input_layout": "NHWC",
  "input_dtype": "int8",
  "input_quantization": {"scale": 0.1, "zero_point": 0},
  "output_quantization": {"scale": 0.00390625, "zero_point": -128},
  "class_order": ["air_conditioner", "car_horn", "children_playing", "dog_bark", "drilling", "engine_idling", "gun_shot", "jackhammer", "siren", "street_music"],
  "frontend_fingerprint": "example-only",
  "dummy_sha256": "example-only",
  "estimated_ram_bytes": 90000,
  "energy_limit_mj": null
}
```

The actual model/JSON defines shape and quantization. Example MACs/parameters/quantization above are placeholders. Do not hardcode 101 frames or 64 mel; verify actual frontend. Kernel axes are time then frequency. Stage types are SC=Conv2D, DW=depthwise+pointwise, IR2/IR4=inverted residual with expansion factor 2/4. Verify your runtime supports these operators, including ADD residual, max pool, global average pool and softmax.

### Frontend and INT8 input contract

The current board frontend uses 64 mel bins. Resolve the request's `feature_manifest` relative to the run directory (normally `features_64/manifest.json`). Check the manifest's `cache_fingerprint` against the request. The manifest contains the complete frontend settings, fold split, class order, source fingerprint, cache file checksums, and float32 per-bin `mean` and `std` arrays computed over all time frames of the training-fold log-mel crops before standardization. For each frame and mel bin, compute `(log_mel - mean[bin]) / (std[bin] + epsilon)`. The epsilon is 1e-8 and `std_clipping: null` indicates that the denominator uses the recorded standard deviation plus epsilon directly. Arrange features in NHWC order with time before mel.

For the dummy model use `input_dtype`, `input_shape`, and `input_quantization.scale` and `zero_point` from the immutable request. Quantize normalized values using `clip(round_to_nearest_even(value / scale) + zero_point, -128, 127)`. The host reads these fields from the allocated interpreter. It calibrates each model with the same 200 training rows for that cache and records their byte digest as `calibration_sha256`. A run retains the first input parameters for each cache as `input_reference` and warns on scale or zero-point drift. Always use the parameters of the model being invoked.

For trained-model comparison read the attempt-specific file named by `trained_input_metadata` after training completes. Match its attempt ID and model SHA256 before using its `input` parameters. This file can be absent for canceled or pending training. Only the dummy request triggers measurement. `dense_flag_supported` records converter support for the Dense-only switch. The host verifies that each FullyConnected INT8 weight tensor has one positive scale and one zero point equal to zero. Convolutions retain the converter's per-channel quantization.

The [standalone hardware integration package](deployment/sample_64/README.md) includes a lightweight depthwise model for each board and a shared manifest from the real UrbanSound8K training folds. Run its driver against a fresh worker directory to test the production row → dummy → request publication order. Only trial 001 is initially pending in the packaged report. The example CSV contains simulated values. For deployment, use the manifest and input parameters referenced by the current request.

## 4. Measurement definition and units

| Field | Required meaning |
|---|---|
| `RAM_pass` | 1 if actual backend memory/arena allocation fits policy; 0 if confirmed memory failure; blank if unknown |
| `peak_ram_bytes` | Optional column. Actual peak RAM in bytes if available; document what it includes; not KB or estimator |
| `flash_bytes` | Actual model/firmware flash footprint, bytes, if available; document scope |
| `logmel_latency_ms` | Frontend computation time in ms, excluding acquisition wait |
| `inference_latency_ms` | Model inference active time in ms |
| `latency_ms` | Sum of log-mel and inference ms; must be <=1000*S_s to pass |
| `energy_mj` | Energy per release window, in mJ, including relevant active/listening/sleep modes, not watts, not CNN-only energy |
| `energy_source` | `measured` for directly integrated per-window power; `estimated` for calibrated/datasheet mode model; `proxy` reserved for software smoke tests |
| `measurement_time_s` | Wall-clock duration of hardware work, seconds |
| `measurement_status` | `pending`, `valid`, `infeasible`, or `error` |
| `measurement_failure_reason` | Machine-readable reason; blank for successful valid result |

Use agreed board configuration, runtime, repetitions, power calibration and aggregation (e.g. mean of 10 valid executions, record method in run documentation). Document clock, software/runtime version, threading on Pi, PSRAM use, memory scope, input data, and whether energy is measured or modeled. Report actual values even for failed constraints where available. P5 calls for log-mel and inference together, energy per window. S is release period, not duration of model inference. Energy limit defaults to none. Do not treat estimated penalty RAM references as actual board limits; use your backend's real arena/static RAM/flash policy. P5 mentions RP2040 static RAM 225000 bytes as initial policy, confirm with host. If actual peak RAM is unavailable but allocation/fit is verified, report RAM_pass and blank peak_ram_bytes.

For S=L=1s, P5's mode-energy approximation is E_mJ=P_active_mW*t_active_s+P_listen_mW*(S_s-t_active_s), provided phases do not overlap or double count. Use your existing streaming frontend energy model if applicable, and document phases. Never fabricate values for missing metrics. If latency or RAM passes but energy cannot be obtained, report error, since energy is required for the objective. Distinguish confirmed unsupported operator/model-build incompatibility (infeasible) from transient toolchain/connection failures (error).

## 5. CSV schema and ownership

Host creates header and row before publishing model. Use the following column order. Readers also accept this order with only `peak_ram_bytes` omitted. Both sides preserve every column and all other rows. Empty field means unknown/not available. Do not use 0 for missing raw values. Fractions (F1/accuracy) use 0–1. All IDs are strings except trial_num (1-based). Status tokens lowercase. No extra rows from hardware.

```csv
run_id,study_id,trial_num,attempt_id,platform,architecture_id,L_s,S_s,mel_bins,MACs,params,model_hash,estimated_ram_bytes,violation_ratio,penalty_energy_mj,trial_status,measurement_status,RAM_pass,peak_ram_bytes,flash_bytes,logmel_latency_ms,inference_latency_ms,latency_ms,energy_mj,energy_source,measurement_time_s,measurement_failure_reason,valid_candidate,skipped,training_status,training_cache_hit,val_accuracy_fp32,val_accuracy,macro_f1,test_accuracy,test_macro_f1,epochs,training_time_s,total_trial_time_s,objective_f1,objective_energy_mj,training_failure_reason,restart_count
```

| Owner | Columns |
|---|---|
| Hardware worker only (except host proxy/timeout) | `measurement_status`, `RAM_pass`, `peak_ram_bytes`, `flash_bytes`, `logmel_latency_ms`, `inference_latency_ms`, `latency_ms`, `energy_mj`, `energy_source`, `measurement_time_s`, `measurement_failure_reason` |
| Host only | All other columns including identifiers, model hash, estimated RAM, penalty, trial status, training, objective, valid_candidate and skipped |

Host writes `trial_status=active` initially, `finalized` once objective/history committed. Measurement status begins `pending`; hardware writes one terminal update. Host may write `error` with reason `timeout` if pending after its wait. Host may reset unfinished row on resume with new attempt ID. Hardware must never change identifiers, set valid_candidate, set skipped, write objectives, or append rows. Host status `skipped=1` means hardware-induced cancellation/pre-training skip, not regular validation early stopping or cache hit. `epochs` counts actual training epochs this attempt. Host applies all final feasibility checks even if hardware status says valid.

### Example hardware-owned fields only

These are illustrative, not benchmark data; update the existing full row, not a separate CSV.

| Case | measurement_status | RAM_pass | latency_ms | energy_mj | measurement_failure_reason |
|---|---|---:|---:|---:|---|
| Fits and within deadline | valid | 1 | 480 | 95 | (blank) |
| Too slow | infeasible | 1 | 1150 | 110 | latency_limit |
| Arena allocation fails | infeasible | 0 | (blank) | (blank) | ram_limit |
| Unsupported model operator | infeasible | (blank) | (blank) | (blank) | unsupported_operator |
| USB/SSH disconnected | error | (blank) | (blank) | (blank) | connection_error |
| Host timeout | error | (blank) | (blank) | (blank) | timeout |

Fill all available raw metrics, including separate latency components; never write penalty energy into energy_mj. For confirmed RAM failure the objective is F1 zero and energy `2 * E_ref * max(1.01, r)` mJ, where `r = estimated_ram_bytes / (1024 * ram_platform_kib[platform])`. The 1.01 floor sets the penalty when the estimate understates a confirmed failure. Other confirmed hardware violations retain `E_ref * (2 + r)`. The effective reference E_ref (mJ) is the positive `application.energy_reference_mj` override or, with null, the maximum **selected** platform power (mW) times stride (s). Penalties and normalized hypervolume use this same study-wide reference. A terminal `RAM_pass=1` confirms fit even above the estimated limit; `0` confirms failure, and an empty flag leaves fit unknown. Measurement errors and malformed or insufficient telemetry finalize the slot as Optuna FAIL with blank objectives and no constraint observation. A training or evaluation failure also yields FAIL unless an independent hardware constraint is confirmed. A proven hardware violation yields constrained COMPLETE even if training was skipped or failed. NAS owns finalization.

## 6. Shared CSV safety — important

Google Drive sync is not a distributed database. Both processes must implement identical ownership and commit rules. Use CSV parser (not manual string edits), fresh read immediately before each write, verify IDs/status, change only owned columns, write full file to temporary file in same directory and replace where supported, then re-read to verify. Avoid writing partial rows, and do not hold a stale dataframe during measurement. Host does not update CSV every epoch; it only reads during measurement, writes at initialization and finalization/timeout. This minimizes conflict but does not guarantee safety. Local file locks do not coordinate different computers through Drive sync. Agree on a genuinely shared lock/transaction mechanism if available, or coordinate timeout/resume and test conflict detection before real runs. Do not blindly retry a stale result. If a row vanishes, identity changes, or fields conflict, halt that write and alert host. Do not overwrite any completed row. If no robust cross-machine coordination exists, treat concurrent-write safety as unverified; do not silently proceed with corrupted or ambiguous rows.

## 7. Before first real NAS run

- Confirm both 64 and 128 mel frontend support on all selected platforms; if 128 is not ready, tell host to restrict HIL search to 64. Confirm exact time frames, FFT=512, 16 kHz, window=25 ms, hop=10 ms, centering/padding, mel filterbank, log and normalization/quantization match training cache. CREST upstream default is 2s/64 mel/201 frames, which is not automatically compatible with our 1s input.
- Confirm RAM policy and weight storage per board; provide fixed runtime overhead (including log-mel buffers) for host penalty estimate, optionally per mel bins. RP2040 uses exactly 225000 bytes (219.7265625 KiB) with 84580 bytes of overhead. ESP32-S3 uses a 4194304-byte PSRAM arena (4096 KiB) with 79072 bytes of overhead. These conservative 128-mel overhead estimates are added once to live activations and any RAM-resident weights. ESP32 internal SRAM is a separate resource. Pi4 retains its 4 GiB reference and zero fixed overhead.
- Confirm measurement units and cadence; report calibrated mode-based estimate as estimated, actual window integration as measured. Agree on aggregation, repetitions and input conditions.
- Run P5 E1 random-vs-trained check on about eight representative architectures across three boards; compare latency and arena, including residual and depthwise ops if available. If dummy measurements do not represent trained models, tell host before full search.
- Run one shared-folder test each for valid, infeasible, error, timeout/late completion and restart with same trial number but new attempt ID. Confirm CSV fields survive both writers. Then run small real pilot. Do not claim HIL is ready solely because proxy succeeds.

Reference: P5 Final Scope pp. 2–4 and 5–6; CREST arXiv:2606.15004 §§3.4, 4.1, 5.3. The CSV protocol is our project-specific extension, not CREST's original ZeroMQ protocol.
