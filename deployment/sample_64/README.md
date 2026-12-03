# Three-board hardware integration test

Give the worker the path to a **fresh live directory** on the shared filesystem. Keep this package as the source of the requests. The driver publishes one request at a time, in RP2040, ESP32-S3, Pi4 order. Each model has three one-block depthwise-separable stages, widths 16/24/32, 3×3 kernels, 1,400,320 MACs and 2,319 parameters. Each uses a one-second window, one-second stride, 64 mel bins and batch-one NHWC INT8 input. Read the actual scale and zero point from the request.

## Start a live test

Run the driver on a Linux or macOS host with Python 3 and PyYAML. The included `protocol.py` is the production CSV utility. The worker can run on a different computer. Configure it to watch the destination's equivalent shared/synchronized path.

```sh
python3 -m pip install PyYAML
python3 publish.py /path/to/shared/hardware-test-001 --timeout 120
```

Use a new destination name on each invocation. The driver assigns a new run ID and fresh attempt IDs, publishes the normalization manifest and initializes the CSV, then publishes the dummy file and its JSON. It waits for a worker response or timeout before finalizing that row and publishing the next request. This exercise only performs the measurement exchange. Finalized host rows record `training_failure_reason=measurement_only_sample` and follow the v3 objective policy. Measurement errors and feasible measurements without training have empty objectives. A confirmed constraint violation keeps its numerical penalty. Read the hardware-owned fields to judge the measurement result.

1. Poll `report.csv` for the last row with `trial_status=active` and `measurement_status=pending`. Wait for the matching request JSON and dummy TFLite. Match run ID, trial number, attempt ID, platform and SHA256 before dispatch.
2. Load `features_64/manifest.json`, check its fingerprint, and apply its frontend settings. For each mel bin, normalize with `(log_mel - mean) / (std + epsilon)`, then quantize to INT8 using the model's input scale and zero point. The manifest uses real UrbanSound8K training-fold statistics. The dummy model has deterministic initial weights.
3. Return a single terminal measurement transaction. Supply RAM fit, frontend and inference latencies and their sum in milliseconds, energy per window in mJ, energy source, measurement time and any available byte counts. Use `valid`, `infeasible` or `error` and leave unknown raw values blank.
4. Reread the active row immediately before writing, verify identity/status/hash, preserve every other row and host column, atomically replace the CSV and verify read-back. Discard expired attempts. Drive sync requires coordination between host and worker around timeout and restart.

## Files

- `config.txt` contains the study settings, constraints, versions and cache fingerprint.
- `report.csv` is the initial production-schema snapshot with trial 001 pending and all raw hardware fields blank. The other two JSON/model pairs are packaged for the driver to publish after earlier rows finalize.
- `trial_NNN_config.json` and `trial_NNN_dummy.tflite` contain the three production exports and their per-board requests. Identical model hashes are possible for the same architecture/weights. Use the full request identity for deduplication.
- `report_example.csv` is **entirely simulated** and uses the separate run ID `SIMULATED-example`. Its four illustrative rows show valid measurement with completed training, RAM infeasibility with hardware-induced skip, connection error with skip, and a pending attempt. Example energy uses `energy_source=proxy`. Never point the worker at this file or use it for benchmarks.
