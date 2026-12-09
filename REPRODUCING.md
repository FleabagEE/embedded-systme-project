# Reproducing the platform-aware NAS runs

A run has two halves that meet in one shared run folder (Google Drive in our runs):

- **Host (NAS):** Colab, `nas/` in this repository (from the `crest_integration` branch, to be merged
  into `main`). Proposes, trains and scores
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
  `pending`, so the host's timeout decides. Restarting is safe: each attempt is measured once.
- No hardware: `--mock <mock.yaml>` replays scripted results
  (`crest/analysis_scripts/hil_worker/results/mock_sample.yaml`).

### 5. What the worker writes

Only the hardware columns of the request's row, through the host's `Report.measurement()`:
- `measurement_status` and `measurement_failure_reason`;
- `RAM_pass`, `peak_ram_bytes`, `flash_bytes`;
- `logmel_latency_ms`, `inference_latency_ms`, `latency_ms`;
- `energy_mj`, `energy_source`, `measurement_time_s`.

Statuses and reasons: `hardware/crest/analysis_scripts/hil_worker/README.md`. The measurement
definitions and the measured constants are in [`hardware/README.md`](hardware/README.md).

### 6. Settings of the published runs

All eight run folders used:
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

> _To be written by the host owner (`nas/`, from the `crest_integration` branch): Colab setup, feature cache, `configs/nas.yaml`,
> starting/resuming a study, and the offline analysis._
