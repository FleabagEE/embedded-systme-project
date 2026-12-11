# Hardware: the HIL worker and the three boards

This folder is the hardware half of the platform-aware NAS. The host (Colab, `nas/` in this repository) proposes and trains models. For every trial it publishes a dummy int8
model into a shared run folder. The **HIL worker** measures that model on the requested board and
writes the hardware columns of the run's `report.csv`. See the [HIL protocol](HIL_PROTOCOL.md) for the wire format and lifecycle.

The worker, firmware, benches and energy model live in our CREST fork, included here as a git
submodule:

| Path | What |
|---|---|
| [`crest/`](crest) | submodule → [FleabagEE/crest](https://github.com/FleabagEE/crest) at `52ac715` (`feat/hil-worker`; the earlier tag `course-hil-2026-12` is `92960fe`) |
| `crest/src/crest/hil_worker.py` | the worker (polls the run folder, verifies, dispatches, commits) |
| `crest/src/crest/hil_backends.py` | RP2040 / ESP32-S3 (latency bench) and Pi 4 (LiteRT over SSH) backends |
| `crest/sketches/crest_inference_latency.ino` | the MCU measurement firmware (TFLM, watchdog) |
| `crest/sketches/common/crest_logmel.h` | the integer (q31) log-mel front end, bit-exact with the host's `nas/audio.py` |
| `crest/analysis_scripts/hil_worker/README.md` | full worker reference: failure reasons, RAM rules, recovery |
| `crest/analysis_scripts/energy/` | energy model, datasheet power, INA228 measurements, log-mel timing table |

```bash
git submodule update --init hardware/crest     # then see REPRODUCING.md
```

Setup guides: [`ina228_wiring.md`](ina228_wiring.md) (power measurement), [`pi4_setup.md`](pi4_setup.md),
[`wsl_usbipd.md`](wsl_usbipd.md) (USB boards under WSL2).

## Boards

| Board | Runtime | Clock | Memory limit used for RAM_pass | Attached as |
|---|---|---|---|---|
| Arduino Nano RP2040 Connect | TFLM (Chirale), arduino:mbed_nano | 125 MHz | 225,000 B static RAM (CREST cap) | USB, found by VID:PID `2341:005e` (bootloader `2e8a:0003`) |
| Seeed XIAO ESP32-S3 Sense | esp-tflite-micro + ESP-NN, `esp32:esp32@3.3.12` | 240 MHz, Wi-Fi/BT off | 284,404 B internal DRAM; tensor arena ≤ 232 KiB internal, then PSRAM | USB-Serial/JTAG `303a:1001` |
| Raspberry Pi 4 | LiteRT (`ai-edge-litert`) + XNNPACK, 1 thread | `performance` governor (checked, never changed) | 4 GiB (not limiting) | SSH over Wi-Fi |

## What is measured per trial

- **Inference latency:** median of 10 timed runs after 3 warm-up runs, on the board.
- **Log-mel latency:** not timed per trial; the front end does not depend on the model. It is the
  measured whole-window time from the table below (`crest/analysis_scripts/energy/preprocessing.yaml`).
- **Latency rule:** `latency_ms = logmel + inference ≤ 1000 · S`; otherwise `infeasible` / `latency_limit`.
- **RAM:** RP2040 and ESP32-S3 static RAM, plus the tensor arena at its used size, plus the streaming
  front end's buffers. Over the limit → `infeasible` / `ram_limit`. The Pi reports the runner's peak
  RSS increase.
- **Energy per inference period:** a streaming model.
  - The board listens for L seconds, computes for t = frame + inference, and sleeps for the rest of
    the stride S.
  - When S > L and t > S − L, compute overlaps the next listening window.
  - Power per board, see below. `energy_source` is `measured` only when every power value used was
    measured.

### Measured log-mel window times (ms, integer q31 front end, 10 ms hop)

| Board | mel | frame | 0.5 s window | 1 s window | 2 s window |
|---|---|---|---|---|---|
| RP2040 | 64 | 4.611 | 239.851 | 474.591 | 944.239 |
| RP2040 | 128 | 4.737 | 249.045 | 493.603 | 982.136 |
| ESP32-S3 | 64 | 0.624 | 32.686 | 64.692 | 128.680 |
| ESP32-S3 | 128 | 0.651 | 34.921 | 69.147 | 137.546 |
| Pi 4 (librosa, 1 thread) | 64 | 0.100 | 7.257 | 10.061 | 15.467 |
| Pi 4 (librosa, 1 thread) | 128 | 0.151 | 11.244 | 15.231 | 23.449 |

The MCU front end is bit-exact with the host's Python reference on real UrbanSound8K clips at 0.5 s and
1 s (golden tests in `crest/analysis_scripts/rp2040_logmel/`). The 0.5 s windows were measured on
2026-12-06 for the `half_L` run.

### Power used by the energy model

| Board | P_active | P_listen | P_sleep | Source |
|---|---|---|---|---|
| ESP32-S3 | **440.4 mW** | **302.7 mW** | datasheet 7.6-25 mW | INA228 on USB VBUS, 2026-11-29 ([`ina228_wiring.md`](ina228_wiring.md)) |
| RP2040 | datasheet | datasheet | datasheet | `crest/analysis_scripts/energy/board_power.yaml` |
| Pi 4 | published figures | published idle | published idle | `board_power.yaml` (no Pi measurement: a laptop port cannot power a Pi 4) |

The single ESP32-S3 light-sleep reading (167.8 mW over USB, with USB-Serial/JTAG still enumerated) is
recorded but not used. It matters only when S > L: see `results/nas_comparison/summary.md`, Q4.

## Reliability features (summary)

Full details in `crest/analysis_scripts/hil_worker/README.md`.

- **Verification before measuring:** run ID, trial, attempt, platform, mel count and architecture
  are checked between the CSV row and the request; the model's SHA-256 is checked against both;
  the feature manifest's fingerprint is checked too. Each attempt is measured once.
- **Single writer:** results are committed only through the host's own `nas/protocol.py`
  (`Report.measurement`: lock + atomic replace). A row that timed out or was replaced is never
  overwritten.
- **Recovery and limits:**
  - firmware watchdog (ESP32-S3 30 s, RP2040 8 s);
  - process-group bench timeouts (ESP32-S3 90 s, RP2040 100 s);
  - serial reconnect after a replug;
  - board quarantine when the USB device does not come back;
  - Pi SSH retries (4 attempts).
- **Busy guard:** if a leftover bench or another process holds the board's port, the worker does
  not dispatch and leaves the row pending.
- **MCU build cache:** a warm cache cuts per-trial time from about 320 s to 34 s (RP2040) and from
  54 s to 18.5 s (ESP32-S3).
