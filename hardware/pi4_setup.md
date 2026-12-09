# Raspberry Pi 4 setup

The Pi has two jobs:
- **a measured board:** LiteRT inference over SSH, used by the HIL worker;
- **the INA228 reader:** I2C, used only for power calibration (see [`ina228_wiring.md`](ina228_wiring.md)).

The Pi's address is written as `<pi-host>` everywhere; it is not committed.

## Access

- Key-based SSH from the worker host, with the Pi's host key already in `known_hosts`. The worker
  connects with `BatchMode=yes` and never prompts.
- The Pi was on a Wi-Fi hotspot that drops for a few seconds now and then. The worker retries
  connect, upload and measurement up to 4 times (back-off 2, 5, 10 s) before reporting
  `connection_error`. During long runs a keep-alive loop pinged the Pi every 20 s.

## Header pins (INA228 only)

| Pi 4 pin | Signal | INA228 |
|---|---|---|
| 1 | 3.3 V | VCC |
| 3 | GPIO2 / SDA1 | SDA |
| 5 | GPIO3 / SCL1 | SCL |
| 6 | GND | GND (common with the USB breakout GND) |

## Software

| Purpose | Environment | Notes |
|---|---|---|
| Inference runner (`crest/sketches/rpi4/crest_litert_runner.py`) | venv `~/crest-litert` with `ai-edge-litert` | `tflite_runtime` has no wheel for Python 3.13 (Raspberry Pi OS / Debian 13). XNNPACK on, 1 thread |
| Log-mel timing (`crest/analysis_scripts/rpi4_latency_bench/pi_logmel_nas_timing.py`) | venv `~/crest-nas` (system numpy 2.2.4, librosa 0.11.0, Python 3.13.5) | Uses the host's own `nas/audio.py`, so the features match the host (int8 identical on the check window) |

## Before every run

The worker checks the CPU governor and refuses to measure if it isn't `performance`
(`error` / `deployment_error`, journal `worker_reason=governor`). Set it yourself on the Pi:

```bash
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor   # 4 x performance
vcgencmd get_throttled                                       # expect throttled=0x0
```

The governor resets on reboot. Temperature and the throttle flags are recorded with every
measurement.
