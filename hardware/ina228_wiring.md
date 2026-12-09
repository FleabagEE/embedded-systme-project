# INA228 power measurement (ESP32-S3 on USB VBUS)

Used once, on 2026-11-29, to replace the ESP32-S3's datasheet power with board-level measurements.
The tools are in `crest/analysis_scripts/energy/`:
- `ina228_reader.py`: runs on the Pi;
- `record_power_measurement.py`: stores the windows;
- `prepare_power_firmware.py`: flashes one power state at a time.

## Wiring

```
laptop USB-A ── USB-A-to-jumper lead ── VBUS (red) ─► INA228 VIN+ ─[15 mΩ, R015]─ VIN- ─► VBUS ── Plug B (Adafruit 5978 USB-C breakout) ── USB-C→micro/USB-C ── XIAO ESP32-S3
                                        D+ / D- / GND ─────────────────── straight through to Plug B ──────────────────
INA228 VCC / SDA / SCL / GND ── Pi 4 header pin 1 (3.3 V) / pin 3 (SDA) / pin 5 (SCL) / pin 6 (GND)
Pi GND and breakout GND are common.
```

- **Only VBUS goes through the shunt.** D+, D− and GND pass straight through, so the board still
  enumerates, uploads and prints serial on the laptop while it is measured.
- **The INA228's VBUS sense pin must see the load side** (VIN−). Set the breakout's VBus jumper to
  VIN−.
- Keep the D+/D− jumpers short and together (full-speed USB).
- Check the breakout's continuous current rating against the board's draw. The ESP32-S3 drew about
  90 mA at 5 V during inference.

## Instrument settings

| Setting | Value |
|---|---|
| Shunt | 15 mΩ (R015) |
| ADC range | ±40.96 mV → 5.21 µA / LSB, about 26 µW / LSB, 2.73 A full scale |
| Bus | Pi I2C bus 1, address 0x40 (chip IDs checked: manufacturer 0x5449, device 0x228) |
| Rate | about 47 samples/s, raw VSHUNT and VBUS per sample, P = V_bus · I |
| Offset (nothing on Plug B, 30 s) | −60.7 µA / −0.31 mW, subtracted from every window mean |

Enable I2C on the Pi once: `sudo raspi-config nonint do_i2c 0`, add the user to the `i2c` group, then
check with `i2cdetect -y 1` (expect `40`).

## Procedure and results

Each state was measured with the power firmware (DS-CNN SC_5 1 s model, 240 MHz, Wi-Fi/BT off):
10 s firmware settle, 30 s wait, then 3 × 60 s windows.

| State | Mean mW | Pooled std mW | Used as |
|---|---|---|---|
| Continuous inference | 440.44 | 15.91 | P_active |
| Mic on, CPU idle | 302.65 | 0.59 | P_listen |
| Mic off, CPU idle | 293.37 | 0.49 | (the mic costs 9.3 mW) |
| Mic on + streaming log-mel | 310.19 | 3.27 | duty-model check |
| Light sleep, 1 s timer wakes | 167.82 | 13.98 | not used (see below) |

- **Duty-model check:** the energy model predicts listening + streaming log-mel as
  P_listen + duty·(P_active − P_listen), duty = 0.624 ms / 10 ms. That gives 311.25 mW; the
  measurement was 310.19 mW (+0.34 %).
- **Light sleep is not used.** The board stayed USB-enumerated and the wakes could not be confirmed.
  The USB-Serial/JTAG and PHY likely stay powered while a host is attached. P_sleep therefore stays
  on the datasheet range. To measure it properly, power the board through VBUS and GND only (no
  D+/D−), so it does not enumerate.
- **The Pi 4 was not measured:** a laptop USB-A port cannot supply it reliably.

Raw windows (uncorrected) and the derived P_* blocks:
`crest/analysis_scripts/energy/board_power_measured.yaml`. The full record:
`crest/analysis_scripts/energy/power_calibration_2026-11-29.md`.
