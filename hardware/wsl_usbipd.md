# USB boards under WSL2 (usbipd-win)

The worker ran in WSL2 (Ubuntu) on a Windows laptop. USB devices reach WSL through
[usbipd-win](https://github.com/dorssel/usbipd-win). Windows commands run in an **administrator**
PowerShell; `bind` is needed once per device, `attach` after every replug or reboot.

```powershell
usbipd list                                         # find the BUSID of each board
usbipd bind   --busid <BUSID>                       # once per device (admin)
usbipd attach --wsl --busid <BUSID> --auto-attach   # keep this window open
```

Use **`--auto-attach` by bus ID** for both boards. It re-attaches whatever appears on that port,
which both boards need:

| Board | USB IDs | Why auto-attach matters |
|---|---|---|
| Nano RP2040 Connect | app `2341:005e`; **ROM bootloader `2e8a:0003`** | Every upload resets the board into the bootloader, which enumerates as a *new* device. If it is not attached to WSL, `picotool` waits forever and the upload hangs. |
| XIAO ESP32-S3 Sense | `303a:1001` (app and bootloader, `USBMode=hwcdc`) | Same ID during uploads, but the port re-enumerates on every reset and watchdog reboot. |

## Inside WSL

- **Ports:** identify boards by `/dev/serial/by-id/`, not by `ttyACM` number, which changes with
  attach order. The worker finds each board by VID:PID itself.

  ```bash
  ls -l /dev/serial/by-id/
  # usb-Arduino_Nano_RP2040_Connect_<serial>-if00            -> ../../ttyACM0
  # usb-Espressif_USB_JTAG_serial_debug_unit_<mac>-if00      -> ../../ttyACM1
  ```

- **udev:** the RP2040 bootloader needs the mbed core's udev rules for `2e8a:0003`. Run the core's
  `post_install.sh` once with sudo. It ships with `arduino:mbed_nano`; the submodule keeps its
  Arduino data in-repo, so it is at
  `crest/tools/arduino-data/packages/arduino/hardware/mbed_nano/4.6.0/post_install.sh` after
  `make arduino-setup`.
- **Memory:** arduino-cli builds are limited to 4 parallel jobs through a wrapper
  (`ARDUINO_CLI_BIN=.../arduino-cli-j4`). Unlimited parallel compiles ran WSL out of memory, so a
  compile and a test suite should never run at the same time.
- **Warm the build cache before a run** (compile only, no board needed), so the first trial doesn't
  pay the cold build (RP2040 about 235-360 s):

  ```bash
  python -m crest.hil_warm_cache --run-dir <run folder>
  ```

## Failure modes seen in the live runs, and what the worker does

| Symptom | Cause | Worker behaviour |
|---|---|---|
| Upload hangs at the RP2040 bootloader | `2e8a:0003` not attached | bench timeout → `error` / `device_timeout`; fix the attach |
| `esptool` stuck in uninterruptible I/O; every later upload blocks | a usbip transfer that never completes (seen once, 7 trials in the `separate` run) | each trial times out at 90 s → `device_timeout`; the busy guard then holds dispatch until the port is free. It cleared when usbip dropped and re-attached the device |
| Port vanishes for a few seconds | usbip re-attach | serial reconnect; if the device does not return within 30 s the board is quarantined (`connection_error`) and released automatically when it reappears |
| RP2040 will not enter the bootloader | crashed sketch with USB down | jumper `REC` to `GND`, press reset, remove the jumper (the board has no BOOTSEL button) |
