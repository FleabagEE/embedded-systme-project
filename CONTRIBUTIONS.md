# Contributions

Project 5 (P05), ECE M202A, Fall 2026. Two team members, with a clear split between the search side and
the hardware side, joined by a shared run-folder protocol.

## Ping-Hung Chen — search and training (host)

- Designed the search: search space adaptation from CREST, constraint policy, infeasibility penalties,
  objective policy v3, and the MOTPE / Random / NSGA-II samplers.
- Implemented the Colab host (`nas/`, `run_nas.py`, `run_nas.ipynb`): training, int8 export of random-weight
  and trained models, feature cache, and the host side of the protocol (`nas/protocol.py`).
- Implemented resume, conflict recovery and trial rollback.
- Designed and ran the host side of all eight runs; host-side analysis (`analysis_colab.ipynb`,
  training-time and epoch tables).
- Wrote the host sections of the report, README and REPRODUCING.md.

## Ching-Yu (Tiffany) Cheng — hardware and measurement (HIL worker)

- Built the HIL worker and the RP2040, ESP32-S3 and Raspberry Pi 4 backends in the CREST fork
  (`hardware/crest`): compile/flash/measure, RAM and latency rules, error vs infeasible classification,
  reconnect after board resets.
- Ported the log-mel front end to both MCUs in q31 fixed point and verified it bit-exact against the host
  C model and against librosa; measured log-mel times for 1 s and 0.5 s windows on all boards.
- Ran the random-vs-trained-weights check (E1).
- Calibrated ESP32-S3 power with the INA228 and built the energy model.
- Operated the hardware side of all eight runs (boards, USB pass-through, Pi network, worker).
- Wrote the cross-run integrity checks and comparison (`compare_runs.py`, `results/nas_comparison/`), and
  the hardware sections of the report, README and REPRODUCING.md.

## Together

- Experiment design (which runs answer which question) and the integration tests before the main runs.
- The host–worker protocol, agreed between the two sides.
- The final presentation and the website report.
