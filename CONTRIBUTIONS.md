# Contributions

Project 5 (P05), ECE M202A, Fall 2026. Two team members, with a clear split between the search side and
the hardware side, joined by a shared run-folder protocol.

## Ping-Hung Chen — search and training (host)

- Adapted CREST’s CNN stages for UrbanSound8K and implemented the Optuna host for joint architecture–board search and fixed-board studies. Integrated constrained MOTPE and NSGA-II, the Random control, and the two-objective scoring and failure policy.
- Implemented the deterministic fold and crop pipeline, train-only log-mel normalisation, feature caching, and training reuse across boards. Integrated Keras training and checkpoint selection with INT8 calibration, dummy and trained TFLite export, and interpreter-based validation and test metrics.
- Implemented the host side of the shared CSV protocol, including skip-training, restart replay and trial rollback. Operated the Colab search and training side of the seven main runs, including the Pi re-run.
- Implemented host-side offline analysis of Pareto fronts, search progress, board allocation and training effort. The published cross-run comparison and hardware measurements are credited below.

## Ching-Yu (Tiffany) Cheng — hardware and measurement (HIL worker)

- Built the HIL worker and the RP2040, ESP32-S3 and Raspberry Pi 4 backends in the CREST fork
  (`hardware/crest`): compile/flash/measure, RAM and latency rules, error vs infeasible classification,
  reconnect after board resets.
- Ported the log-mel front end to both MCUs in q31 fixed point and verified it bit-exact against the host
  C model and against librosa; measured log-mel times for 1 s and 0.5 s windows on all boards.
- Ran the random-vs-trained-weights check (E1).
- Calibrated ESP32-S3 power with the INA228 and built the energy model.
- Operated the hardware side of the seven main runs, including the Pi re-run (boards, USB pass-through, Pi network, worker).
- Wrote the cross-run integrity checks and comparison (`compare_runs.py`, `results/nas_comparison/`), and
  the hardware sections of the report, README and REPRODUCING.md.

## Together

- Experiment design (which runs answer which question) and the integration tests before the main runs.
- The host–worker protocol, agreed between the two sides.
- The final presentation and the website report.
