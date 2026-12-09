# E1: random-weight (dummy) vs trained models

The HIL worker measures each candidate with random weights while it trains. E1 checks that this gives
the same latency and RAM as the trained model, on every board.

- `e1_random_vs_trained.png`: random vs trained weights, (a) inference latency and (b) peak RAM, with a
  y = x line.
- `e1_difference.png`: the slide version, (trained − random) / random × 100 % per trial.

Max |difference|: time 0.85 %, RAM 0.04 % (ESP32-S3, Pi 4); RP2040 0.21 % / 0.009 %. RP2040 trial 004
is not shown (`ram_limit` with both weights, the same verdict).

The figures are copies from the worker submodule:
[`hardware/crest/analysis_scripts/e1_random_vs_trained/`](../../hardware/crest/analysis_scripts/e1_random_vs_trained),
where `make_e1_figure.py` and `make_e1_difference.py` regenerate them. The scripts read the E1 results
committed in the fork at `1d4c8ac` (via `git show`; no hardware needed); that folder's README has the
details.
