# Right Model, Right Board: Joint Model–Platform Selection for Acoustic Event Detection

**Project 5 (P05), ECE M202A, Fall 2026** · Ching-Yu Cheng and Ping-Hung Chen · Mentor: Joseph Zales

- **Website (final report):** <https://fleabagee.github.io/embedded-systme-project/>
- **Reproducing the results:** [REPRODUCING.md](REPRODUCING.md)
- **Who did what:** [CONTRIBUTIONS.md](CONTRIBUTIONS.md)
- **Slides:** [final presentation (Dec 10, 2026)](docs/slides/final-presentation.pdf) ·
  [midterm checkpoint (Nov 10, 2026)](docs/slides/midterm-checkpoint.pdf)

## What this project does

A hardware-in-the-loop neural architecture search for sound classification (UrbanSound8K) that chooses
the **architecture and the board together**: Arduino Nano RP2040 Connect, Seeed XIAO ESP32-S3 Sense or
Raspberry Pi 4. Each HIL trial requests an evaluation on the selected board. Latency includes the on-board log-mel
front end; energy per decision combines measured time with per-board power (INA228-measured on the
ESP32-S3). It extends CREST (Zales et al., arXiv:2606.15004).

## Main findings

The archive contains 1,100 trial records. The seven main runs contribute 150 slots each (1,050 total). After a network outage, the 50-slot `separate_Pi` re-run replaced the original Pi segment of `separate`.

- With a 1 s window, no sampled RP2040 model passed both RAM and latency checks; with a
  0.5 s window, two do, and ESP32-S3 median latency falls from 193 to 122 ms.
- Joint search spends 18–28 evaluations on the RP2040 (two seeds) vs a fixed 50 in per-board search.
- Constraint-aware MOTPE: 10 infeasible evaluations after start-up vs 44 for Random (one seed each).
- Non-valid trials used 393 epochs with skip-training and 831 without. The 438-epoch difference is about 10 % of the latter run’s total. The proposals were unpaired.
- Random-weight and trained models match on the boards within 0.85 % (time) and 0.04 % (RAM).
- Board-specific F1 gaps reached 0.036. Across 69 retrained pairs the 90th percentile difference was 0.037. With one or two seeds per design, the 1–2 % hypervolume gaps do not establish a ranking.

Full results and caveats: [`results/nas_comparison/summary.md`](results/nas_comparison/summary.md).

## Implemented and tested

Joint and per-board search with MOTPE, Random and NSGA-II; skip-training; resume after host or worker
restarts; a three-board HIL worker; a bit-exact q31 log-mel front end on both MCUs; the energy model and
analysis. **Limitations:** mostly one seed per design; power measured on the ESP32-S3 only (sleep power
bounded, not measured); the final models were not re-measured with trained weights.

## Repository layout

| Path | Purpose | Entry point |
|---|---|---|
| [`nas/`](nas), [CLI](run_nas.py), [Colab notebook](run_nas.ipynb), [default config](configs/nas.yaml) | Host: search, training, int8 export, protocol, analysis | `run_nas.ipynb` (Colab) or `python run_nas.py {check,prepare,run,analyze}` |
| [`hardware/`](hardware/README.md) | HIL worker, firmware, wiring and setup; worker code is the submodule `hardware/crest` | `python -m crest.hil_worker <run folder>` (see REPRODUCING.md) |
| [`results/`](results/README.md) | Archived run settings and trial data, seven-run comparison and figures | `hardware/crest/analysis_scripts/nas_comparison/compare_runs.py` |
| [Run snapshots](results/runs) | Settings and version records for the report experiments | [Reproduction instructions](REPRODUCING.md) |
| [`validation/`](validation) | Host unit tests and smoke fixtures | `python -m unittest -v validation.test_nas` |
| [`profiling/`](profiling), [`deployment/`](deployment), [`quantization/`](quantization) | Midterm-stage profiling and int8 validation of the 48 fixed models | |
| `docs/slides/`, `docs/figures/` | Presentation PDFs and sources; website figures | |
| `index.md` | Project website (GitHub Pages) | |
| [HIL protocol](hardware/HIL_PROTOCOL.md) | Request files, CSV schema, ownership, timeouts and trial outcomes | [Host implementation](nas/protocol.py) |

## Implementation and provenance

The search adapts CREST’s UrbanSound8K fold assignments, deterministic crop and padding policy, log-mel processing and training-fold normalization. The host uses a project-specific three-stage CNN with a ten-class softmax head and probability cross-entropy. With 64 and 128 mel bands and three boards, the search space contains 663,552 model–board pairs. The host evaluates trained integer models with the repository’s TFLite interpreter helper. [CREST license](nas/LICENSE-CREST) · [Feature pipeline](nas/data.py) · [Model builder](nas/model.py) · [INT8 evaluation](quantization/validate_int8.py)

The midterm workflow profiled 48 fixed models. The final workflow searches architectures and boards through one CLI and shared run folder. Historical profiling and deployment records remain available separately from the seven-run comparison. [Historical profiling](profiling) · [Final results](results/README.md)

For setup, dataset preparation, fresh experiments, resume and offline reproduction, use the [reproduction guide](REPRODUCING.md). UrbanSound8K is distributed separately under CC BY-NC 3.0.
