---
title: "Right Model, Right Board"
---

# Right Model, Right Board: Joint Model–Platform Selection for Acoustic Event Detection

**Project 5 (P05)** · Ching-Yu Cheng and Ping-Hung Chen
Mentor: Joseph Zales · ECE M202A, Fall 2026, Prof. Mani Srivastava

**Final report, December 2026.** Earlier milestone pages and the midterm plan are listed at the end under
[Earlier milestones](#earlier-milestones).

Quick links: [Repository](https://github.com/FleabagEE/embedded-systme-project) ·
[Reproducing the results](REPRODUCING.md) ·
[Contributions](CONTRIBUTIONS.md) ·
[Final presentation (PDF, Dec 10, 2026)](docs/slides/final-presentation.pdf) ·
[Midterm checkpoint (PDF, Nov 10, 2026)](docs/slides/midterm-checkpoint.pdf)

---

## Summary

A small battery-powered sensor that must recognise a siren or a dog bark once per second can run on a
$4 microcontroller or on a Raspberry Pi. The best neural network depends on the board: a model that is
accurate and cheap on one board may not fit in memory, or may miss the one-second deadline, on another.
Neural architecture search (NAS) usually fixes the board first and searches models for it.

We built a search that chooses **the architecture and the board together**, and requests a hardware evaluation
on the board it chose: an Arduino Nano RP2040 Connect, a Seeed XIAO ESP32-S3 Sense and a Raspberry
Pi 4. Latency includes the on-board audio front end (log-mel), and energy per decision combines measured
time with per-board power, measured with an INA228 on the ESP32-S3.

We recorded 1,100 trial slots, including the original and replacement Raspberry Pi segments of the separate search.
The following comparisons use the 1,050 trials in the seven main runs.

- **The application spec decides which boards are viable.** With a 1 s audio window, no sampled RP2040 model passes
  both RAM and deadline checks; the 64-mel front end uses 475 ms before inference. With a 0.5 s window, two do,
  and the ESP32-S3 median latency falls from 193 to 122 ms.
- **The joint search moves its budget away from boards that cannot meet the deadline:** 18–28 RP2040
  evaluations in two seeds, against a fixed 50 in per-board search.
- **A constraint-aware sampler wastes fewer evaluations on infeasible candidates** than random search:
  10 vs 44 after start-up (one seed each).
- **With skip-training enabled, non-valid trials used 438 fewer epochs across two unpaired runs.**
- **Random-weight models time and allocate like trained ones** (within 0.85 % and 0.04 %), which is what
  lets the board be measured while the model trains.
- **The experiments do not establish a search-quality ranking.** Board-specific F1 gaps reached 0.036, compared with a 90th percentile of 0.037 across retrained pairs. Hypervolume differed by about 1–2 % between designs, with only one or two seeds per design.

---

## 1. Problem and motivation

On-device sound recognition has to meet three hardware limits at once: the model and its buffers must
fit in RAM, each decision must finish before the next one is due, and the energy per decision should be
as low as possible. These limits differ by orders of magnitude across boards. The RP2040 has 264 KB of
SRAM and no floating-point unit; the ESP32-S3 has SIMD kernels and external PSRAM; the Pi 4 runs Linux
and uses about 2.8 W even when idle.

The front end matters too. Before the model runs, the board must turn raw audio into a log-mel
spectrogram. On the RP2040 this takes about half of a one-second budget, so a model that looks fast in
isolation can still miss the deadline.

**Research question.** Given an application spec (window length L, decision stride S, RAM and latency
limits), can one search choose the architecture and the board together, with every candidate measured
on its board, and how does that compare with searching each board separately?

Sub-questions, each answered by one comparison in [Section 6](#6-results):

| | Question | Runs compared |
|---|---|---|
| Q1 | Does choosing the board jointly change where the budget goes, and the result? | baseline1, baseline2 vs separate |
| Q2 | Does a constraint-aware sampler avoid infeasible candidates? | baseline1 (MOTPE) vs random |
| Q3 | How much training does stopping infeasible candidates save? | baseline1 vs NoSkip |
| Q4 | How does a shorter audio window change which boards are viable? | baseline1 (L = 1 s) vs half_L (L = 0.5 s) |
| Q5 | Does another multi-objective sampler behave differently? | baseline1 (MOTPE) vs NSGA2 |

**How the scope changed.** At the midterm we selected among 48 fixed, pre-trained models, which an
exhaustive comparison solves. Following the feedback from Prof. Srivastava and our mentor, the final
project searches a large architecture space (110,592 stage configurations per mel resolution)
with the board as a search variable, and measures each candidate on hardware during the search.

---

## 2. Prior work and our contribution

**CREST** (Zales, Sharma and Srivastava, [arXiv:2606.15004](https://arxiv.org/html/2606.15004v1)) is a
hardware-in-the-loop (HIL) NAS framework: each candidate is deployed and measured on a real board during
the search, and candidates that break a hardware limit can skip training. Each CREST study targets one
board, and boards are compared afterwards.

**What is already established and reused:** CREST's search space, training and export code (BSD-3-Clause,
see `nas/LICENSE-CREST`), its hardware feasibility checks and its option to skip training for infeasible
candidates; Optuna's samplers; TensorFlow Lite Micro and LiteRT.

**What this project adds:**

1. **The board is a search variable.** One study samples the architecture and the board in every trial,
   instead of one study per board.
2. **The front end is part of the deadline.** Latency is on-board log-mel time plus inference time, with
   the log-mel front end ported to both microcontrollers and verified against the training front end.
3. **Application-specific window and stride.** The study takes L and S as inputs; we ran L = 1 s and
   L = 0.5 s at S = 1 s.
4. **One HIL worker for three different boards**, serving experiments with 1,100 recorded trial slots, with
   board-level power measured on the ESP32-S3.
5. **An experimental comparison** of joint vs per-board search, samplers, skip-training and window
   length, with a measured training-noise estimate to decide which differences are real.

---

## 3. Technical approach

### 3.1 System overview

<!-- Add the host/worker architecture diagram from the final slides as docs/figures/architecture.png -->
![System architecture](docs/figures/architecture.png)

The **host** (Colab with a GPU, `nas/`) runs the Optuna study and trains candidates. The **HIL worker**
(a Linux machine with the boards attached, [`hardware/crest`](hardware/README.md)) measures them. They
share one run folder on Google Drive and communicate through a row-based protocol in `report.csv`
([HIL protocol](hardware/HIL_PROTOCOL.md)).

For every trial:

1. The host samples an architecture and a board, exports the model to int8 **with random weights**
   (calibrated with 200 real training rows), and publishes it with a request.
2. The worker measures that model on the chosen board while the host trains the same architecture.
3. If the board reports a violated limit, the host stops training early (`skip_training`).
4. The trial's result combines the board's latency, RAM and energy with the host's validation F1.

### 3.2 Search space, objectives and constraints

- **Task and data:** UrbanSound8K, 10 classes, 16 kHz. Folds 1–8 train, fold 9 validation, fold 10
  test. Training uses three deterministic L-second crops per clip; evaluation uses the centre crop.
- **Architecture:** three stages, each choosing its block count, operator (standard, depthwise,
  inverted-residual ×2 or ×4), time–frequency kernel and width; global pooling and a 10-class
  softmax. Each stage repeats its chosen operator and kernel for one or two blocks. Each has
  48 choices (2 block counts × 4 operators × 3 kernels × 2 widths). The experiments searched
  64 and 128 mel bands, giving 48³ × 2 × 3 = 663,552 model–board combinations.
- **Board:** RP2040, ESP32-S3 or Pi 4 (joint search), or fixed per study (separate search).
- **Objectives:** maximise validation macro-F1 of the int8 model; minimise energy per decision (mJ).
- **Constraints:** RAM within the board's limit, and log-mel plus inference latency within the stride S. The optional energy cap was unset.
  Once the worker returns a result, its explicit RAM verdict determines RAM fit.
- **Infeasible candidates** are not discarded: Optuna is told F1 = 0 and a penalty energy, so it learns
  where the limits are. For a RAM failure the penalty is 2·E_ref·max(1.01, r), otherwise E_ref·(2 + r),
  with r the host-estimated RAM divided by board RAM and E_ref = 7,500 mJ.
- **Samplers:** constrained multi-objective TPE (MOTPE, Optuna 4.5.0, 30 start-up trials in joint MOTPE, 10 per board in separate), Random, and
  NSGA-II (population 30).
- **Training:** up to 55 epochs, early stopping with patience 10 on validation accuracy, int8
  post-training quantisation. Adam uses a learning rate of 0.001 and batches of 128. The host restores
  the best FP32 weights, then scores the exported INT8 model on fold 9. Fold 10 is held out of search.
  A run-local cache can reuse a completed training result for the same architecture across boards.
  Each new board proposal still incurs a measurement.

### 3.3 Hardware-in-the-loop measurement

![HIL worker flow](docs/figures/hil_flow.png)

| Board | Runtime | Clock | RAM limit |
|---|---|---|---|
| Arduino Nano RP2040 Connect (Cortex-M0+, no FPU, 264 KB SRAM) | TFLite Micro (Chirale), `arduino:mbed_nano` 4.6.0 | 125 MHz | 225,000 B static RAM (CREST default) |
| Seeed XIAO ESP32-S3 Sense (Xtensa LX7, 512 KB SRAM, 8 MB PSRAM) | esp-tflite-micro 1.4.0 + ESP-NN 1.3.2, `esp32` core 3.3.12 | 240 MHz | tensor arena in ≈232 KiB internal RAM, else PSRAM up to 4,096 KiB |
| Raspberry Pi 4 (Cortex-A72) | LiteRT (`ai-edge-litert` 2.3.0) + XNNPACK, 1 thread | `performance` governor | not limiting |

- The MCUs get the model compiled into firmware and flashed over USB (passed into WSL2 with usbipd); the
  Pi runs it over SSH.
- **Latency:** 3 warm-up runs, then the median of 10 timed runs. Log-mel time is not timed per trial
  (it does not depend on the model) but taken from the measured table in Section 3.4.
- **RAM:** static RAM plus the tensor arena and front-end buffers on the MCUs, from the build; peak RSS
  increase on the Pi. An RP2040 model that does not fit is rejected at build time, in about 12 s.
- **Outcomes:** *valid*; *infeasible* (over a RAM or latency limit, penalised); *error*, recorded as an
  Optuna FAIL with no penalty, because a USB or network fault says nothing about the model.
- **Recovery:** a board that reboots is reconnected and the measurement restarted; a stuck board is
  quarantined.
- Time per trial: about 3 s on the Pi, about 12 s for an RP2040 RAM rejection, 25–100 s on the ESP32-S3
  (mostly compiling and flashing).

### 3.4 On-board log-mel front end

The board must compute the same features the model was trained on, or the measured latency and the
trained F1 would describe two different systems. The training front end is librosa: 16 kHz, 400-sample
Hann window, 160-sample hop, 512-point FFT, 64 or 128 Slaney mel bands, natural log, then a per-band
z-score from the training set.

We ported it to both MCUs in q31 fixed point (the RP2040 has no FPU). Padding matches librosa's centred
frames, so 1 s gives 101 frames, and the normalisation is folded into the model's input quantiser. The
MCU output is **bit-exact** with the host's C model on both boards; against the Python front end, 0.019 %
(64 mel) and 0.027 % (128 mel) of int8 values differ, each by one step.

Measured log-mel time per window (ms):

| Board | 1 s, 64 / 128 mel | 0.5 s, 64 / 128 mel |
|---|---|---|
| RP2040 | 474.6 / 493.6 | 239.9 / 249.0 |
| ESP32-S3 | 64.7 / 69.2 | 32.7 / 34.9 |
| Pi 4 (1 thread) | 10.1 / 15.2 | 7.3 / 11.2 |

On the MCUs the time scales linearly with window length (within 0.12 %). On the Pi, half the audio takes
73 % of the time because of a fixed cost per call, which is why the 0.5 s values were measured rather than
halved.

### 3.5 Energy per decision

Each decision period of length S, the board listens to L seconds of audio, computes for t seconds
(inference), and sleeps for whatever remains. For S = L:

E = P_active · t + P_listen · (S − t)

For S > L the board sleeps for S − L − t; if inference is longer than S − L it overlaps listening to the
next window. The listen power includes the streaming log-mel.

**Power values.** Time is measured on every board. Power was calibrated once, before the runs:

| ESP32-S3, INA228 on the USB 5 V line (board level) | mW |
|---|---|
| Active (inference) | 440.4 |
| Listening, microphone on | 302.7 |
| Listening + streaming log-mel: measured / energy model | 310.2 / 311.25 (+0.34 %) |
| Sleep | not measured off USB: bounded by 16.3 (datasheet, chip only) and 167.5 (USB attached, board never fully asleep) |

The measured values are board-level (regulator, PSRAM and USB included) and about 32 % above the datasheet
midpoint, inside the datasheet range. RP2040 and Pi 4 use datasheet or published values, and every result
row records whether its energy is `measured` or `estimated`. The Pi could not be measured because it needs
its own 5 V / 3 A supply through the meter, which our laptop-powered setup could not provide; our first
RP2040 failed, and the replacement arrived shortly before the main runs.

**Assumptions.** Energy depends on the sleep-power assumption whenever S > L (half_L only), and the
overlap case assumes inference can run while the next window is captured, which we did not verify with
the front end running during timing (3 valid half_L rows use it).

---

## 4. What we used, extended and built

| | Components |
|---|---|
| **Used** | UrbanSound8K (Salamon et al., 2014); CREST search space, training and export code; Optuna 4.5.0; TensorFlow 2.15.1; TFLite Micro, esp-tflite-micro / ESP-NN, LiteRT; librosa; Google Colab and Drive |
| **Extended** | CREST, in our fork [FleabagEE/crest](https://github.com/FleabagEE/crest) (`feat/hil-worker`, pinned as `hardware/crest`) and in `nas/`: board as a search variable, window and stride inputs, constraint-aware objectives and penalties, multi-board HIL |
| **Built** | the host–worker protocol and resume/rollback logic; the three-board HIL worker and firmware; the q31 log-mel front end for both MCUs; the energy model and INA228 calibration; the random-vs-trained check; the cross-run analysis (`compare_runs.py`) |

**State of the system.** Implemented and tested end to end on all three boards: the joint and separate
search, three samplers, skip-training, resume after host or worker restarts, and the analysis. Partially
done: power is measured on the ESP32-S3 only, and its sleep power is bounded rather than measured. Not
done: measuring the trained versions of the final Pareto models on the boards, and a long-running
deployment with a live microphone.

---

## 5. Evaluation setup

| Run | Design | Sampler | Seed | Differs from baseline1 in |
|---|---|---|---|---|
| baseline1 | joint, L = S = 1 s, skip_training on | MOTPE | 42 | (reference) |
| baseline2 | same as baseline1 | MOTPE | 43 | seed (replicate) |
| separate | three per-board studies, 50 trials each | MOTPE | 42 | board fixed per study |
| random | joint | Random | 42 | sampler |
| NoSkip | joint, skip_training off | MOTPE | 42 | trains every candidate |
| half_L | joint, L = 0.5 s, S = 1 s | MOTPE | 42 | window length |
| NSGA2 | joint | NSGA-II | 42 | sampler |

Each main run contributes 150 trial slots, including failed attempts. Together they supply 1,050
comparative observations. Counting the superseded Pi segment brings the archive to 1,100. Folder boundaries
differ from the comparison: *separate* uses trials 1–100 of `separate` and all 50 replacement Pi
trials in `separate_Pi`. A network outage caused 46 failures in the original Pi segment
(101–150), so we replaced that entire segment. The combined baseline counts 50 trials per board.

**Metrics.**

- **Validation macro-F1** (fold 9) of the int8 model: the F1 score averaged over the 10 classes.
- **Latency** (ms) = measured log-mel time + measured median inference time, on the board.
- **Energy per decision** (mJ): measured time × per-board power (Section 3.5). All figures recompute
  energy with the same model, on **basis B** (measured ESP32-S3 active/listen power, datasheet for the
  rest) or **basis A** (datasheet for all boards).
- **Hypervolume** is the unnormalised area dominated by feasible validation F1–energy points down to
  F1 = 0 and up to 7,500 mJ. Efficiency curves recompute this area after each trial slot, including
  failed and infeasible slots in the horizontal budget.
- **Search cost:** infeasible evaluations, evaluations per board, and training epochs. Wall-clock time is
  not compared, because Colab GPU speed varied from 1.9 to 7.4 s per epoch between runs.

**Sources of uncertainty.**

- **Training noise.** The same architecture trained in two different runs gives a different F1: over 69
  such pairs, median |ΔF1| 0.016, 90th percentile 0.037, maximum 0.050. F1 gaps below this are treated as
  ties.
- **One run per design** except joint MOTPE (two seeds). The two seeds' hypervolumes differ by 0.9 %.
- **Unpaired proposals.** Every host restart re-seeds the sampler, so runs do not propose the same
  architectures in the same order.
- **Physical vs estimated.** Reported HIL timing and RAM verdicts come from the worker. RAM/flash rejections can occur before inference and peak RAM can be absent. Energy is
  computed from measured time and calibrated or datasheet power; it is not metered per trial.

---

## 6. Results

### 6.1 Measuring with random weights gives the right answer

![Random vs trained weights](results/e1_random_vs_trained/e1_difference.png)

Three architectures from a pilot run were exported twice, with random and with trained weights, and run on
the same board with the same firmware. On the ESP32-S3 and the Pi, inference time differs by at most
0.85 % and RAM by at most 0.04 %; on the RP2040 by 0.21 % and 0.009 %. The largest model does not fit the
RP2040 with either set of weights, so the feasibility verdict also matches. This is expected, since int8
inference time and memory depend on tensor shapes rather than weight values, and it is what allows the
board to measure the candidate while the host trains it.

*Limits:* eight architecture–board pairs, all 64-mel models of 7–28 million MACs; 128-mel and larger models
were not checked. In the search, the boards measure only the random-weight version.

### 6.2 Q1: Joint vs per-board search

![Board choice, joint vs separate](results/nas_comparison/q1_board_choice.png)

| Evaluations | RP2040 | ESP32-S3 | Pi 4 |
|---|---|---|---|
| joint, seed 42 | 18 | 117 | 15 |
| joint, seed 43 | 28 | 92 | 30 |
| separate, seed 42 | 50 | 50 | 50 |

Nothing on the RP2040 is feasible at L = 1 s in any run. The joint search spent 18–28 evaluations there,
44–64 % fewer than the separate design's fixed 50, in both seeds. The exact split varies a lot with the
seed, so we read this as a consistent direction, not a fixed ratio.

![Fronts, joint vs separate](results/nas_comparison/q1_fronts.png)

| | joint seed 42 | joint seed 43 | separate |
|---|---|---|---|
| Hypervolume, basis B | 5,498 (+1.0 %) | 5,549 (+2.0 %) | 5,441 |
| Best F1, ESP32-S3 | 0.766 | 0.774 | 0.738 |
| Best F1, Pi 4 | 0.742 | 0.774 | 0.769 |

The largest board-specific F1 gap (0.036) is below the observed 90th percentile of retraining differences (0.037), and the Pi gap changes sign between seeds. The hypervolume
gaps are about the size of the gap between the two joint seeds. So the joint search uses its budget
differently, but **we cannot claim it finds better models**. The separate run evaluated boards in blocks,
starting with 50 RP2040 slots that yielded no feasible model. Its early hypervolume therefore depends on board order.

### 6.3 Q2 and Q5: Samplers

![Infeasible evaluations, MOTPE vs Random](results/nas_comparison/q2_infeasible.png)

| Seed 42, one run each | MOTPE | Random | NSGA-II |
|---|---|---|---|
| Infeasible evaluations, all 150 | 20 | 58 | 17 |
| Infeasible evaluations after start-up (31–150) | 10 | 44 | 9 |
| RP2040 evaluations after start-up | 10 | 40 | 7 |
| Hypervolume, basis B | 5,498 | 5,390 | 5,403 |

Over the same slots 31–150, MOTPE and NSGA-II spent 10 and 9 evaluations on infeasible candidates,
respectively, compared with 44 for Random. The cutoff is a common budget marker; Random has no
start-up transition and NSGA-II forms generations from completed trials. The observed hypervolume
gaps (1.7–2.0 %) come from one run per sampler and do not establish a ranking. NSGA2 also ran newer host code and had one
manual restart (four failed trials removed).

### 6.4 Q3: Stopping training for infeasible candidates

![Training epochs](results/nas_comparison/q3_epochs.png)

| | baseline1 (skip on) | NoSkip (skip off) |
|---|---|---|
| Total training epochs | 3,736 | 4,350 |
| Epochs on non-valid trials | 393 (16 trainings stopped early) | 831 |

Non-valid trials consumed 438 fewer epochs with skipping enabled (831 − 393), equivalent to 10.1 %
of NoSkip’s total. Best validation F1 was 0.766 vs 0.778, a gap of 0.012. The runs trained
different proposals, so their total difference of 614 epochs does not isolate the effect of skipping.
Epoch counts also avoid confounding the comparison with differences in Colab GPU speed.

### 6.5 Q4: A shorter window brings the RP2040 into play

![Latency, L = 1 s vs 0.5 s](results/nas_comparison/q4_latency.png)

| | L = 1 s | L = 0.5 s |
|---|---|---|
| ESP32-S3 median latency (feasible) | 192.9 ms | 122.4 ms |
| Feasible RP2040 models | 0 | 2 |
| Best ESP32-S3 F1 | 0.766 | 0.757 (tie) |
| ESP32-S3 median energy, basis B | 328 mJ | 202 mJ (−38 %) with datasheet sleep; 264 mJ (−19 %) with 167.5 mW sleep |
| Pi 4 energy | ≈2,817 mJ | ≈2,807 mJ (unchanged) |

- **RP2040:** trial 86 (715 ms inference + 240 ms log-mel = 955 ms) is feasible only because of the
  shorter window; at L = 1 s it would need 1,190 ms. Neither feasible RP2040 model is on the overall front.
- **Energy:** the saving comes from sleeping about 0.38 s per period instead of listening. Its size depends
  on the unmeasured sleep power, so we report a range: **19–44 %** across the median and lowest-energy
  models. With datasheet power for every board (basis A), the median saving is 37 %.
- **Accuracy:** no measurable loss in this run. The two runs train and validate on different crop lengths,
  so this compares two tasks, not the same models.

![Fronts, L = 1 s vs 0.5 s](results/nas_comparison/q4_fronts_B.png)

### 6.6 64 vs 128 mel bands

![64 vs 128 mel](docs/figures/mel_64_vs_128.png)

Across the seven main runs, 673 slots used 64 bands and 377 used 128. Both joint seeds chose 64 bands most of the time (124 and 98 of 150 evaluations). Among feasible
models, the median F1 for 64 and 128 mel differs by less than 0.01, below the training noise, while
128 mel roughly doubles the ESP32-S3 latency (median 183 vs 345 ms in baseline1). On these boards 64 mel is
the better trade-off.

### 6.7 Reliability of the pipeline

Every run folder passed the integrity checks (contiguous trials, every row finalised, latency equal to
log-mel plus inference, every outcome accepted by the host's verifier). Seventeen of the 1,050 compared
evaluations (under 2 %) were FAILs, all from infrastructure: Google Drive sync (8, where the result reached
the host after its timeout or the worker did not see the request in time), the ESP32-S3 under USB
pass-through (8: a stuck flashing tool 7 times, one re-attach), and one Pi governor reset. The 46 Pi
evaluations lost to a network outage in the original separate run are not counted; that segment was rerun
(separate_Pi). Trials re-measured after a host or laptop restart agreed within 0.4 %. Details: [`results/nas_comparison/summary.md`](results/nas_comparison/summary.md).

---

## 7. What worked, what did not, and limitations

**Worked.** Three boards shared one measurement protocol across all eight recorded folders; a
bit-exact integer front end on both MCUs; resume after Colab disconnects, laptop reboots and board resets;
a clear separation between infrastructure failures and real hardware infeasibility.

**Did not work, or only partly.**

- **The RP2040 is not viable at L = 1 s.** No sampled candidate passed both RAM and deadline checks at that window length; this is a result, and
  the shorter window is what changes it.
- **Infrastructure:** Google Drive sync between Colab and the laptop occasionally delivered results after
  the host's timeout, the phone hotspot that linked the Pi dropped once overnight (the Pi segment was
  rerun), and the ESP32-S3 flashing tool could hang under USB pass-through. A Drive-mount retry for the
  worker exists on an unmerged branch (`feat/hil-worker-drive-retry`) and was not used in the runs.
- **Search-quality comparisons are inconclusive.** With training noise up to 0.05 F1 and mostly one seed
  per design, F1 and hypervolume cannot rank the designs.

**Limitations.**

- One seed per design except joint MOTPE (two); separate search has one seed.
- Power measured on the ESP32-S3 only; RP2040, Pi 4 and all sleep power use datasheet values.
- Random-vs-trained checked on eight small 64-mel pairs.
- The final Pareto models were not re-measured with trained weights or metered directly with the INA228.
- Energy assumes a streaming device; we did not run a live-microphone deployment.

---

## 8. Team contributions

- **Ping-Hung Chen:** search design (constraint policy, penalties, samplers), the Colab host (`nas/`),
  training and feature cache, resume and rollback, run designs and host operation.
- **Ching-Yu (Tiffany) Cheng:** the HIL worker and three-board measurement, the q31 log-mel port, the
  random-vs-trained check, INA228 calibration and the energy model, the hardware side of every run, and
  the cross-run analysis (`compare_runs.py`).
- **Together:** experiment design, integration tests, the presentation and this report.

Details: [CONTRIBUTIONS.md](CONTRIBUTIONS.md).

---

## 9. Conclusion and next steps

**Takeaway.** Treating the board as a search variable makes the search spend its budget on boards that can
meet the deadline, and the application spec (here the window length) decides which boards are viable at
all. The three-board worker handled the evaluation budget, including front-end timing in the deadline.
With one or two seeds per design, the observed F1 and hypervolume differences do not establish a ranking.

**Next steps.**

1. Repeat each design with several seeds and a fixed GPU type, so that search-quality differences can be
   tested.
2. Measure power on all boards and in every mode, including sleep off USB, and meter the final Pareto
   models directly.
3. Re-measure the trained final models on the boards.

**Open research question.** Can the search also choose the window length and stride, learning which
(window, board) pairs are feasible before spending a hardware evaluation on them?

---

## 10. Reproducibility and artifacts

- **Submitted version:** tag `final-submission`; the commit hash is given in our Gradescope submission.
- **Repository:** <https://github.com/FleabagEE/embedded-systme-project>. The host revision for each experiment is recorded in its configuration snapshot.
- **Reproduction steps:** [REPRODUCING.md](REPRODUCING.md).
  Without boards, readers can analyse the public trial records in
  [the results archive](results/README.md) and check the comparison against the published tables. Some timing and fault diagnostics require unpublished logs.
- **Results:** [`results/`](results/README.md): run data, the cross-run comparison
  ([`summary.md`](results/nas_comparison/summary.md)) and all figures.
- **Hardware:** [`hardware/`](hardware/README.md): worker, firmware, wiring and setup; the worker code is
  the submodule `hardware/crest` ([FleabagEE/crest](https://github.com/FleabagEE/crest)).
- **Data:** UrbanSound8K is not redistributed here (CC BY-NC 3.0); download it from the
  [official page](https://urbansounddataset.weebly.com/urbansound8k.html).
- **Slides:** [Final presentation (PDF, Dec 10, 2026)](docs/slides/final-presentation.pdf) ·
  [Midterm checkpoint (PDF, Nov 10, 2026)](docs/slides/midterm-checkpoint.pdf); source files:
  [final (PowerPoint)](docs/slides/final-presentation.pptx) ·
  [midterm (PowerPoint)](docs/slides/midterm-checkpoint.pptx).

## References

1. J. Zales, S. Sharma and M. Srivastava. *CREST: Deployment-Realistic Hardware-in-the-Loop NAS for Embedded
   Sensing Systems.* [arXiv:2606.15004](https://arxiv.org/html/2606.15004v1), 2026.
2. J. Salamon, C. Jacoby and J. P. Bello. *A Dataset and Taxonomy for Urban Sound Research.* ACM Multimedia,
   2014.
3. T. Akiba et al. *Optuna: A Next-generation Hyperparameter Optimization Framework.* KDD, 2019.
4. Y. Ozaki et al. *Multiobjective Tree-structured Parzen Estimator.* JAIR, 2022.
5. K. Deb et al. *A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II.* IEEE TEVC, 2002.
6. R. David et al. *TensorFlow Lite Micro: Embedded Machine Learning on TinyML Systems.* MLSys, 2021.

## Earlier milestones

- **Midterm checkpoint (Nov 10, 2026):** [slides (PDF)](docs/slides/midterm-checkpoint.pdf). At that stage
  the project selected among 48 fixed models on the three boards, with datasheet energy. The final project
  replaced this with the joint architecture–board search described above.
