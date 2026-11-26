# NAS implementation and verification

The host implementation on `crest_integration` uses a single CLI, configuration schema, and trial lifecycle. The original CREST checkout served as a read-only reference. The project-specific measurement interface is the shared CSV and request JSON described in [the hardware integration guide](Hardware_Integration_Guide.md).

## Implementation map

| Files | Responsibility |
| --- | --- |
| `run_nas.py`, `run_nas.ipynb` | Local and Colab entry points, environment checks, cache preparation, run/resume and analysis |
| `configs/nas.yaml`, `configs/smoke.yaml`, `configs/smoke_separate.yaml`, `nas/config.py` | Defaults, validation, smoke settings and version capture |
| `nas/data.py`, `nas/LICENSE-CREST` | Source inventory, deterministic crops, fold and class mapping, train-only normalization, cache staging and integrity |
| `nas/model.py`, `quantization/validate_int8.py` | Search graph, MACs, integer calibration/export, interpreter audits, graph activation lifetime, INT8 metrics |
| `nas/train.py` | Keras fitting, epoch-boundary cancellation, checkpoint restoration, model and metric reuse |
| `nas/search.py`, `nas/run.py` | Joint/separate budget allocation, constrained TPE and Random, ask/tell, publication, reconciliation and replay |
| `nas/protocol.py` | Fixed CSV schema, guarded writes, terminal measurement checks, proxy and post-training timeout |
| `nas/analysis.py` | Feasible Pareto front, normalized hypervolume, allocation, training effort, skip rate and latency–energy scatter |
| `validation/fixture.py`, `validation/test_nas.py` | Generated audio fixtures and host acceptance tests |
| `requirements-training.txt`, `requirements-colab.txt`, `.gitignore` | Direct runtime dependencies and local artifact exclusions |

## CREST adaptations and cleanup

The implementation draws on CREST's UrbanSound8K shared constants, fixed-split loader, prepare script, sound-classification task, native Optuna proposal adapter and CS3 audio settings. The per-clip hash seed, crop/pad and log-mel operations, class ordering, and per-mel training statistics follow CREST. Window length changed from two seconds to one, and both 64 and 128 mel bins are supported. The new softmax head uses probability cross-entropy. The reference task expects logits. Integer evaluation reuses the target repository's CPU TFLite runner and quantization/dequantization logic. Upstream attribution is in [the CREST license](nas/LICENSE-CREST).

After successful proxy runs and import tests, cleanup removed the shared-width DS-CNN/MobileNet training modules, sweep and registry, online augmentation, multi-duration loaders/evaluators, old artifact conversion and BN recalibration commands, old profiling schema, configs, notebook, feature placeholder and obsolete training lockfile. The current CLI uses the retained integer interpreter helper. Board measurement logs and summary tables under `profiling/` are historical experiment data available for the partner's E1 comparison. The new optimizer never imports these measurements. The working tree already contained deletions under `models/`, `selection/` and `tests/` before implementation.

Runtime dependencies are TensorFlow/Keras, NumPy, librosa/soundfile, PyYAML, Optuna and Matplotlib with their transitive dependencies. Hardware toolchains, CREST's ZeroMQ service and unrelated CREST tasks are outside the host workflow.

## Proxy verification

Local verification used Python 3.11.17, TensorFlow 2.15.1, Keras 2.15.0, Optuna 4.5.0, NumPy 1.26.4 and librosa 0.11.0 in the `tinyml-tf` environment. The additional Optuna installation was scoped to the ignored `.nas-deps/` directory. On this checkout, `PYTHONPATH="$PWD/.nas-deps"` makes it available without installing into the conda environment. Each run records the full versions and base git SHA in its own `config.txt`.

Two equal-budget CLI smoke runs used the same 30 generated clips, training settings and cache policy. Both performed real Keras training and TFLite inference. Each row received an independent proxy measurement.

| Run | Finalized | Feasible | Hardware-induced skips | Training cache hits | Actual training epochs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint constrained TPE, skipping enabled | 4 | 2 | 2 | 0 | 4 |
| Separate Random, skipping disabled | 4 | 2 | 0 | 2 | 4 |

The separate studies received 2 RP2040, 1 ESP32-S3 and 1 Pi4 attempt. Both infeasible attempts completed training and retained raw validation/test metrics. The other two attempts reused a trained artifact. The analysis produced a feasible-only front and hypervolume trajectory for each run. These fixture results exercise control flow. The runs differ in sampler, allocation and skip policy and cannot isolate a training-time saving.

Reproduction commands, after installing dependencies and creating the fixture as described in [the README](README.md), are below. The retained verification artifacts use the equivalent run names `verified_joint` and `verified_separate`.

```sh
python -m unittest -v validation.test_nas
python run_nas.py run --config configs/smoke.yaml
python run_nas.py run --config configs/smoke_separate.yaml
python run_nas.py analyze --runs communications/smoke_nas communications/smoke_nas_separate --output communications/smoke_comparison
```

All 13 acceptance tests passed. Ruff, Python compilation and Git whitespace checks passed. The eight notebook cells were checked for Python syntax where applicable, and the editable notebook settings resolved through the CLI schema.

The acceptance suite exercises all eight operator/mel combinations with independent shape/MAC checks, fixed INT8 interpreter invocation, cache integrity, simulated Colab staging, protocol ownership, stale/late writers, timeout races, training failures, cache corruption, epoch-boundary cancellation and crash recovery. It also checks resume after durable history but before CSV finalization, rebuilding a missing history store, constraint penalties, schema order and normalized hypervolume. The CLI reports were checked against their request hashes, objectives, artifact presence and replay records.

## Remaining validation

The notebook cells passed local syntax checks. The hosted Colab environment, full UrbanSound8K training, and a physical HIL run remain unverified. The Drive folder listing confirmed raw audio and metadata at the specified project path. Full runs should build or verify the versioned cache on that mount. The Python 3.12 Colab dependency path and cross-computer Drive synchronization need a hosted pilot.

Before a real measurement run, the partner must confirm the deployed frontend and normalization, including 128-mel support, board allocation/flash policy, runtime overhead, calibrated energy definition, and exclusive timeout/restart coordination. P5 E1 requires comparing random-weight and trained models on representative architectures across the three boards. See [the partner checklist](Hardware_Integration_Guide.md).
