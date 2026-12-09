"""Single sequential host lifecycle for proxy and shared-file HIL."""

import hashlib
import json
import platform
import time
import uuid
import warnings
import tensorflow as tf
from quantization.validate_int8 import TFLiteRunner
from pathlib import Path

import yaml

from . import search
from .audio import SAMPLE_RATE, window_samples
from .config import ROOT, board_value, canonical_experiment, digest, migrate_environment, versions
from .data import CLASS_NAMES, datasets, representative, sha
from .model import activation_peak, build, export, macs
from .protocol import (
    COLUMNS,
    LEGACY_POLICY,
    OBJECTIVE_POLICY,
    energy_reference,
    penalty_values,
    ram_fit,
    constraint_failure,
    Conflict,
    Report,
    StaleSnapshot,
    atomic,
    objective_fields,
    fields,
    lock,
    proxy,
    write_json,
    verify_outcome,
)
from .progress import cumulative, display, logger, study_log, trial_label
from .train import train


def params_from_request(folder, row, finalized=True):
    req = json.loads((folder / f"trial_{int(row['trial_num']):03}_config.json").read_text())
    if any(
        str(req[k]) != row[k]
        for k in ("run_id", "trial_num", "platform", "architecture_id", "mel_bins")
    ):
        raise Conflict("Request identity differs from CSV")
    if digest([req["architecture"], req["frontend"]]) != row["architecture_id"] or (
        finalized
        and (
            req["attempt_id"] != row["attempt_id"]
            or req.get("dummy_sha256", "") != row["model_hash"]
        )
    ):
        raise Conflict("Request architecture or dummy hash differs from CSV")
    if (
        finalized
        and row["model_hash"]
        and sha(folder / f"trial_{int(row['trial_num']):03}_dummy.tflite") != row["model_hash"]
    ):
        raise Conflict("Dummy artifact differs from the published request")
    return proposal_params(req, row["study_id"])


def proposal_params(req, study_id):
    params = {"mel_bins": req["mel_bins"]}
    if study_id == "joint":
        params["platform"] = req["platform"]
    for i, stage in enumerate(req["architecture"], 1):
        for k, v in stage.items():
            params[f"s{i}_{k}"] = "x".join(map(str, v)) if k == "kernel" else v
    return params


def semantic(cfg):
    result = canonical_experiment(cfg)
    result["environment"] = migrate_environment(result["environment"])
    if result["environment"]["sampler"] != "NSGA-II":
        # Older MOTPE/Random snapshots predate this sampler-specific field.
        result["environment"].pop("population_size", None)
    for k in (
        "host",
        "resume",
        "local_dataset_path",
        "dataset_drive_path",
        "output_root",
        "feature_cache_dir",
        "training_cache_dir",
        "local_cache_dir",
        "raw_archive",
    ):
        result["environment"].pop(k, None)
    return result


def differences(saved, current, path):
    if isinstance(saved, dict) and isinstance(current, dict):
        for key in sorted(saved.keys() | current.keys(), key=str):
            yield from differences(
                saved.get(key, "<missing>"), current.get(key, "<missing>"), f"{path}.{key}"
            )
    elif saved != current:
        yield f"{path}: saved {saved!r}, current {current!r}"


def setup(folder, cfg, data):
    path = folder / "config.txt"
    fingerprints = {m: d["fingerprint"] for m, d in data.items()}
    actual = versions()
    if path.exists():
        saved = yaml.safe_load(path.read_text())
        if not cfg["environment"]["resume"]:
            raise FileExistsError("Run exists and resume is disabled")
        changes = [
            *differences(semantic(saved["settings"]), semantic(cfg), "settings"),
            *differences(saved["cache_fingerprints"], fingerprints, "cache_fingerprints"),
            *differences(
                saved.get("objective_policy", LEGACY_POLICY),
                OBJECTIVE_POLICY,
                "objective_policy",
            ),
        ]
        if changes:
            raise ValueError(
                "Resume would mix incompatible experiment settings or datasets. "
                "Restore the original values or select a new run_name. " + " | ".join(changes)
            )
        for change in differences(saved["versions"], actual, "versions"):
            logger.warning("[RESUME] Runtime provenance changed: %s", change)
        return saved["run_id"]
    if any(p.name not in {".host.lock", "nas.log"} for p in folder.iterdir()):
        raise Conflict("Run folder contains files without resolved config")
    run_id = str(uuid.uuid4())
    saved = dict(
        run_id=run_id,
        settings=cfg,
        resolved_energy_reference_mj=energy_reference(cfg),
        objective_policy=OBJECTIVE_POLICY,
        versions=actual,
        cache_fingerprints=fingerprints,
        assumptions=[
            "Platform powers and reference RAM are user assumptions.",
            "Estimated RAM = live INT8 activations + optional TFLite file size + one-second baseline overhead + extra PCM16 bytes for longer windows.",
            "Zero fixed overhead is uncalibrated. Backend scratch and allocation can differ.",
        ],
        resume_rng="New seeded sampler stream on resume. Completed evidence and pending proposal are replayed.",
    )
    atomic(path, yaml.safe_dump(saved, sort_keys=False).encode())
    return run_id


def reconcile(report, store, folder, schedule, cfg):
    """Replay store contains exact proposals and final row images, including constraint outcomes."""
    history = (
        json.loads(store.read_text()) if store.exists() else {"run_id": report.run_id, "trials": []}
    )
    entries = history["trials"]
    rows = report.read()
    if (
        history["run_id"] != report.run_id
        or (len(entries) > len(rows) and rows and rows[-1]["trial_status"] == "active")
        or len(entries) > len(rows) + 1
        or max(len(rows), len(entries)) > len(schedule)
    ):
        raise Conflict("History does not match the run budget or identity")
    for i, row in enumerate(rows):
        if row["study_id"] != schedule[i] or (
            schedule[i] != "joint" and row["platform"] != schedule[i]
        ):
            raise Conflict("Study allocation changed")
        if i == len(entries):
            entries.append(
                dict(
                    params=params_from_request(
                        folder, row, finalized=row["trial_status"] == "finalized"
                    ),
                    study_id=row["study_id"],
                )
            )
        entry = entries[i]
        if entry["study_id"] != row["study_id"]:
            raise Conflict("Study identity changed")
        final = entry.get("final")
        if row["trial_status"] == "finalized":
            verify_outcome(row, cfg)
            if params_from_request(folder, row) != entry["params"] or (final and final != row):
                raise Conflict("Finalized CSV, request and history disagree")
            entry["final"] = row
        elif final:
            # History was durable before the CSV finalization. Compare the entire
            # observed terminal snapshot before replaying just the pending commit.
            immutable = [*COLUMNS[: COLUMNS.index("valid_candidate")], "restart_count"]
            if (
                row != entry["before_final"]
                or final["trial_status"] != "finalized"
                or any(
                    row[k] != final[k]
                    for k in immutable
                    if k not in {"trial_status", "violation_ratio", "penalty_energy_mj"}
                )
            ):
                raise Conflict("Interrupted finalization conflicts with current CSV")
            verify_outcome(final, cfg)
            if params_from_request(folder, final) != entry["params"]:
                raise Conflict("Committed proposal differs from finalized request")
            report.change(i + 1, row, final)
        if entry.get("final"):
            report.prefix.append(entry["final"])
    for request_path in folder.glob("trial_*_config.json"):
        number = int(request_path.name.split("_")[1])
        if number <= len(rows):
            continue
        if (
            number != len(rows) + 1
            or number > len(schedule)
            or (rows and rows[-1]["trial_status"] != "finalized")
        ):
            raise Conflict("Published request outside the first unfinished trial")
        if len(entries) < number:
            req = json.loads(request_path.read_text())
            if req["run_id"] != report.run_id or req["trial_num"] != number:
                raise Conflict("Orphan request belongs to a different trial")
            name = schedule[number - 1]
            if name != "joint" and req["platform"] != name:
                raise Conflict("Orphan request platform conflicts with schedule")
            if digest([req["architecture"], req["frontend"]]) != req["architecture_id"]:
                raise Conflict("Orphan request architecture digest mismatch")
            entries.append(dict(params=proposal_params(req, name), study_id=name))
    if len(entries) > len(rows) and entries[-1].get("final"):
        raise Conflict("Missing completed CSV row")
    write_json(store, history)
    return history


def check_input(folder, fingerprint, tensor):
    path = folder / f"input_reference_{fingerprint}.json"
    if not path.exists():
        write_json(path, tensor)
    reference = json.loads(path.read_text())
    if any(reference[k] != tensor[k] for k in ("scale", "zero_point")):
        warnings.warn(f"Input quantization differs from {path}: {tensor}", RuntimeWarning)
    return reference


def publish_request(cfg, data, folder, report, entry, old, number, study_id, persist, recovering):
    env, app = cfg["environment"], cfg["application"]
    params = entry["params"]
    mel, board = params["mel_bins"], params.get("platform", study_id)
    stages = search.architecture(params)
    ds = data[mel]
    spec = ds["manifest"]["frontend"]
    shape = ds["train"][0].shape[1:]
    samples = window_samples(spec["L_s"])
    if spec["L_s"] != app["L_s"] or shape != (spec["frames"], mel, 1):
        raise ValueError("Feature-cache window or shape disagrees with the study specification")
    # The one-second overhead includes frontend storage. Budget only additional
    # PCM16 ring capacity; the INT8 log-mel input is already in the tensor graph.
    pcm_growth = 2 * max(0, samples - SAMPLE_RATE)
    arch_id = digest([stages, spec])
    base = f"trial_{number:03}"
    request = dict(
        run_id=report.run_id,
        trial_num=number,
        attempt_id=str(uuid.uuid4()),
        platform=board,
        L_s=app["L_s"],
        S_s=app["S_s"],
        mel_bins=mel,
        architecture=stages,
        architecture_id=arch_id,
        audio_samples=samples,
        time_frames=spec["frames"],
        logmel_int8_input_bytes=spec["frames"] * mel,
        additional_pcm_bytes=pcm_growth,
        input_layout="NHWC",
        input_dtype="int8",
        input_shape=[1, *shape],
        class_order=list(CLASS_NAMES),
        frontend_fingerprint=digest(spec),
        cache_fingerprint=ds["fingerprint"],
        feature_manifest=f"features_{mel}/manifest.json",
        frontend=spec,
        normalization_mean=ds["manifest"]["mean"],
        normalization_std=ds["manifest"]["std"],
        energy_limit_mj=app["energy_limit_mj"],
    )
    model = ram = content = runner = None
    error = None
    label = trial_label(number, env["trials"])
    stages_text = " | ".join(
        f"S{i} {st['blocks']}x{st['conv']} kernel={st['kernel'][0]}x{st['kernel'][1]} channels={st['width']}"
        for i, st in enumerate(stages, 1)
    )
    logger.info("%s platform=%s mel_bins=%d %s", label, board, mel, stages_text)
    build_s = export_s = None
    started = time.monotonic()
    try:
        model = build(shape, stages, cfg["training"]["training_seed"])
        build_s = time.monotonic() - started
        request.update(MACs=macs(model), params=model.count_params())
        samples = ds["calibration"]
        started = time.monotonic()
        try:
            content, runner = export(model, samples)
        finally:
            export_s = time.monotonic() - started
        info = runner.metadata()
        peak = activation_peak(runner)
        weights = len(content) if board_value(app["weights_in_ram"], board, mel) else 0
        overhead = board_value(app["fixed_runtime_overhead_bytes"], board, mel)
        ram = peak + weights + overhead + pcm_growth
        request.update(
            dummy_sha256=hashlib.sha256(content).hexdigest(),
            estimated_ram_bytes=ram,
            input_shape=info["input"]["shape"],
            input_dtype=info["input"]["dtype"],
            input_reference=check_input(folder, ds["fingerprint"], info["input"]),
            dense_flag_supported=runner.dense_flag_supported,
            dense_weight_quantization=runner.dense_weights,
            tensorflow_version=tf.__version__,
            calibration_samples=len(samples),
            calibration_sha256=ds["calibration_sha256"],
            trained_input_metadata=f"{base}_{request['attempt_id']}_trained_input.json",
            operators=info["operators"],
            activation_peak_bytes=peak,
            weights_estimate_bytes=weights,
            fixed_runtime_overhead_bytes=overhead,
        )
        for k in ("input", "output"):
            request[k + "_quantization"] = {f: info[k][f] for f in ("scale", "zero_point")}
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        if model is not None and not board_value(app["weights_in_ram"], board, mel):
            # No FlatBuffer exists. Use the largest Keras layer input/output set
            # at one byte per activation, including both inputs to residual ADD.
            def tensor_bytes(layer):
                tensors = layer.input if isinstance(layer.input, list) else [layer.input]
                return sum(int(t.shape[1:].num_elements()) for t in [*tensors, layer.output])

            ram = max(tensor_bytes(layer) for layer in model.layers)
            ram += board_value(app["fixed_runtime_overhead_bytes"], board, mel) + pcm_growth
            request.update(
                estimated_ram_bytes=ram, ram_estimator="preconversion_adjacent_int8_shapes"
            )
        else:
            request["ram_estimator"] = "ratio_fallback_1"
        logger.error("%s Dummy export failed: %s", label, error)
    initial = dict.fromkeys(COLUMNS, "")
    initial.update(fields({k: request[k] for k in COLUMNS if k in request}))
    initial.update(
        fields(
            dict(
                study_id=study_id,
                estimated_ram_bytes=ram,
                model_hash=request.get("dummy_sha256"),
                trial_status="active",
                measurement_status="error" if error else "pending",
                measurement_failure_reason="dummy_export_error" if error else "",
                restart_count=int(old["restart_count"]) + 1 if old else 0,
            )
        )
    )
    ratio, penalty = penalty_values(initial, cfg)
    initial.update(fields(dict(violation_ratio=ratio, penalty_energy_mj=penalty)))
    if not error:
        logger.info(
            "%s Estimated RAM fit=%s while measurement pending", label, ram_fit(initial, cfg)
        )
    if old:
        if (
            old["architecture_id"] != arch_id
            or old["platform"] != board
            or old["mel_bins"] != str(mel)
        ):
            raise Conflict("Restart architecture changed")
        previous = entry.setdefault("restarted_attempts", {})
        durations = entry.get("training_seconds_by_attempt", {})
        try:
            prior_request = json.loads((folder / f"{base}_config.json").read_text())
        except (FileNotFoundError, UnicodeError, json.JSONDecodeError):
            prior_request = None
        published = (
            bool(old["model_hash"])
            and isinstance(prior_request, dict)
            and prior_request.get("attempt_id") == old["attempt_id"]
            and prior_request.get("dummy_sha256") == old["model_hash"]
            and prior_request.get("run_id") == old["run_id"]
        )
        previous[old["attempt_id"]] = {
            "request_publication_verified": published
            or previous.get(old["attempt_id"], {}).get("request_publication_verified", False),
            "recorded_training_s": durations.get(old["attempt_id"], old["training_time_s"] or None),
        }
        entry["known_restarted_training_s"] = sum(
            float(r["recorded_training_s"] or 0) for r in previous.values()
        )
        persist()
    try:
        report.change(number, old, initial)
    except StaleSnapshot:
        if not old:
            raise
        # A worker may finish the old attempt during export. Accept only a
        # measurement update to that exact active attempt and compare again.
        report.change(number, report.active(old), initial)
    trained_path = folder / f"{base}_trained.tflite"
    if old:
        trained_path.unlink(missing_ok=True)
    if not error:
        atomic(folder / f"{base}_dummy.tflite", content)
    elif old:
        (folder / f"{base}_dummy.tflite").unlink(missing_ok=True)
    write_json(folder / f"{base}_config.json", request)
    if recovering:
        logger.info(
            "[RESUME] Trial %03d new measurement attempt %s; restarting from epoch 1 if training proceeds",
            number,
            request["attempt_id"],
        )
    quant = request.get("input_quantization", {})
    logger.info(
        "%s %s build_s=%.3f dummy_export_s=%s input_scale=%s input_zero_point=%s request=%s",
        label,
        display(initial, "params MACs estimated_ram_bytes"),
        build_s if build_s is not None else time.monotonic() - started,
        "N/A" if export_s is None else f"{export_s:.3f}",
        quant.get("scale", "N/A"),
        quant.get("zero_point", "N/A"),
        initial["measurement_status"],
    )
    return initial, request, model, error


def attempt(cfg, data, folder, report, entry, old, number, study_id, persist, recovering):
    started = time.monotonic()
    env = cfg["environment"]
    initial, request, model, error = publish_request(
        cfg, data, folder, report, entry, old, number, study_id, persist, recovering
    )
    ds = data[request["mel_bins"]]
    samples = ds["calibration"]
    trained_path = folder / f"trial_{number:03}_trained.tflite"
    published = time.monotonic()
    label = trial_label(number, env["trials"])
    if not error and env["measurement"] == "proxy":
        report.measurement(
            initial,
            proxy(initial, cfg, (folder / f"trial_{number:03}_dummy.tflite").stat().st_size),
        )
    terminal = None

    def observe():
        nonlocal terminal
        row = report.active(initial)
        if terminal and row != terminal:
            raise Conflict("Previously observed terminal measurement changed")
        if not terminal and row["measurement_status"] != "pending":
            terminal = row
            reason = constraint_failure(row, cfg)
            logger.info(
                "%s Hardware %s host_elapsed_s=%.2f reason=%s",
                label,
                display(
                    row,
                    "attempt_id measurement_status RAM_pass peak_ram_bytes flash_bytes latency_ms energy_mj energy_source measurement_time_s",
                ),
                time.monotonic() - published,
                reason or "none",
            )
            if reason:
                logger.info(
                    "%s skip_training=%s policy=%s %s",
                    label,
                    env["skip_training"],
                    "stop active training" if env["skip_training"] else "continue training",
                    "violation_ratio=%s penalty_energy_mj=%s" % penalty_values(row, cfg),
                )
        return row

    def record_training(seconds):
        entry.setdefault("training_seconds_by_attempt", {})[initial["attempt_id"]] = seconds
        persist()

    def settle(ended):
        def waiting(remaining):
            logger.info(
                "%s Waiting for hardware elapsed=%.1fs remaining=%.1fs",
                label,
                time.monotonic() - ended,
                remaining,
            )

        row = report.wait(
            initial, ended + env["measurement_timeout_s"], env["poll_interval_s"], waiting
        )
        if observe() != row:
            raise Conflict("Terminal measurement changed before finalization")
        return row

    if error:
        stats = dict(
            training_status="error",
            skipped=0,
            training_cache_hit=0,
            epochs=0,
            training_time_s=0,
            training_failure_reason=error,
        )
        ended = time.monotonic()
    else:
        stats, ended = train(
            model,
            ds,
            samples,
            cfg,
            initial,
            trained_path,
            Path(env.get("training_cache_dir") or folder / "training_cache"),
            observe,
            settle,
            record_training,
            restarting=recovering,
        )
    if stats["training_status"] == "completed":
        trained = TFLiteRunner(model_path=trained_path, require_int8=True).metadata()["input"]
        reference = check_input(folder, ds["fingerprint"], trained)
        write_json(
            folder / request["trained_input_metadata"],
            dict(
                run_id=report.run_id,
                trial_num=number,
                attempt_id=request["attempt_id"],
                model_sha256=sha(trained_path),
                input=trained,
                input_reference=reference,
            ),
        )
    measured = settle(ended)
    final = {
        **measured,
        **fields(stats),
        "trial_status": "finalized",
        "total_trial_time_s": str(time.monotonic() - started),
    }
    final.update(objective_fields(final, cfg))
    return measured, final


def run(cfg):
    started = time.monotonic()
    e = cfg["environment"]
    folder = (Path(e["output_root"]) if e["host"] == "colab" else ROOT / "communications") / e[
        "run_name"
    ]
    folder.mkdir(parents=True, exist_ok=True)
    with lock(folder / ".host.lock", blocking=False), study_log(folder):
        logger.info("Initializing study %s in %s", e["run_name"], folder.resolve())
        data = datasets(cfg)
        resuming = (folder / "config.txt").exists()
        report = Report(folder, setup(folder, cfg, data))
        execute_study(cfg, folder, report, data, started, resuming)
    return folder


def execute_study(cfg, folder, report, data, started, resuming):
    e, t, app, space = (cfg[k] for k in ("environment", "training", "application", "search"))
    devices = tf.config.get_visible_devices("GPU") or tf.config.get_visible_devices("CPU")
    logger.info(
        "Study host=%s measurement=%s hw_selection=%s sampler=%s trials=%d platforms=%s "
        "skip_training=%s epochs=%d patience=%d L_s=%s S_s=%s mel_bins=%s "
        "TensorFlow=%s Python=%s devices=%s output=%s",
        e["host"],
        e["measurement"],
        e["hw_selection"],
        e["sampler"],
        e["trials"],
        space["platforms"],
        e["skip_training"],
        t["epochs"],
        t["patience"],
        app["L_s"],
        app["S_s"],
        space["mel_bins"],
        tf.__version__,
        platform.python_version(),
        [d.name for d in devices],
        folder.resolve(),
    )
    for mel, ds in data.items():
        shared = folder / f"features_{mel}"
        shared.mkdir(exist_ok=True)
        write_json(shared / "manifest.json", ds["manifest"])
        logger.info(
            "Dataset mel=%s cache=%s path=%s train=%d val=%d test=%d shared_manifest=%s",
            mel,
            "HIT" if ds["cache_hit"] else "MISS",
            ds["folder"].resolve(),
            *(len(ds[k][1]) for k in ("train", "val", "test")),
            (shared / "manifest.json").resolve(),
        )
        if "calibration" not in ds:
            ds["calibration"] = representative(ds, cfg["quantization"]["representative_samples"])
        ds["calibration_sha256"] = hashlib.sha256(ds["calibration"].tobytes()).hexdigest()
    order = search.schedule(cfg)
    store = folder / "optuna_history.json"
    history = reconcile(report, store, folder, order, cfg)
    report.initialize()
    entries = history["trials"]

    done = len(report.prefix)
    previous_seconds = sum(float(r["total_trial_time_s"]) for r in report.prefix)
    logger.info(
        "Resume=%s finalized=%d/%d starting_trial=%s",
        resuming,
        done,
        len(order),
        done + 1 if done < len(order) else "complete",
    )
    if done:
        cumulative(report.prefix, cfg, previous_seconds, started, entries)

    def persist():
        try:
            write_json(store, history)
        except OSError as exc:
            raise Conflict("Could not persist trial history") from exc

    studies = {}
    for name in dict.fromkeys(order):
        count = sum(entry["study_id"] == name and bool(entry.get("final")) for entry in entries)
        studies[name] = search.study(cfg, name, count)
    for i, name in enumerate(order, 1):
        study = studies[name]
        options = search.choices(cfg, name)
        entry = entries[i - 1] if i <= len(entries) else None
        if entry and entry["study_id"] != name:
            raise Conflict("Proposal study mismatch")
        if entry and entry.get("final"):
            search.replay(study, options, entry["params"], entry["final"])
            continue
        recovering = entry is not None
        if recovering:
            if entry["params"].keys() != options.keys() or any(
                v not in options[k] for k, v in entry["params"].items()
            ):
                raise Conflict("Persisted proposal outside search space")
            logger.info(
                "[RESUME] Recovering unfinished Trial %03d; restored architecture and platform %s",
                i,
                entry["params"].get("platform", name),
            )
            study.enqueue_trial(entry["params"])
        if name != "joint":
            logger.info(
                "%s Separate platform=%s platform_trial=%d/%d",
                trial_label(i, len(order)),
                name,
                order[:i].count(name),
                order.count(name),
            )
        trial = study.ask()
        params = {k: trial.suggest_categorical(k, v) for k, v in options.items()}
        if entry is None:
            entry = dict(study_id=name, params=params)
            entries.append(entry)
            persist()
        rows = report.read()
        old = rows[-1] if len(rows) == i else None
        measured, final = attempt(
            cfg, data, folder, report, entry, old, i, name, persist, recovering
        )
        search.tell(study, trial, final)
        entry.update(final=final, before_final=measured)
        persist()
        report.change(i, measured, final)
        report.prefix.append(final)
        logger.info(
            "%s Optuna=%s %s",
            trial_label(i, len(order)),
            "COMPLETE" if final["objective_f1"] else "FAIL",
            display(
                final,
                "trial_status measurement_status platform valid_candidate skipped training_status training_cache_hit epochs training_time_s "
                "measurement_time_s total_trial_time_s val_accuracy macro_f1 test_accuracy test_macro_f1 latency_ms "
                "energy_mj objective_f1 objective_energy_mj training_failure_reason",
            ),
        )
        cumulative(report.prefix, cfg, previous_seconds, started, entries)
    from .analysis import pareto

    points = [
        (float(r["objective_f1"]), float(r["objective_energy_mj"]))
        for r in report.prefix
        if r["valid_candidate"] == "1"
    ]
    front = set(pareto(points))
    logger.info(
        "Study complete finalized=%d feasible_pareto_candidates=%d report=%s log=%s history=%s",
        len(report.prefix),
        sum(p in front for p in points),
        report.path,
        folder / "nas.log",
        store,
    )
