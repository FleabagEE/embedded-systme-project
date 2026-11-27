"""Single sequential host lifecycle for proxy and shared-file HIL."""

import copy
import hashlib
import json
import time
import uuid
import warnings
import tensorflow as tf
from quantization.validate_int8 import TFLiteRunner
from pathlib import Path

import yaml

from . import search
from .config import ROOT, board_value, digest, versions
from .data import CLASS_NAMES, datasets, representative, sha
from .model import activation_peak, build, export, macs
from .protocol import (
    COLUMNS,
    HW,
    Conflict,
    Report,
    atomic,
    feasible,
    fields,
    lock,
    proxy,
    write_json,
    verify_outcome,
)
from .train import train


def params_from_request(folder, row):
    req = json.loads((folder / f"trial_{int(row['trial_num']):03}_config.json").read_text())
    if any(
        str(req[k]) != row[k]
        for k in ("run_id", "trial_num", "attempt_id", "platform", "architecture_id", "mel_bins")
    ):
        raise Conflict("Request identity differs from CSV")
    if (
        digest([req["architecture"], req["frontend"]]) != row["architecture_id"]
        or req.get("dummy_sha256", "") != row["model_hash"]
    ):
        raise Conflict("Request architecture or dummy hash differs from CSV")
    if (
        row["model_hash"]
        and sha(folder / f"trial_{int(row['trial_num']):03}_dummy.tflite") != row["model_hash"]
    ):
        raise Conflict("Dummy artifact differs from the published request")
    params = {"mel_bins": req["mel_bins"]}
    if row["study_id"] == "joint":
        params["platform"] = req["platform"]
    for i, stage in enumerate(req["architecture"], 1):
        for k, v in stage.items():
            params[f"s{i}_{k}"] = "x".join(map(str, v)) if k == "kernel" else v
    return params


def semantic(cfg):
    result = copy.deepcopy(cfg)
    for k in (
        "host",
        "resume",
        "local_dataset_path",
        "dataset_drive_path",
        "output_root",
        "feature_cache_dir",
        "local_cache_dir",
        "raw_archive",
    ):
        result["environment"].pop(k, None)
    return result


def setup(folder, cfg, data):
    path = folder / "config.txt"
    fingerprints = {m: d["fingerprint"] for m, d in data.items()}
    actual = versions()
    if path.exists():
        saved = yaml.safe_load(path.read_text())
        if not cfg["environment"]["resume"]:
            raise FileExistsError("Run exists and resume is disabled")
        if (
            semantic(saved["settings"]) != semantic(cfg)
            or fingerprints != saved["cache_fingerprints"]
            or saved["versions"] != actual
        ):
            raise ValueError(
                "Resume settings, runtime versions, git SHA or cache fingerprints differ"
            )
        return saved["run_id"]
    if any(p.name != ".host.lock" for p in folder.iterdir()):
        raise Conflict("Run folder contains files without resolved config")
    run_id = str(uuid.uuid4())
    saved = dict(
        run_id=run_id,
        settings=cfg,
        versions=actual,
        cache_fingerprints=fingerprints,
        assumptions=[
            "Platform powers and reference RAM are user assumptions.",
            "Estimated RAM = live INT8 activations + optional TFLite file size + fixed overhead.",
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
        or len(entries) > len(rows) + 1
        or max(len(rows), len(entries)) > len(schedule)
    ):
        raise Conflict("History does not match the run budget or identity")
    if any(int(p.name.split("_")[1]) > len(rows) for p in folder.glob("trial_*_config.json")):
        raise Conflict("Published request has no matching CSV row")
    for i, row in enumerate(rows):
        if row["study_id"] != schedule[i]:
            raise Conflict("Study allocation changed")
        if i == len(entries):
            entries.append(dict(params=params_from_request(folder, row), study_id=row["study_id"]))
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
            if row != entry["before_final"]:
                raise Conflict("Interrupted finalization conflicts with current CSV")
            verify_outcome(final, cfg)
            report.change(i + 1, row, final)
        if entry.get("final"):
            report.prefix.append(entry["final"])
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


def publish_request(cfg, data, folder, report, entry, old, number, study_id, persist):
    env, app = cfg["environment"], cfg["application"]
    params = entry["params"]
    mel, board = params["mel_bins"], params.get("platform", study_id)
    stages = search.architecture(params)
    ds = data[mel]
    spec = ds["manifest"]["frontend"]
    shape = ds["train"][0].shape[1:]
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
    try:
        model = build(shape, stages, cfg["training"]["training_seed"])
        request.update(MACs=macs(model), params=model.count_params())
        samples = ds["calibration"]
        content, runner = export(model, samples)
        info = runner.metadata()
        peak = activation_peak(runner)
        weights = len(content) if board_value(app["weights_in_ram"], board, mel) else 0
        overhead = board_value(app["fixed_runtime_overhead_bytes"], board, mel)
        ram = peak + weights + overhead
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
            ram += board_value(app["fixed_runtime_overhead_bytes"], board, mel)
            request.update(
                estimated_ram_bytes=ram, ram_estimator="preconversion_adjacent_int8_shapes"
            )
        else:
            request["ram_estimator"] = "ratio_fallback_1"
        print(f"Dummy export failed: {error}; RAM estimate={request['ram_estimator']}", flush=True)
    ratio = ram / (app["ram_platform_kib"][board] * 1024) if ram is not None else 1.0
    penalty = max(app["platform_power_mw"].values()) * app["S_s"] * (2 + ratio)
    initial = dict.fromkeys(COLUMNS, "")
    initial.update(fields({k: request[k] for k in COLUMNS if k in request}))
    initial.update(
        fields(
            dict(
                study_id=study_id,
                estimated_ram_bytes=ram,
                violation_ratio=ratio,
                penalty_energy_mj=penalty,
                model_hash=request.get("dummy_sha256"),
                trial_status="active",
                measurement_status="error" if error else "pending",
                measurement_failure_reason="dummy_export_error" if error else "",
                restart_count=int(old["restart_count"]) + 1 if old else 0,
            )
        )
    )
    if old:
        if old["architecture_id"] != arch_id:
            raise Conflict("Restart architecture changed")
        previous = entry.setdefault("restarted_attempts", {})
        durations = entry.get("training_seconds_by_attempt", {})
        previous[old["attempt_id"]] = {
            "recorded_training_s": durations.get(old["attempt_id"], old["training_time_s"] or None)
        }
        entry["known_restarted_training_s"] = sum(
            float(r["recorded_training_s"] or 0) for r in previous.values()
        )
        persist()
    report.change(number, old, initial)
    trained_path = folder / f"{base}_trained.tflite"
    if old:
        trained_path.unlink(missing_ok=True)
    if not error:
        atomic(folder / f"{base}_dummy.tflite", content)
    elif old:
        (folder / f"{base}_dummy.tflite").unlink(missing_ok=True)
    write_json(folder / f"{base}_config.json", request)
    print(
        f"{env['run_name']}/{study_id} {env['sampler']} trial {number}/{env['trials']} {board} "
        f"mel={mel} MACs={request.get('MACs')} stages={stages} dummy={'error' if error else 'ready'}",
        flush=True,
    )
    return initial, request, model, error


def attempt(cfg, data, folder, report, entry, old, number, study_id, persist):
    started = time.monotonic()
    env = cfg["environment"]
    initial, request, model, error = publish_request(
        cfg, data, folder, report, entry, old, number, study_id, persist
    )
    ds = data[request["mel_bins"]]
    samples = ds["calibration"]
    trained_path = folder / f"trial_{number:03}_trained.tflite"
    penalty = float(initial["penalty_energy_mj"])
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
            print("Measurement", {k: row[k] for k in HW if row[k]}, flush=True)
        return row

    def record_training(seconds):
        entry.setdefault("training_seconds_by_attempt", {})[initial["attempt_id"]] = seconds
        persist()

    def settle(ended):
        row = report.wait(initial, ended + env["measurement_timeout_s"], env["poll_interval_s"])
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
            folder / "training_cache",
            observe,
            settle,
            record_training,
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
    valid = feasible(measured, cfg) and stats["training_status"] == "completed"
    final = {
        **measured,
        **fields(
            dict(
                **stats,
                trial_status="finalized",
                valid_candidate=int(valid),
                objective_f1=stats["macro_f1"] if valid else 0.0,
                objective_energy_mj=measured["energy_mj"] if valid else penalty,
                total_trial_time_s=time.monotonic() - started,
            )
        ),
    }
    return measured, final


def run(cfg):
    e = cfg["environment"]
    folder = (Path(e["output_root"]) if e["host"] == "colab" else ROOT / "communications") / e[
        "run_name"
    ]
    folder.mkdir(parents=True, exist_ok=True)
    with lock(folder / ".host.lock", blocking=False):
        data = datasets(cfg)
        report = Report(folder, setup(folder, cfg, data))
        for mel, ds in data.items():
            shared = folder / f"features_{mel}"
            shared.mkdir(exist_ok=True)
            write_json(shared / "manifest.json", ds["manifest"])
            print(f"Shared manifest: {(shared / 'manifest.json').resolve()}", flush=True)
            if "calibration" not in ds:
                ds["calibration"] = representative(
                    ds, cfg["quantization"]["representative_samples"]
                )
            ds["calibration_sha256"] = hashlib.sha256(ds["calibration"].tobytes()).hexdigest()
        order = search.schedule(cfg)
        store = folder / "optuna_history.json"
        history = reconcile(report, store, folder, order, cfg)
        entries = history["trials"]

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
            if entry:
                if entry["params"].keys() != options.keys() or any(
                    v not in options[k] for k, v in entry["params"].items()
                ):
                    raise Conflict("Persisted proposal outside search space")
                study.enqueue_trial(entry["params"])
            trial = study.ask()
            params = {k: trial.suggest_categorical(k, v) for k, v in options.items()}
            if entry is None:
                entry = dict(study_id=name, params=params)
                entries.append(entry)
                persist()
            rows = report.read()
            old = rows[-1] if len(rows) == i else None
            measured, final = attempt(cfg, data, folder, report, entry, old, i, name, persist)
            trial.set_user_attr("constraint_violation", 1 - int(final["valid_candidate"]))
            trial.set_user_attr("trial_num", i)
            study.tell(trial, [float(final["objective_f1"]), float(final["objective_energy_mj"])])
            entry.update(final=final, before_final=measured)
            persist()
            report.change(i, measured, final)
            report.prefix.append(final)
            prefix = report.prefix
            print(
                f"Final INT8 val F1={final['macro_f1']} test accuracy={final['test_accuracy']} "
                f"objectives=({final['objective_f1']}, {final['objective_energy_mj']}) penalty={final['penalty_energy_mj']} "
                f"trial={float(final['total_trial_time_s']):.2f}s",
                flush=True,
            )
            for k in (
                "valid_candidate",
                "skipped",
                "training_cache_hit",
                "training_time_s",
                "total_trial_time_s",
            ):
                print(f"  cumulative {k}={sum(float(r[k]) for r in prefix):.2f}")
        print(f"{len(report.read())} finalized trials in {folder}", flush=True)
    return folder
