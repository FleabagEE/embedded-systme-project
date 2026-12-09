"""Read-only NAS reporting from durable finalized trial slots."""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from .audio import validate_stride
from .config import canonical_experiment, digest
from .protocol import (
    LEGACY_POLICY,
    Report,
    energy_reference,
    measurement_outcome,
    nonnegative,
    verify_outcome,
)
from .progress import restarted_requests


def pareto(points):
    best = -1.0
    front = []
    for f, e in sorted(set(points), key=lambda v: (v[1], -v[0])):
        if f > best:
            front.append((f, e))
            best = f
    return front


def hypervolume(points, reference):
    prev = area = 0.0
    for f, e in pareto(points):
        area += (f - prev) * max(0.0, 1 - e / reference)
        prev = f
    return area


AXES = {
    "finalized_slots": "Finalized trial slots",
    "known_requests_issued": "Known published requests",
    "hardware_valid": "Valid HIL reports",
    "hardware_completed": "Confirmed HIL outcomes",
    "proxy_completed": "Completed proxy evaluations",
    "training_seconds": "Recorded fit time (s)",
    "training_hours": "Recorded fit time (h)",
}
OUTCOMES = (
    "Feasible",
    "RAM infeasible",
    "Latency infeasible",
    "Energy infeasible",
    "Other infeasible",
    "Hardware measurement error",
    "Training failure",
    "Unknown or malformed telemetry",
    "Proxy evaluation error",
)
IDENTITY = ["run", "run_id", "study_id", "trial_num", "attempt_id", "architecture_id", "platform"]
METRICS = [
    "L_s",
    "S_s",
    "average_power_mw",
    "macro_f1",
    "val_accuracy",
    "energy_mj",
    "energy_source",
    "latency_ms",
    "RAM_pass",
    "mel_bins",
]
SELECT = [
    "scope",
    "selection_policy",
    "status",
    *IDENTITY,
    *METRICS,
    "architecture",
    "trained_tflite",
    "artifact_status",
    "artifact_available",
    "config_path",
    "matched_evaluations",
]


def write_table(path, records, columns):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in records:
            writer.writerow(
                {k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()}
            )


def load_run(path, saved=None):
    if saved is None:
        saved = yaml.safe_load((path / "config.txt").read_text())
    cfg = saved["settings"]
    rows = [r for r in Report(path, saved["run_id"]).read() if r["trial_status"] == "finalized"]
    if not rows:
        raise ValueError(f"No finalized trials: {path}")
    policy = saved.get("objective_policy", LEGACY_POLICY)
    for row in rows:
        verify_outcome(row, cfg, policy)
        if (
            any(row[k] not in {"0", "1"} for k in ("training_cache_hit", "skipped"))
            or any(
                nonnegative(row[k]) is None for k in ("training_time_s", "epochs", "restart_count")
            )
            or (row["total_trial_time_s"] and nonnegative(row["total_trial_time_s"]) is None)
        ):
            raise ValueError(f"Invalid training accounting in {path}, slot {row['trial_num']}")
        if (
            row["platform"] not in cfg["search"]["platforms"]
            or float(row["S_s"]) != cfg["application"]["S_s"]
            or (row["L_s"] and float(row["L_s"]) != cfg["application"]["L_s"])
        ):
            raise ValueError(f"Trial {row['trial_num']} disagrees with platform or window settings")
    history_path = path / "optuna_history.json"
    history = json.loads(history_path.read_text()) if history_path.is_file() else {}
    if history and history["run_id"] != saved["run_id"]:
        raise ValueError(f"History belongs to another run: {path}")
    entries = history.get("trials", [])
    for row, entry in zip(rows, entries):
        final = entry.get("final") or {}
        if entry["study_id"] != row["study_id"] or any(
            row[k] != v for k, v in final.items() if k in row
        ):
            raise ValueError(f"History disagrees with trial {row['trial_num']} in {path}")
    return dict(path=path, saved=saved, cfg=cfg, rows=rows, entries=entries, policy=policy)


def conditions(run):
    cfg = canonical_experiment(run["cfg"])
    env = cfg["environment"]
    return {
        **{k: cfg[k] for k in ("search", "application", "training", "quantization", "proxy")},
        **{
            k: env.get(k)
            for k in (
                "measurement",
                "host",
                "sampler_seed",
                "training_cache",
                "n_startup_trials",
                "measurement_timeout_s",
                "poll_interval_s",
            )
        },
        "shared_training_cache": bool(env["training_cache"] and env.get("training_cache_dir")),
        "cache_fingerprints": run["saved"]["cache_fingerprints"],
        "objective_policy": run["policy"],
        "versions": run["saved"].get("versions", {}),
    }


def classify(row, cfg):
    kind, reason = measurement_outcome(row, cfg)
    if row["valid_candidate"] == "1":
        return "Feasible"
    if kind == "infeasible":
        if reason == "RAM limit":
            return "RAM infeasible"
        if reason.startswith("latency"):
            return "Latency infeasible"
        if reason.startswith("energy"):
            return "Energy infeasible"
        return "Other infeasible"
    if row["measurement_status"] == "error" and row["model_hash"]:
        return (
            "Hardware measurement error"
            if cfg["environment"]["measurement"] == "HIL"
            else "Proxy evaluation error"
        )
    if row["training_status"] == "error" and (kind == "feasible" or not row["model_hash"]):
        return "Training failure"
    return "Unknown or malformed telemetry"


def inspect_trials(run, limit, reference):
    cfg, env = run["cfg"], run["cfg"]["environment"]
    boards = dict.fromkeys(cfg["search"]["platforms"], 0)
    counts = Counter()
    points, progress, outcomes = [], [], []
    for i, r in enumerate(run["rows"][:limit], 1):
        entry = run["entries"][i - 1] if i <= len(run["entries"]) else {}
        kind, reason = measurement_outcome(r, cfg)
        primary = classify(r, cfg)
        cached = r["training_cache_hit"] == "1"
        skips = r["skipped"] == "1"
        epochs = int(r["epochs"] or 0) if not cached else 0
        fit = float(r["training_time_s"] or 0) if not cached else 0
        prior = entry.get("restarted_attempts", {})
        durations = {
            k: v
            for k, v in entry.get("training_seconds_by_attempt", {}).items()
            if k != r["attempt_id"]
        }
        for attempt, record in prior.items():
            if record.get("recorded_training_s") is not None:
                durations[attempt] = record["recorded_training_s"]
        if any(nonnegative(value) is None for value in durations.values()):
            raise ValueError(f"Invalid interrupted training duration in {run['path']}")
        recovered = sum(map(float, durations.values()))
        prior_fit = entry.get("known_restarted_training_s", recovered)
        if nonnegative(prior_fit) is None or (durations and float(prior_fit) < recovered - 1e-6):
            raise ValueError("Inconsistent interrupted training history")
        known_fits = sum(float(v) > 0 for v in durations.values())
        counts.update(
            {
                "optuna_failed": not r["objective_f1"],
                "training_cache_hits": cached,
                "training_executions": int(bool(fit or epochs)) + known_fits,
                "epochs": epochs,
                "training_seconds": fit + prior_fit,
                "known_restarted_training_s": prior_fit,
                "restarted_attempts": int(r["restart_count"]),
                "restarts_without_fit_duration": max(0, int(r["restart_count"]) - len(durations)),
                "finalized_requests_issued": bool(r["model_hash"]),
                "known_requests_issued": int(bool(r["model_hash"])) + restarted_requests(entry),
                "hardware_completed": env["measurement"] == "HIL" and kind != "error",
                "hardware_timed": env["measurement"] == "HIL"
                and kind != "error"
                and telemetry_ok(r, cfg),
                "hardware_valid": env["measurement"] == "HIL"
                and r["measurement_status"] == "valid"
                and kind != "error",
                "proxy_completed": env["measurement"] == "proxy" and kind != "error",
                "errors": kind == "error",
                "hardware_errors": primary == "Hardware measurement error"
                and env["measurement"] == "HIL",
                "skipped": skips,
                "skipped_before_fit": r["training_status"] == "skipped",
                "canceled": r["training_status"] == "canceled",
                "resource_skips": skips and kind == "infeasible",
                "error_skips": skips and kind == "error",
                "recorded_trial_seconds": float(r["total_trial_time_s"] or 0),
                "timed_trial_slots": bool(r["total_trial_time_s"]),
            }
        )
        boards[r["platform"]] += 1
        if primary == "Feasible":
            points.append((float(r["macro_f1"]), float(r["energy_mj"])))
        outcomes.append(
            dict(
                r,
                run=run["label"],
                L_s=cfg["application"]["L_s"],
                S_s=cfg["application"]["S_s"],
                average_power_mw=float(r["energy_mj"]) / cfg["application"]["S_s"]
                if kind == "feasible"
                else None,
                latency_deadline_pass=float(r["latency_ms"]) <= 1000 * cfg["application"]["S_s"]
                if timing_ok(r)
                else None,
                primary_outcome=primary,
                outcome_reason=reason,
                telemetry_ok=telemetry_ok(r, cfg),
                measurement_kind=kind,
            )
        )
        progress.append(
            dict(
                run=run["label"],
                run_id=r["run_id"],
                finalized_slots=i,
                finalized_attempts=i,
                training_hours=counts["training_seconds"] / 3600,
                feasible=len(points),
                energy_reference_mj=reference,
                hypervolume=hypervolume(points, reference),
                skip_rate=counts["skipped"] / i,
                resource_skip_rate=counts["resource_skips"] / i,
                error_skip_rate=counts["error_skips"] / i,
                **counts,
                **boards,
            )
        )
        if not counts["timed_trial_slots"]:
            progress[-1]["recorded_trial_seconds"] = None
    return outcomes, progress


def timing_ok(r):
    front, infer, latency = [
        nonnegative(r[k]) for k in ("logmel_latency_ms", "inference_latency_ms", "latency_ms")
    ]
    return (
        r["measurement_status"] in ("valid", "infeasible")
        and None not in (front, infer, latency)
        and math.isclose(front + infer, latency, rel_tol=1e-5, abs_tol=0.01)
    )


def telemetry_ok(r, cfg):
    sources = (
        {"proxy"} if cfg["environment"]["measurement"] == "proxy" else {"estimated", "measured"}
    )
    return (
        timing_ok(r) and nonnegative(r["energy_mj"]) is not None and r["energy_source"] in sources
    )


def frontier(rows):
    feasible = [r for r in rows if r["primary_outcome"] == "Feasible"]
    points = set(pareto([(float(r["macro_f1"]), float(r["energy_mj"])) for r in feasible]))
    return [r for r in feasible if (float(r["macro_f1"]), float(r["energy_mj"])) in points]


def artifact(row, path):
    base = f"trial_{int(row['trial_num']):03}"
    model = path / (base + "_trained.tflite")
    request = path / (base + "_config.json")
    result = dict(
        architecture=None,
        trained_tflite=str(model),
        config_path=str(request),
        artifact_available=model.is_file(),
        artifact_status="missing" if not model.is_file() else "unverified",
    )
    if not request.is_file():
        return result
    req = json.loads(request.read_text())
    if (
        any(
            str(req.get(k)) != row[k]
            for k in (
                "run_id",
                "trial_num",
                "attempt_id",
                "architecture_id",
                "platform",
                "mel_bins",
            )
        )
        or req.get("dummy_sha256", "") != row["model_hash"]
        or digest([req["architecture"], req["frontend"]]) != row["architecture_id"]
    ):
        raise ValueError(f"Request identity mismatch: {request}")
    result["architecture"] = req["architecture"]
    dummy = path / (base + "_dummy.tflite")
    if (
        dummy.is_file()
        and row["model_hash"]
        and hashlib.sha256(dummy.read_bytes()).hexdigest() != row["model_hash"]
    ):
        raise ValueError(f"Dummy model identity mismatch: {dummy}")
    if model.is_file() and req.get("trained_input_metadata"):
        meta = path / req["trained_input_metadata"]
        if meta.resolve().parent != path:
            raise ValueError(f"Unexpected trained metadata path: {meta}")
        if meta.is_file():
            data = json.loads(meta.read_text())
            if (
                any(str(data.get(k)) != row[k] for k in ("run_id", "attempt_id", "trial_num"))
                or hashlib.sha256(model.read_bytes()).hexdigest() != data["model_sha256"]
            ):
                raise ValueError(f"Trained model identity mismatch: {model}")
            result["artifact_status"] = "sha256_verified"
    return result


def select(rows, scope, paths, min_f1, max_energy):
    groups = defaultdict(list)
    for row in rows:
        groups[row["architecture_id"], row["platform"]].append(row)
    # Representative chosen before consulting outcomes; no best-of-repeats bias.
    reps = [dict(group[0], matched_evaluations=len(group)) for group in groups.values()]
    front = frontier(reps)

    def f(r):
        return float(r["macro_f1"])

    def e(r):
        return float(r["energy_mj"])

    if front:
        low_f, high_f = min(map(f, front)), max(map(f, front))
        low_e, high_e = min(map(e, front)), max(map(e, front))

    def distance(r):
        return ((high_f - f(r)) / (high_f - low_f or 1)) ** 2 + (
            (e(r) - low_e) / (high_e - low_e or 1)
        ) ** 2

    choices = [
        ("highest_validation_macro_f1", front, lambda r: (-f(r), e(r))),
        ("lowest_energy", front, lambda r: (e(r), -f(r))),
        ("balanced_distance_to_ideal", front, distance),
        ("min_energy_at_min_f1", [r for r in front if f(r) >= min_f1], e),
        (
            "max_f1_at_max_energy",
            [r for r in front if max_energy is not None and e(r) <= max_energy],
            lambda r: -f(r),
        ),
    ]
    selected = []
    for policy, options, rank in choices:
        result = dict(scope=scope, selection_policy=policy, status="no_match")
        if options:
            r = min(options, key=rank)
            result.update(
                {k: r[k] for k in IDENTITY + METRICS + ["matched_evaluations"]},
                status="selected",
                **artifact(r, paths[r["run"]]),
            )
            for key in ("macro_f1", "val_accuracy", "energy_mj", "latency_ms"):
                result[key] = float(r[key])
            result["RAM_pass"] = r["RAM_pass"].lower() in ("1", "true")
            result["trial_num"] = int(r["trial_num"])
            result["mel_bins"] = int(r["mel_bins"])
        elif policy == "max_f1_at_max_energy" and max_energy is None:
            result["status"] = "budget_unset"
        selected.append(result)
    return selected, front


def analyze(
    paths,
    output,
    *,
    mode=None,
    comparison="strict",
    budget=None,
    reference=None,
    x_axis="finalized_slots",
    energy_scale="linear",
    min_f1=0.0,
    max_energy=None,
    e1=None,
    e4=None,
    stride_sweep=(),
):
    from .report_figures import paired_data, render

    for stride in stride_sweep:
        validate_stride(stride)
    paths = [Path(p).resolve() for p in paths]
    output = Path(output).resolve()
    mode = mode or ("single" if len(paths) == 1 else "compare")
    if (
        not paths
        or len(set(paths)) != len(paths)
        or mode not in ("single", "compare", "global")
        or (mode == "single" and len(paths) != 1)
    ):
        raise ValueError("Select distinct input directories and an appropriate analysis mode")
    if comparison not in ("strict", "exploratory") or (mode == "global" and comparison != "strict"):
        raise ValueError("Global pooling requires strict compatibility")
    if any(output == p or output in p.parents or p in output.parents for p in paths):
        raise ValueError("Use a separate analysis output directory outside each experiment")
    if (output / "report.csv").exists() or (output / "config.txt").exists():
        raise ValueError("Output points at an experiment")
    if x_axis not in AXES or energy_scale not in ("log", "linear"):
        raise ValueError("Unsupported axis; physical hardware attempt counts are unavailable")
    if (
        not 0 <= min_f1 <= 1
        or (max_energy is not None and nonnegative(max_energy) is None)
        or (reference is not None and (not math.isfinite(reference) or reference <= 0))
    ):
        raise ValueError("Invalid quality threshold, energy budget or reference")
    snapshots = [yaml.safe_load((p / "config.txt").read_text()) for p in paths]
    notes = []
    refs = [energy_reference(s["settings"]) for s in snapshots]
    if len(set(refs)) > 1 and (reference is None or comparison == "strict"):
        raise ValueError(
            f"Incompatible energy references {refs}; exploratory comparison requires a common reference"
        )
    runs = [load_run(p, snapshot) for p, snapshot in zip(paths, snapshots)]
    ref = refs[0] if reference is None else reference
    lengths = [len(r["rows"]) for r in runs]
    if budget is not None and (type(budget) is not int or not 1 <= budget <= min(lengths)):
        raise ValueError("Shared budget must be positive and available in every run")
    planned = [r["cfg"]["environment"]["trials"] for r in runs]
    if budget is None and (len(set(lengths)) > 1 or len(set(planned)) > 1):
        if comparison == "strict":
            raise ValueError("Unequal budgets: specify a shared finalized-slot budget")
        notes.append("Partial comparison: unequal budgets; endpoints are not matched.")
    if mode == "compare" and len({r["saved"]["run_id"] for r in runs}) != len(runs):
        notes.append(
            "Duplicate run IDs: these directories are not independent experimental repetitions."
        )
    base = conditions(runs[0])
    names = Counter(p.name for p in paths)
    for i, r in enumerate(runs):
        path = r["path"]
        r["label"] = path.name if names[path.name] == 1 else str(path)
        fingerprints = {str(k): v for k, v in r["saved"]["cache_fingerprints"].items()}
        if any(not fingerprints.get(str(m)) for m in r["cfg"]["search"]["mel_bins"]):
            if len(runs) > 1 and comparison == "strict":
                raise ValueError(f"Missing dataset fingerprints in {path}")
            notes.append(f"{path.name}: incomplete dataset fingerprints.")
        different = [k for k, v in conditions(r).items() if v != base[k]]
        if different:
            msg = f"{r['label']} differs from {runs[0]['label']} in {', '.join(different)}"
            if comparison == "strict":
                raise ValueError(msg)
            notes.append(msg)
        if lengths[i] < planned[i]:
            notes.append(f"{r['label']}: partial run ({lengths[i]}/{planned[i]} finalized slots).")
        if r["saved"].get("resolved_energy_reference_mj", refs[i]) != refs[i]:
            raise ValueError(f"Inconsistent recorded energy reference: {path}")
    methods = {r["cfg"]["environment"]["measurement"] for r in runs}
    if (x_axis.startswith("hardware_") and methods != {"HIL"}) or (
        x_axis == "proxy_completed" and methods != {"proxy"}
    ):
        raise ValueError("The selected evaluation axis does not apply to every run")
    all_rows = []
    progress = []
    summaries = []
    for r in runs:
        rows, series = inspect_trials(r, budget, ref)
        all_rows.extend(rows)
        progress.extend(series)
        env = r["cfg"]["environment"]
        summaries.append(
            dict(
                series[-1],
                L_s=r["cfg"]["application"]["L_s"],
                S_s=r["cfg"]["application"]["S_s"],
                planned_slots=env["trials"],
                available_slots=len(r["rows"]),
                sampler=env["sampler"],
                strategy=env["hw_selection"],
                skip_training=env["skip_training"],
                measurement=env["measurement"],
                objective_policy=r["policy"],
                energy_sources=",".join(
                    sorted({v["energy_source"] for v in rows if v["telemetry_ok"]})
                ),
            )
        )
    hil_runs = {r["label"] for r in runs if r["cfg"]["environment"]["measurement"] == "HIL"}
    sweep_rows = [
        dict(
            row, posthoc_S_s=stride, latency_deadline_pass=float(row["latency_ms"]) <= 1000 * stride
        )
        for row in all_rows
        if row["run"] in hil_runs and timing_ok(row)
        for stride in stride_sweep
    ]
    if stride_sweep and not sweep_rows:
        notes.append("Post-hoc sweep has no eligible recorded HIL timings.")
    sources = {r["energy_source"] for r in all_rows if r["telemetry_ok"]}
    if len(sources) > 1:
        if mode == "global" or (mode == "compare" and comparison == "strict"):
            raise ValueError(f"Incompatible energy sources: {sources}")
        notes.append(
            "Energy sources differ. Interpret front/HV as mixed-source; selection is stratified by source."
        )
    if energy_scale == "log" and any(
        float(r["energy_mj"]) == 0 for r in all_rows if r["valid_candidate"] == "1"
    ):
        raise ValueError("Zero-energy candidates require the linear energy axis")
    byrun = defaultdict(list)
    for r in all_rows:
        byrun[r["run"]].append(r)
    paths_by_run = {r["label"]: r["path"] for r in runs}
    fronts = []
    board_fronts = []
    global_front = []
    selected = []
    for name, rows in byrun.items():
        fronts.extend(frontier(rows))
        for board in sorted({r["platform"] for r in rows}):
            board_fronts.extend(frontier([r for r in rows if r["platform"] == board]))
        if mode != "global":
            if len(sources) > 1:
                for source in sorted(sources):
                    selected.extend(
                        select(
                            [r for r in rows if r["energy_source"] == source],
                            f"{name}/{source}",
                            paths_by_run,
                            min_f1,
                            max_energy,
                        )[0]
                    )
            else:
                selected.extend(select(rows, name, paths_by_run, min_f1, max_energy)[0])
    if mode == "global":
        if len({r["saved"]["run_id"] for r in runs}) != len(runs):
            raise ValueError("Duplicate run IDs cannot be pooled")
        selected, global_front = select(
            sorted(all_rows, key=lambda r: (r["run_id"], int(r["trial_num"]))),
            "global",
            paths_by_run,
            min_f1,
            max_energy,
        )
    if any(output in Path(v).resolve().parents for v in (e1, e4) if v):
        raise ValueError("Keep source paired CSVs outside the analysis output directory")
    pairs = {k: paired_data(Path(v), k) for k, v in (("e1", e1), ("e4", e4)) if v}
    settings = dict(
        mode=mode,
        comparison=comparison,
        budget=budget,
        energy_reference_mj=ref,
        x_axis=x_axis,
        energy_scale=energy_scale,
        min_f1=min_f1,
        max_energy=max_energy,
        output=str(output),
        stride_sweep=list(stride_sweep),
        paired_files={k: str(Path(v).resolve()) for k, v in (("e1", e1), ("e4", e4)) if v},
        warnings=notes,
        runs=[
            dict(
                path=str(r["path"]),
                run_id=r["saved"]["run_id"],
                objective_policy=r["policy"],
                cache_fingerprints=r["saved"]["cache_fingerprints"],
                settings=r["cfg"],
                source_reference_mj=refs[i],
            )
            for i, r in enumerate(runs)
        ],
        repeat_policy="First slot per architecture/platform; pooled order is run_id then trial_num.",
        deployment_status="Selected trained artifacts require final trained-model HIL validation.",
    )
    print(json.dumps(settings, indent=2), flush=True)
    # Stage in a fresh sibling so a failed render cannot truncate source or previous report files.
    import tempfile

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)

        def table(name, rows, cols=None):
            write_table(
                stage / (name + ".csv"),
                rows,
                cols or list(dict.fromkeys(k for row in rows for k in row)),
            )

        if stride_sweep:
            table(
                "posthoc_stride_sweep",
                sweep_rows,
                IDENTITY + ["L_s", "S_s", "posthoc_S_s", "latency_ms", "latency_deadline_pass"],
            )
        table("trial_outcomes", all_rows)
        table("progress", progress)
        table("experiment_summary", summaries)
        for name, rows in [("pareto", fronts), ("pareto_by_platform", board_fronts)]:
            table(name, rows, IDENTITY + METRICS)
        if mode == "global":
            table("pareto_global", global_front, IDENTITY + METRICS + ["matched_evaluations"])
        table("selected_models", selected, SELECT)
        (stage / "selected_models.json").write_text(json.dumps(selected, indent=2))
        render(stage, all_rows, progress, summaries, fronts, global_front, settings, pairs)
        settings["generated_files"] = sorted(p.name for p in stage.iterdir()) + [
            "analysis_settings.json"
        ]
        (stage / "analysis_settings.json").write_text(json.dumps(settings, indent=2))
        output.mkdir(exist_ok=True)
        previous = output / "analysis_settings.json"
        for filename in settings["generated_files"]:
            dest = output / filename
            if (
                dest.is_symlink()
                or (dest.exists() and not dest.is_file())
                or any(dest.resolve() == Path(v).resolve() for v in (e1, e4) if v)
            ):
                raise ValueError(f"Unsafe output destination: {dest}")
        if previous.exists():
            for name in set(json.loads(previous.read_text()).get("generated_files", [])) - set(
                settings["generated_files"]
            ):
                if name in {
                    "pareto_global.csv",
                    "posthoc_stride_sweep.csv",
                    *(
                        f"{prefix}.{ext}"
                        for prefix in ("fig09_e1", "fig10_e4")
                        for ext in ("csv", "pdf", "png")
                    ),
                }:
                    (output / name).unlink(missing_ok=True)
        for p in stage.iterdir():
            p.replace(output / p.name)
    return settings
