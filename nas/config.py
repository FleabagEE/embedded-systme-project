"""Resolved settings shared by the CLI, notebook and analysis."""

import copy
import hashlib
import importlib.metadata as metadata
import json
import math
import platform
import re
import subprocess
import warnings
from pathlib import Path

import yaml

from .audio import validate_stride, window_samples
from .protocol import energy_reference

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = ROOT / "configs/nas.yaml"
BOARDS = ("RP2040", "ESP32-S3", "Pi4")


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def board_value(mapping, board, mel):
    value = mapping[board]
    return value[str(mel)] if isinstance(value, dict) else value


PLATFORM_FIELDS = {
    "application": (
        "platform_power_mw",
        "ram_platform_kib",
        "weights_in_ram",
        "fixed_runtime_overhead_bytes",
    ),
    "proxy": ("macs_per_ms", "frontend_ms_64"),
}


def canonical_experiment(cfg):
    """Compare resolved experiments, preserving the reference used by older studies."""
    result = copy.deepcopy(cfg)
    result["application"]["energy_reference_mj"] = energy_reference(cfg)
    for section, keys in PLATFORM_FIELDS.items():
        for key in keys:
            result[section][key] = {b: cfg[section][key][b] for b in cfg["search"]["platforms"]}
    if result["training"]["monitor"] == "val_acc":
        result["training"]["monitor"] = "val_accuracy"
    return result


# Migration only: these keys existed in settings and immutable study snapshots.
LEGACY_HIL_FIELDS = {
    "hil_frontend_confirmed",
    "hil_timeout_resume_coordinated",
    "hil_128_confirmed",
}


def migrate_environment(env):
    obsolete = env.keys() & LEGACY_HIL_FIELDS
    if obsolete:
        warnings.warn(f"Ignoring obsolete environment fields: {', '.join(sorted(obsolete))}")
    return {k: v for k, v in env.items() if k not in obsolete}


def load_config(path, environment_overrides=None):
    default = yaml.safe_load(DEFAULTS.read_text())
    cfg = copy.deepcopy(default)
    supplied = yaml.safe_load(Path(path).read_text())
    if not isinstance(supplied, dict):
        raise ValueError("Settings must be a YAML mapping; see configs/nas.yaml")
    for section, fields in supplied.items():
        if section not in cfg:
            raise ValueError(f"Unknown section {section!r}; choose from {list(cfg)}")
        if not isinstance(fields, dict):
            raise ValueError(f"{section} must contain a mapping of named settings")
        if section == "environment":
            fields = migrate_environment(fields)
        unknown = fields.keys() - cfg[section].keys()
        if unknown:
            raise ValueError(
                f"Unknown fields in {section}: {unknown}; see configs/nas.yaml for supported names"
            )
        cfg[section].update(fields)
    if environment_overrides:
        cfg["environment"].update(migrate_environment(environment_overrides))
    a, e, s, t, q = (
        cfg[k] for k in ("application", "environment", "search", "training", "quantization")
    )

    def require(condition, field):
        if not condition:
            for section, defaults in default.items():
                if field in defaults:
                    raise ValueError(
                        f"Invalid {section}.{field}={cfg[section][field]!r}; "
                        f"use a supported value (default {defaults[field]!r})"
                    )
            raise ValueError(field)

    def number(v, minimum=0):
        return type(v) in (float, int) and math.isfinite(v) and v >= minimum

    for section, fields in default.items():
        for key, val in fields.items():
            if type(val) is bool:
                require(type(cfg[section][key]) is bool, key)
    window_samples(a["L_s"])
    validate_stride(a["S_s"])
    ref = a["energy_reference_mj"]
    require(ref is None or (number(ref) and ref > 0), "energy_reference_mj")
    require(a["energy_limit_mj"] is None or number(a["energy_limit_mj"]), "energy_limit_mj")
    for key, choices in dict(
        host=("local", "colab"),
        measurement=("proxy", "HIL"),
        sampler=("MOTPE", "Random", "NSGA-II"),
        hw_selection=("joint", "separate"),
    ).items():
        require(e[key] in choices, key)
    require(
        isinstance(e["run_name"], str)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", e["run_name"]),
        "run_name",
    )
    for key in (
        ("local_dataset_path",) if e["host"] == "local" else ("dataset_drive_path", "output_root")
    ):
        require(
            isinstance(e[key], str) and e[key].strip(),
            f"environment.{key}: provide a nonempty path for {e['host']} execution",
        )
    for key in (
        "feature_cache_dir",
        "local_cache_dir",
        "local_dataset_path",
        "raw_archive",
        "training_cache_dir",
    ):
        require(e[key] is None or (isinstance(e[key], str) and e[key].strip()), key)
    for group, keys in [
        (e, ["trials", "n_startup_trials"]),
        (t, ["epochs", "batch_size"]),
        (q, ["representative_samples"]),
    ]:
        for key in keys:
            require(type(group[key]) is int and group[key] > 0, key)
    require(type(e["population_size"]) is int and e["population_size"] >= 2, "population_size")
    if e["sampler"] == "NSGA-II" and e["run_name"] == default["environment"]["run_name"]:
        e["run_name"] += "_nsga2"
    require(q["representative_samples"] == 200, "representative_samples must be 200")
    for group, key in [(t, "patience"), (e, "sampler_seed"), (t, "training_seed")]:
        require(type(group[key]) is int and 0 <= group[key] < 2**32, key)
    for group, key in [(e, "measurement_timeout_s"), (e, "poll_interval_s"), (t, "learning_rate")]:
        require(number(group[key]) and group[key] > 0, key)
    require(q["mode"] == "int8_ptq", "mode")
    require(s["depth"] == 3, "depth")
    require(t["monitor"] in ("val_loss", "val_acc", "val_accuracy"), "monitor")
    if t["monitor"] == "val_acc":
        t["monitor"] = "val_accuracy"
    for key in ("optimizer", "training_crops", "online_augmentation"):
        require(t[key] == default["training"][key], key)

    def subset(values, allowed):
        return (
            isinstance(values, list)
            and values
            and len(set(map(str, values))) == len(values)
            and all(any(type(v) is type(x) and v == x for x in allowed) for v in values)
        )

    require(subset(s["platforms"], BOARDS), "platforms")
    for key in ("mel_bins", "blocks_per_stage", "conv_types", "kernels"):
        require(subset(s[key], ([64, 128] if key == "mel_bins" else default["search"][key])), key)
    require(
        isinstance(s["widths_by_stage"], list)
        and len(s["widths_by_stage"]) == 3
        and all(
            subset(v, allowed)
            for v, allowed in zip(s["widths_by_stage"], default["search"]["widths_by_stage"])
        ),
        "widths_by_stage",
    )
    active = s["platforms"]
    for section, keys in PLATFORM_FIELDS.items():
        for key in keys:
            # Inherited list positions always belong to the default board order.
            order = active if key in supplied.get(section, {}) else default["search"]["platforms"]
            value = cfg[section][key]
            if isinstance(value, list):
                require(
                    len(value) == len(order),
                    f"{section}.{key} needs {len(order)} entries for {order}",
                )
                mapping = dict(zip(order, value))
            else:
                require(isinstance(value, dict) and set(active) <= value.keys() <= set(BOARDS), key)
                mapping = value
            for board, value in mapping.items():
                if isinstance(value, dict):
                    require(key in ("weights_in_ram", "fixed_runtime_overhead_bytes"), key)
                    require(len(value) == len(set(map(str, value))), key)
                    value = {str(k): v for k, v in value.items()}
                    require(set(map(str, s["mel_bins"])) <= value.keys() <= {"64", "128"}, key)
                    mapping[board] = value
                for v in value.values() if isinstance(value, dict) else [value]:
                    if key == "weights_in_ram":
                        require(type(v) is bool, key)
                    elif key == "fixed_runtime_overhead_bytes":
                        require(type(v) is int and v >= 0, key)
                    else:
                        require(number(v) and v > 0, key)
            cfg[section][key] = {board: mapping[board] for board in active}
    if any(
        board_value(a["fixed_runtime_overhead_bytes"], b, m) == 0
        for b in s["platforms"]
        for m in s["mel_bins"]
    ):
        warnings.warn("Zero fixed runtime overhead is an uncalibrated RAM assumption.")
    return cfg


def versions():
    packages = [
        "tensorflow",
        "keras",
        "optuna",
        "numpy",
        "librosa",
        "soundfile",
        "PyYAML",
        "matplotlib",
        "soxr",
        "scipy",
    ]
    if platform.python_version_tuple()[:2] == ("3", "12"):
        packages.append("tf-keras")
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return {
        "python": platform.python_version(),
        "git_sha": sha.stdout.strip() or "unknown",
        **{p: metadata.version(p) for p in packages},
    }
