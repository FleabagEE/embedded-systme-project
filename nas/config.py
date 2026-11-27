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


def load_config(path, environment_overrides=None):
    default = yaml.safe_load(DEFAULTS.read_text())
    cfg = copy.deepcopy(default)
    for section, fields in yaml.safe_load(Path(path).read_text()).items():
        if (
            section not in cfg
            or not isinstance(fields, dict)
            or fields.keys() - cfg[section].keys()
        ):
            raise ValueError(f"Unknown config section or setting in {section}")
        cfg[section].update(fields)
    if environment_overrides:
        cfg["environment"].update(environment_overrides)
    a, e, s, t, q, p = (
        cfg[k]
        for k in ("application", "environment", "search", "training", "quantization", "proxy")
    )

    def require(condition, field):
        if not condition:
            raise ValueError(f"Unsupported or invalid setting: {field}")

    def number(v, minimum=0):
        return type(v) in (float, int) and math.isfinite(v) and v >= minimum

    for section, fields in default.items():
        for key, val in fields.items():
            if type(val) is bool:
                require(type(cfg[section][key]) is bool, key)
    require(all(number(a[k]) and a[k] == 1 for k in ("L_s", "S_s")), "L_s/S_s")
    require(a["energy_limit_mj"] is None or number(a["energy_limit_mj"]), "energy_limit_mj")
    for key, choices in dict(
        host=("local", "colab"),
        measurement=("proxy", "HIL"),
        sampler=("MOTPE", "Random"),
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
        require(isinstance(e[key], str) and e[key].strip(), key)
    for group, keys in [
        (e, ["trials", "n_startup_trials"]),
        (t, ["epochs", "batch_size"]),
        (q, ["representative_samples"]),
    ]:
        for key in keys:
            require(type(group[key]) is int and group[key] > 0, key)
    require(q["representative_samples"] == 200, "representative_samples must be 200")
    for group, key in [(t, "patience"), (e, "sampler_seed"), (t, "training_seed")]:
        require(type(group[key]) is int and 0 <= group[key] < 2**32, key)
    for group, key in [(e, "measurement_timeout_s"), (e, "poll_interval_s"), (t, "learning_rate")]:
        require(number(group[key]) and group[key] > 0, key)
    require(q["mode"] == "int8_ptq" and s["depth"] == 3, "mode/depth")
    require(
        t["optimizer"] == "Adam"
        and t["monitor"] == "val_loss"
        and t["training_crops"] == 3
        and not t["online_augmentation"],
        "training policy",
    )

    def subset(values, allowed):
        return (
            isinstance(values, list)
            and values
            and len(set(map(str, values))) == len(values)
            and all(any(type(v) is type(x) and v == x for x in allowed) for v in values)
        )

    for key in ("platforms", "mel_bins", "blocks_per_stage", "conv_types", "kernels"):
        require(subset(s[key], ([64, 128] if key == "mel_bins" else default["search"][key])), key)
    require(
        len(s["widths_by_stage"]) == 3
        and all(
            subset(v, allowed)
            for v, allowed in zip(s["widths_by_stage"], default["search"]["widths_by_stage"])
        ),
        "widths_by_stage",
    )
    for group, key in [
        (a, "platform_power_mw"),
        (a, "ram_platform_kib"),
        (a, "weights_in_ram"),
        (a, "fixed_runtime_overhead_bytes"),
        (p, "macs_per_ms"),
        (p, "frontend_ms_64"),
    ]:
        require(isinstance(group[key], dict) and set(group[key]) == set(BOARDS), key)
        for board, value in group[key].items():
            if isinstance(value, dict):
                require(key in ("weights_in_ram", "fixed_runtime_overhead_bytes"), key)
                value = {str(k): v for k, v in value.items()}
                require(set(map(str, s["mel_bins"])) <= value.keys() <= {"64", "128"}, key)
                group[key][board] = value
            for v in value.values() if isinstance(value, dict) else [value]:
                if key == "weights_in_ram":
                    require(type(v) is bool, key)
                elif key == "fixed_runtime_overhead_bytes":
                    require(type(v) is int and v >= 0, key)
                else:
                    require(number(v) and v > 0, key)
    if any(
        board_value(a["fixed_runtime_overhead_bytes"], b, m) == 0
        for b in s["platforms"]
        for m in s["mel_bins"]
    ):
        warnings.warn("Zero fixed runtime overhead is an uncalibrated RAM assumption.")
    if e["measurement"] == "HIL":
        require(
            e["hil_frontend_confirmed"] and e["hil_timeout_resume_coordinated"],
            "confirm HIL frontend and coordination",
        )
        require(
            128 not in s["mel_bins"] or e["hil_128_confirmed"],
            "partner confirmation for HIL 128 mel",
        )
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
