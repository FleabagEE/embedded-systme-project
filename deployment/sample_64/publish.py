"""Publish the three packaged requests to a fresh worker directory, one at a time."""

import argparse
import hashlib
import json
import time
import uuid
from pathlib import Path

import yaml
from protocol import OBJECTIVE_POLICY, Report, atomic, fields, penalty_values, write_json

PACKAGE = Path(__file__).resolve().parent


def publish(destination, timeout=None):
    saved = yaml.safe_load((PACKAGE / "config.txt").read_text())
    (template,) = Report(PACKAGE, saved["run_id"]).read()
    settings = saved["settings"]
    env = settings["environment"]
    saved["objective_policy"] = OBJECTIVE_POLICY
    destination.mkdir(parents=True, exist_ok=False)
    saved["run_id"] = str(uuid.uuid4())
    atomic(destination / "config.txt", yaml.safe_dump(saved, sort_keys=False).encode())
    manifests = destination / "features_64"
    manifests.mkdir()
    atomic(manifests / "manifest.json", (PACKAGE / "features_64/manifest.json").read_bytes())
    report = Report(destination, saved["run_id"])
    for number in range(1, 4):
        base = f"trial_{number:03}"
        request = json.loads((PACKAGE / f"{base}_config.json").read_text())
        content = (PACKAGE / f"{base}_dummy.tflite").read_bytes()
        if hashlib.sha256(content).hexdigest() != request["dummy_sha256"]:
            raise ValueError(f"Model hash mismatch for {base}")
        attempt = str(uuid.uuid4())
        request.update(
            run_id=saved["run_id"],
            attempt_id=attempt,
            trained_input_metadata=f"{base}_{attempt}_trained_input.json",
        )
        board = request["platform"]
        ratio, penalty = penalty_values(dict(request, measurement_status="pending"), settings)
        row = {
            **template,
            **fields({k: v for k, v in request.items() if k in template}),
            **fields(
                dict(
                    study_id=board,
                    model_hash=request["dummy_sha256"],
                    violation_ratio=ratio,
                    penalty_energy_mj=penalty,
                )
            ),
        }
        report.change(number, None, row)
        atomic(destination / f"{base}_dummy.tflite", content)
        write_json(destination / f"{base}_config.json", request)
        started = time.monotonic()
        print(f"Published {base} for {board} in {destination}", flush=True)
        result = report.wait(
            row, started + (timeout or env["measurement_timeout_s"]), env["poll_interval_s"]
        )
        ratio, penalty = penalty_values(result, settings)
        final = {
            **result,
            **fields(
                dict(
                    trial_status="finalized",
                    training_status="error",
                    training_failure_reason="measurement_only_sample",
                    training_cache_hit=0,
                    training_time_s=0,
                    epochs=0,
                    skipped=0,
                    valid_candidate=0,
                    objective_f1=0,
                    violation_ratio=ratio,
                    penalty_energy_mj=penalty,
                    objective_energy_mj=penalty,
                    total_trial_time_s=time.monotonic() - started,
                )
            ),
        }
        report.change(number, result, final)
        report.prefix.append(final)
        print(f"{base}: {result['measurement_status']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--timeout", type=float, help="Seconds per request (default from config.txt)"
    )
    args = parser.parse_args()
    if args.timeout is not None and args.timeout <= 0:
        parser.error("timeout must be positive")
    publish(args.destination, args.timeout)
