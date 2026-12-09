"""Shared CSV protocol. flock serializes cooperating writers on ONE filesystem."""

import csv
import errno
import fcntl
import hashlib
import io
import json
import math
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path


COLUMNS = """run_id,study_id,trial_num,attempt_id,platform,architecture_id,L_s,S_s,mel_bins,MACs,params,model_hash,estimated_ram_bytes,violation_ratio,penalty_energy_mj,trial_status,measurement_status,RAM_pass,peak_ram_bytes,flash_bytes,logmel_latency_ms,inference_latency_ms,latency_ms,energy_mj,energy_source,measurement_time_s,measurement_failure_reason,valid_candidate,skipped,training_status,training_cache_hit,val_accuracy_fp32,val_accuracy,macro_f1,test_accuracy,test_macro_f1,epochs,training_time_s,total_trial_time_s,objective_f1,objective_energy_mj,training_failure_reason,restart_count""".split(
    ","
)
WITHOUT_PEAK = [key for key in COLUMNS if key != "peak_ram_bytes"]
LEGACY_POLICY = "validation-macro-f1-window-energy-ram-penalty-v1"
RAM_POLICY = "validation-macro-f1-window-energy-ram-penalty-v2"
OBJECTIVE_POLICY = "validation-macro-f1-window-energy-hil-outcomes-v3"
HW = COLUMNS[COLUMNS.index("measurement_status") : COLUMNS.index("valid_candidate")]
TERMINAL = {"valid", "infeasible", "error"}


class Conflict(RuntimeError):
    """Stop the host on ambiguous, stale or lost shared state."""


class StaleSnapshot(Conflict):
    """Expected state changed before any bytes were written."""


def atomic(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = Path(temp.name)
        try:
            temp.write(content)
            temp.flush()
            os.fsync(temp.fileno())
            os.replace(name, path)
        finally:
            name.unlink(missing_ok=True)


def write_json(path, value):
    atomic(path, json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode())


@contextmanager
def lock(path, blocking=True):
    mode = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, mode)
        except OSError as exc:
            if isinstance(exc, BlockingIOError):
                raise Conflict(f"Another process holds the lock at {path}") from exc
            if exc.errno not in {errno.ENOSYS, errno.EOPNOTSUPP, errno.ENOLCK}:
                raise
            # Some Drive FUSE mounts do not implement flock. Coordinate processes
            # on this host locally; remote timeout/resume still needs the partner.
            local_name = hashlib.sha256(str(path.resolve()).encode()).hexdigest()
            with (Path(tempfile.gettempdir()) / f"nas-{local_name}.lock").open("a+") as local:
                try:
                    fcntl.flock(local, mode)
                except BlockingIOError as busy:
                    raise Conflict(f"Another local process holds the lock for {path}") from busy
                yield
        else:
            yield


def fields(values):
    if values.keys() - set(COLUMNS):
        raise ValueError(f"Unknown columns {values.keys() - set(COLUMNS)}")
    return {k: "" if v is None else str(v) for k, v in values.items()}


class Report:
    def __init__(self, folder, run_id):
        self.path = folder / "report.csv"
        self.run_id = run_id
        self.guard = folder / ".report.lock"
        self.prefix = []

    def initialize(self):
        with lock(self.guard):
            if not self.path.exists():
                atomic(self.path, (",".join(COLUMNS) + "\r\n").encode())

    def read(self):
        return self._snapshot()[0]

    def _snapshot(self):
        try:
            with self.path.open(newline="") as f:
                reader = csv.DictReader(f, strict=True)
                columns = reader.fieldnames
                if columns not in (COLUMNS, WITHOUT_PEAK):
                    raise Conflict("CSV header changed")
                rows = list(reader)
        except FileNotFoundError:
            rows, columns = [], COLUMNS
        except (csv.Error, UnicodeError, OSError) as exc:
            raise Conflict(f"Cannot read a consistent CSV snapshot: {self.path}") from exc
        for i, r in enumerate(rows, 1):
            r.setdefault("peak_ram_bytes", "")
            if (
                None in r
                or None in r.values()
                or r["run_id"] != self.run_id
                or r["trial_num"] != str(i)
                or not r["attempt_id"]
                or r["measurement_status"] not in TERMINAL | {"pending"}
                or r["trial_status"] not in {"active", "finalized"}
                or (r["trial_status"] == "finalized" and r["measurement_status"] == "pending")
                or (i < len(rows) and r["trial_status"] != "finalized")
            ):
                raise Conflict(f"Malformed or out-of-order row {i}")
        if rows[: len(self.prefix)] != self.prefix:
            raise Conflict("A previously finalized row changed or disappeared")
        return rows, columns

    def change(self, number, expected, new):
        """Compare complete current row and prefix, replace, verify entire snapshot."""
        with lock(self.guard):
            for _ in range(3):
                rows, columns = self._snapshot()
                current = rows[number - 1] if number <= len(rows) else None
                if current != expected or len(rows) not in (number - 1, number):
                    raise StaleSnapshot(f"Stale commit for trial {number}")
                if current and current["trial_status"] == "finalized":
                    raise Conflict("Attempt to overwrite finalized trial")
                result = [*rows[: number - 1], new]
                out = io.StringIO(newline="")
                if new.get("peak_ram_bytes"):
                    columns = COLUMNS
                writer = csv.DictWriter(out, fieldnames=columns)
                writer.writeheader()
                writer.writerows({k: r[k] for k in columns} for r in result)
                if self.read() != rows:
                    continue
                atomic(self.path, out.getvalue().encode())
                if self.read() != result:
                    raise Conflict("CSV read-back conflict")
                return new
        raise Conflict("CSV kept changing before commit")

    def active(self, initial):
        rows = self.read()
        if not rows or len(rows) != int(initial["trial_num"]):
            raise Conflict("Active row disappeared")
        row = rows[-1]
        if any(row[k] != initial[k] for k in COLUMNS if k not in HW):
            raise Conflict("Host fields or attempt identity changed")
        if row["measurement_status"] == "pending" and any(row[k] for k in HW[1:]):
            raise Conflict("Partial measurement on pending row")
        return row

    def measurement(self, initial, updates):
        row = self.active(initial)
        if row["measurement_status"] != "pending":
            raise StaleSnapshot("Measurement is already terminal")
        if updates["measurement_status"] not in TERMINAL or set(updates) - set(HW):
            raise Conflict("Obsolete or invalid measurement commit")
        return self.change(int(row["trial_num"]), row, {**row, **fields(updates)})

    def wait(self, initial, deadline, poll, progress=None):
        next_update = 0
        while True:
            row = self.active(initial)
            if row["measurement_status"] != "pending":
                return row
            remaining = deadline - time.monotonic()
            now = time.monotonic()
            if progress and now >= next_update:
                progress(max(0, remaining))
                next_update = now + 10
            if remaining <= 0:
                try:
                    return self.measurement(
                        initial,
                        dict(measurement_status="error", measurement_failure_reason="timeout"),
                    )
                except StaleSnapshot:
                    row = self.active(initial)
                    if row["measurement_status"] in TERMINAL:
                        return row
                    raise
            time.sleep(min(remaining, poll, 10) if progress else min(remaining, poll))


def estimated_ratio(estimate, board, app):
    return (
        float(estimate) / (app["ram_platform_kib"][board] * 1024)
        if estimate not in ("", None)
        else 1.0
    )


def ram_fit(row, cfg):
    """Provisional fit while pending, then only the worker's explicit decision."""
    if row["measurement_status"] == "pending":
        if row.get("estimated_ram_bytes") in (None, ""):
            return None
        return estimated_ratio(row["estimated_ram_bytes"], row["platform"], cfg["application"]) <= 1
    token = str(row.get("RAM_pass", "")).lower()
    return {"1": True, "true": True, "0": False, "false": False}.get(token)


def energy_reference(cfg):
    """mW × seconds = mJ. Historical snapshots used every configured power."""
    app = cfg["application"]
    if app.get("energy_reference_mj") is not None:
        return app["energy_reference_mj"]
    powers = app["platform_power_mw"]
    boards = cfg["search"]["platforms"] if "energy_reference_mj" in app else powers
    return max(powers[b] for b in boards) * app["S_s"]


def penalty_values(row, cfg, policy=OBJECTIVE_POLICY):
    app = cfg["application"]
    ratio = estimated_ratio(row.get("estimated_ram_bytes"), row["platform"], app)
    reference = energy_reference(cfg)
    if policy not in (OBJECTIVE_POLICY, RAM_POLICY, LEGACY_POLICY):
        raise ValueError(f"Unknown objective policy: {policy}")
    if (
        policy != LEGACY_POLICY
        and row["measurement_status"] != "pending"
        and ram_fit(row, cfg) is False
    ):
        ratio = max(1.01, ratio)
        return ratio, 2 * reference * ratio
    return ratio, reference * (2 + ratio)


def nonnegative(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def measurement_outcome(row, cfg):
    """Classify the raw worker snapshot without changing its reported status."""
    status = row["measurement_status"]
    reason = row["measurement_failure_reason"]
    if status not in {"valid", "infeasible"}:
        return "error", reason or status
    fit = ram_fit(row, cfg)
    if fit is False:
        return "infeasible", "RAM limit"
    if status == "infeasible" and reason in {"unsupported_operator", "flash_limit"}:
        return "infeasible", reason
    front, infer, latency, energy = (
        nonnegative(row.get(k))
        for k in ("logmel_latency_ms", "inference_latency_ms", "latency_ms", "energy_mj")
    )
    timing_ok = None not in (front, infer, latency) and math.isclose(
        front + infer, latency, rel_tol=1e-5, abs_tol=0.01
    )
    sources = (
        {"proxy"} if cfg["environment"]["measurement"] == "proxy" else {"measured", "estimated"}
    )
    energy_ok = energy is not None and row["energy_source"] in sources
    limit = cfg["application"]["energy_limit_mj"]
    if timing_ok and latency > float(row["S_s"]) * 1000:
        return "infeasible", "latency exceeds stride"
    if energy_ok and limit is not None and energy > limit:
        return "infeasible", f"energy exceeds {limit} mJ"
    if fit is None:
        return "error", "RAM fit unconfirmed"
    if not timing_ok:
        return "error", "missing, invalid or inconsistent latency"
    if not energy_ok:
        return "error", "missing or invalid energy or energy_source"
    if status == "infeasible":
        return "error", reason or "infeasibility unconfirmed"
    return "feasible", ""


def constraint_failure(row, cfg):
    return measurement_outcome(row, cfg)[1]


def feasible(row, cfg):
    return not constraint_failure(row, cfg)


def quality_available(row, cfg):
    metrics = ["macro_f1", "val_accuracy", "val_accuracy_fp32"]
    if cfg["training"]["test_every_trial"]:
        metrics.extend(["test_accuracy", "test_macro_f1"])
    return row["training_status"] == "completed" and all(
        value is not None and value <= 1 for value in (nonnegative(row.get(k)) for k in metrics)
    )


def objective_fields(row, cfg, policy=OBJECTIVE_POLICY):
    kind, _ = measurement_outcome(row, cfg)
    valid = kind == "feasible" and quality_available(row, cfg)
    if policy == LEGACY_POLICY:
        valid = valid and row["RAM_pass"] == "1"
    ratio, penalty = penalty_values(row, cfg, policy)
    scored = valid or kind == "infeasible" or policy != OBJECTIVE_POLICY
    return fields(
        dict(
            violation_ratio=ratio,
            penalty_energy_mj=penalty,
            valid_candidate=int(valid),
            objective_f1=row["macro_f1"] if valid else (0.0 if scored else None),
            objective_energy_mj=row["energy_mj"] if valid else (penalty if scored else None),
        )
    )


def verify_outcome(row, cfg, policy=OBJECTIVE_POLICY):
    """Validate both scored and valueless outcomes before replay or analysis."""
    try:
        expected = objective_fields(row, cfg, policy)
        consistent = (
            row["measurement_status"] in TERMINAL
            and row["valid_candidate"] == expected["valid_candidate"]
            and float(row["violation_ratio"]) >= 0
            and all(
                (
                    row[k] == ""
                    if v == ""
                    else math.isfinite(float(row[k])) and float(row[k]) == float(v)
                )
                for k, v in expected.items()
            )
        )
        if policy != OBJECTIVE_POLICY and row["training_status"] == "completed":
            consistent = consistent and quality_available(row, cfg)
    except (ValueError, KeyError, TypeError) as exc:
        raise Conflict(f"Malformed final result for trial {row['trial_num']}") from exc
    if not consistent:
        raise Conflict(f"Final result disagrees with raw metrics for trial {row['trial_num']}")


def proxy(initial, cfg, model_size):
    from .audio import SAMPLE_RATE, frame_count, window_samples

    board = initial["platform"]
    a, p = cfg["application"], cfg["proxy"]
    front = p["frontend_ms_64"][board] * int(initial["mel_bins"]) / 64
    front *= frame_count(window_samples(a["L_s"])) / frame_count(SAMPLE_RATE)
    infer = int(initial["MACs"]) / p["macs_per_ms"][board]
    latency = front + infer
    ram = int(initial["estimated_ram_bytes"])
    fits = ram_fit(initial, cfg)
    power = a["platform_power_mw"][board]
    energy = power * (latency / 1000 + 0.25 * max(0, a["S_s"] - latency / 1000))
    reason = ""
    if not fits:
        reason = "ram_limit"
    elif latency > 1000 * a["S_s"]:
        reason = "latency_limit"
    elif a["energy_limit_mj"] is not None and energy > a["energy_limit_mj"]:
        reason = "energy_limit"
    return dict(
        measurement_status="infeasible" if reason else "valid",
        RAM_pass=int(fits),
        peak_ram_bytes=ram,
        flash_bytes=model_size,
        logmel_latency_ms=front,
        inference_latency_ms=infer,
        latency_ms=latency,
        energy_mj=energy,
        energy_source="proxy",
        measurement_time_s=0,
        measurement_failure_reason=reason,
    )
