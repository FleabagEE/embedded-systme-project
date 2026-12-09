"""NAS host events shared by the console and append-only study log."""

import logging
import sys
from collections import Counter
from contextlib import contextmanager
from time import monotonic

from .protocol import measurement_outcome

logger = logging.getLogger("nas.progress")
logger.setLevel(logging.INFO)
logger.propagate = False


def event(message):
    if logger.handlers:
        logger.info(message)
    else:
        print(message, flush=True)


@contextmanager
def study_log(folder):
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(folder / "nas.log", encoding="utf-8"),
    ]
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
        logger.addHandler(handler)
    try:
        yield
    except KeyboardInterrupt:
        logger.info("Study interrupted")
        raise
    except Exception:
        logger.exception("Study failed")
        raise
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()


def trial_label(number, total):
    return f"[Trial {int(number):03}/{total:03}]"


def display(row, keys):
    return " ".join(f"{k}={row.get(k) or 'N/A'}" for k in keys.split())


def restarted_requests(entry):
    return sum(
        a.get("request_publication_verified", False)
        for a in entry.get("restarted_attempts", {}).values()
    )


def cumulative(rows, cfg, previous_seconds, started, entries):
    budget = cfg["environment"]["trials"]
    platforms = cfg["search"]["platforms"]
    count = len(rows)
    total = sum(float(row["total_trial_time_s"]) for row in rows)
    average = total / count if count else 0
    elapsed = previous_seconds + monotonic() - started
    sampled = Counter(row["platform"] for row in rows)
    kinds = [measurement_outcome(r, cfg)[0] for r in rows]
    outcomes = Counter(kinds)
    hil = cfg["environment"]["measurement"] == "HIL"
    verified = outcomes["feasible"] + outcomes["infeasible"]
    restarted_seconds = sum(e.get("known_restarted_training_s", 0) for e in entries[:count])
    logger.info(
        "Progress %d/%d (%.1f%%) valid=%d infeasible=%d measurement_errors=%d hardware_skips=%d "
        "finalized_requests_issued=%d known_requests_issued=%d hardware_outcomes=%d hardware_errors=%d proxy_outcomes=%d optuna_failed=%d training_executions=%d training_cache_hits=%d cumulative_training_s=%.1f active_study_elapsed_s=%.1f "
        "average_trial_s=%.1f estimated_remaining_s=%.1f estimated_total_s=%.1f sampled=%s",
        count,
        budget,
        100 * count / budget,
        sum(r["valid_candidate"] == "1" for r in rows),
        outcomes["infeasible"],
        outcomes["error"],
        sum(r["skipped"] == "1" for r in rows),
        sum(bool(r["model_hash"]) for r in rows),
        sum(bool(r["model_hash"]) for r in rows)
        + sum(restarted_requests(e) for e in entries[:count]),
        verified if hil else 0,
        sum(hil and bool(r["model_hash"]) and kind == "error" for r, kind in zip(rows, kinds)),
        0 if hil else verified,
        sum(r["objective_f1"] == "" for r in rows),
        sum(float(r["training_time_s"]) > 0 or int(r["epochs"]) > 0 for r in rows),
        sum(r["training_cache_hit"] == "1" for r in rows),
        sum(float(r["training_time_s"]) for r in rows) + restarted_seconds,
        elapsed,
        average,
        average * (budget - count),
        elapsed + average * (budget - count),
        {p: sampled[p] for p in platforms},
    )
