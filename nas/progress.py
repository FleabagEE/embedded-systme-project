"""NAS host events shared by the console and append-only study log."""

import logging
import sys
from collections import Counter
from contextlib import contextmanager
from time import monotonic

from .protocol import feasible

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


def cumulative(rows, cfg, previous_seconds, started):
    budget = cfg["environment"]["trials"]
    platforms = cfg["search"]["platforms"]
    count = len(rows)
    total = sum(float(row["total_trial_time_s"]) for row in rows)
    average = total / count if count else 0
    elapsed = previous_seconds + monotonic() - started
    sampled = Counter(row["platform"] for row in rows)
    logger.info(
        "Progress %d/%d (%.1f%%) valid=%d infeasible=%d measurement_errors=%d hardware_skips=%d "
        "training_cache_hits=%d cumulative_training_s=%.1f active_study_elapsed_s=%.1f "
        "average_trial_s=%.1f estimated_remaining_s=%.1f estimated_total_s=%.1f sampled=%s",
        count,
        budget,
        100 * count / budget,
        sum(r["valid_candidate"] == "1" for r in rows),
        sum(r["measurement_status"] != "error" and not feasible(r, cfg) for r in rows),
        sum(r["measurement_status"] == "error" for r in rows),
        sum(r["skipped"] == "1" for r in rows),
        sum(r["training_cache_hit"] == "1" for r in rows),
        sum(float(r["training_time_s"]) for r in rows),
        elapsed,
        average,
        average * (budget - count),
        elapsed + average * (budget - count),
        {p: sampled[p] for p in platforms},
    )
