"""Validation-F1/energy fronts and normalized 2D hypervolume on finalized attempts."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from .config import digest
from .protocol import LEGACY_POLICY, Report, verify_outcome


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


def analyze(paths, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
    table, front_rows, common = [], [], None
    for run_index, path in enumerate(map(Path, paths)):
        color = f"C{run_index % 10}"
        saved = yaml.safe_load((path / "config.txt").read_text())
        cfg = saved["settings"]
        env, app = cfg["environment"], cfg["application"]
        rows = [r for r in Report(path, saved["run_id"]).read() if r["trial_status"] == "finalized"]
        if not rows:
            raise ValueError(f"No finalized trials: {path}")
        policy = saved.get("objective_policy", LEGACY_POLICY)
        match = digest(
            [
                app,
                policy,
                cfg["search"],
                cfg["training"],
                cfg["quantization"],
                cfg["proxy"],
                saved["cache_fingerprints"],
                env["trials"],
                len(rows),
                env["sampler_seed"],
                env["n_startup_trials"],
                env["training_cache"],
                env["measurement"],
                env["measurement_timeout_s"],
            ]
        )
        if common is not None and match != common:
            raise ValueError(
                "Comparison requires matched budget, completed count, seeds, inputs, constraints and cache policy"
            )
        common = match
        ref = max(app["platform_power_mw"].values()) * app["S_s"]
        board_counts = {b: 0 for b in cfg["search"]["platforms"]}
        points, series = [], []
        hw_completed = proxy_completed = issued = errors = skips = epochs = restarts = 0
        seconds = 0.0
        timed_hardware = 0
        scatter_labeled = False
        for i, r in enumerate(rows, 1):
            verify_outcome(r, cfg, policy)
            board_counts[r["platform"]] += 1
            restarts += int(r["restart_count"])
            issued += bool(r["model_hash"])
            errors += r["measurement_status"] == "error"
            complete = r["measurement_status"] in {"valid", "infeasible"}
            hw_completed += complete and env["measurement"] == "HIL"
            proxy_completed += complete and env["measurement"] == "proxy"
            timed_hardware += bool(
                complete
                and env["measurement"] == "HIL"
                and r["latency_ms"]
                and r["inference_latency_ms"]
            )
            skips += int(r["skipped"])
            epochs += int(r["epochs"])
            seconds += float(r["training_time_s"])
            valid = r["valid_candidate"] == "1"
            if valid:
                points.append((float(r["macro_f1"]), float(r["energy_mj"])))
            if r["latency_ms"] and r["energy_mj"]:
                axes[1, 2].scatter(
                    float(r["latency_ms"]),
                    float(r["energy_mj"]),
                    marker="o" if valid else "x",
                    alpha=0.65,
                    color=color,
                    label=None if scatter_labeled else path.name,
                )
                scatter_labeled = True
            item = dict(
                run=path.name,
                finalized_attempts=i,
                finalized_requests_issued=issued,
                hardware_completed=hw_completed,
                hardware_timed=timed_hardware,
                proxy_completed=proxy_completed,
                errors=errors,
                restarted_attempts=restarts,
                feasible=len(points),
                hypervolume=hypervolume(points, ref),
                training_seconds=seconds,
                epochs=epochs,
                canceled=skips,
                skip_rate=skips / i,
                **board_counts,
            )
            table.append(item)
            series.append(item)
        front = pareto(points)
        for r in rows:
            if (
                r["valid_candidate"] == "1"
                and (float(r["macro_f1"]), float(r["energy_mj"])) in front
            ):
                front_rows.append(
                    dict(
                        run=path.name,
                        trial_num=r["trial_num"],
                        platform=r["platform"],
                        architecture_id=r["architecture_id"],
                        macro_f1=r["macro_f1"],
                        energy_mj=r["energy_mj"],
                    )
                )
        axes[0, 0].plot([e for _, e in front], [f for f, _ in front], "o-", label=path.name)
        for ax, key in [
            (axes[0, 1], "hypervolume"),
            (axes[1, 0], "training_seconds"),
            (axes[1, 1], "skip_rate"),
        ]:
            ax.plot(
                [v["finalized_attempts"] for v in series], [v[key] for v in series], label=path.name
            )
        for b in board_counts:
            axes[0, 2].plot(
                [v["finalized_attempts"] for v in series],
                [v[b] for v in series],
                label=f"{path.name} {b}",
            )
    for ax, x, y in [
        (axes[0, 0], "Energy per window (mJ)", "Feasible validation macro-F1"),
        (axes[0, 1], "Finalized attempts", "Normalized hypervolume"),
        (axes[0, 2], "Finalized attempts", "Cumulative board allocation"),
        (axes[1, 0], "Finalized attempts", "Actual training seconds"),
        (axes[1, 1], "Finalized attempts", "Hardware-induced skip fraction"),
        (axes[1, 2], "Combined latency (ms)", "Energy per window (mJ), × invalid"),
    ]:
        ax.set(xlabel=x, ylabel=y)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize="small")
    fig.savefig(output / "search.png", dpi=140)
    plt.close(fig)
    for filename, records, cols in [
        ("progress.csv", table, list(table[0])),
        (
            "pareto.csv",
            front_rows,
            ["run", "trial_num", "platform", "architecture_id", "macro_f1", "energy_mj"],
        ),
    ]:
        with (output / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            writer.writerows(records)
