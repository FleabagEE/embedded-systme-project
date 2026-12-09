"""Static research figures and the long-form observations used to render them."""

import csv
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


from .analysis import AXES, OUTCOMES, write_table
from .protocol import nonnegative

COLORS = {"RP2040": "#0072B2", "ESP32-S3": "#D55E00", "Pi4": "#009E73"}
STYLES = ["-", "--", "-.", ":"]
MARKERS = ["o", "s", "^", "D", "P", "v", "<", ">"]
PAIR_KEYS = ("architecture_id", "platform", "runtime_id", "quantization_id", "L_s", "S_s", "scope")


def paired_data(path, experiment):
    groups = defaultdict(dict)
    variants = ("random", "trained") if experiment == "e1" else ("estimated", "ina228")
    metrics = (
        ("latency_ms", "peak_ram_bytes", "RAM_pass", "energy_mj")
        if experiment == "e1"
        else ("energy_mj",)
    )
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        wide = "variant" not in (reader.fieldnames or [])
        for source in reader:
            observations = [source]
            if wide:
                if experiment == "e4" and source.get("meter", "").upper() != "INA228":
                    raise ValueError("A wide E4 pair must identify its meter as INA228")
                observations = []
                for variant in variants:
                    prefix = "measured" if variant == "ina228" else variant
                    observations.append(
                        dict(
                            source,
                            pair_id=source.get("pair_id") or source.get("candidate_id"),
                            variant=variant,
                            **{k: source.get(f"{prefix}_{k}", "") for k in metrics},
                        )
                    )
            for row in observations:
                if not all(row.get(k) for k in (*PAIR_KEYS, "pair_id", "variant")):
                    raise ValueError(f"Missing paired identity or measurement scope in {path}")
                group = groups[row["pair_id"], row["platform"]]
                if row["variant"] in group:
                    raise ValueError(f"Duplicate paired observation: {row['pair_id']}")
                group[row["variant"]] = row
    data = []
    for (pair, _), observations in groups.items():
        if set(observations) != set(variants):
            raise ValueError(f"Incomplete or unexpected pair {pair}")
        a, b = (observations[v] for v in variants)
        if any(a[k] != b[k] for k in PAIR_KEYS) or a["platform"] not in COLORS:
            raise ValueError(
                f"Incompatible pair {pair}: identity, platform, runtime, quantization or scope"
            )
        for key in ("L_s", "S_s"):
            if nonnegative(a[key]) in (None, 0):
                raise ValueError(f"Invalid paired {key}")
        start = len(data)
        for metric in metrics:
            raw = [r.get(metric, "") for r in (a, b)]
            if raw == ["", ""]:
                continue
            if (
                metric == "energy_mj"
                and experiment == "e1"
                and (
                    a.get("energy_source") not in {"measured", "estimated", "proxy"}
                    or a.get("energy_source") != b.get("energy_source")
                )
            ):
                raise ValueError(f"E1 energy needs matching energy_source values: {pair}")
            if metric == "RAM_pass":
                values = [{"true": 1, "false": 0, "1": 1, "0": 0}.get(v.lower()) for v in raw]
            else:
                values = [nonnegative(v) for v in raw]
            if None in values:
                raise ValueError(f"Missing or invalid {metric} in pair {pair}")
            x, y = values
            data.append(
                dict(
                    pair_id=pair,
                    **{k: a[k] for k in PAIR_KEYS},
                    metric=metric,
                    energy_source=(
                        a["energy_source"] if experiment == "e1" else "estimated vs INA228"
                    )
                    if metric == "energy_mj"
                    else "",
                    x_variant=variants[0],
                    y_variant=variants[1],
                    x=x,
                    y=y,
                    absolute_relative_error=abs(x - y) / y if y else None,
                    absolute_difference=abs(x - y),
                )
            )
        if len(data) == start:
            raise ValueError(f"No comparable measurements in {pair}")
    if not data:
        raise ValueError(f"Empty paired CSV: {path}")
    by_metric = defaultdict(list)
    for v in data:
        if v["absolute_relative_error"] is not None:
            by_metric[
                v["platform"], v["metric"], v["scope"], v["L_s"], v["S_s"], v["energy_source"]
            ].append(v["absolute_relative_error"])
    for v in data:
        errors = by_metric[
            v["platform"], v["metric"], v["scope"], v["L_s"], v["S_s"], v["energy_source"]
        ]
        v["mean_absolute_relative_error"] = sum(errors) / len(errors) if errors else None
    return data


@matplotlib.rc_context({"pdf.fonttype": 42, "font.size": 10})
def render(stage, rows, progress, summaries, fronts, global_front, settings, pairs):
    names = [s["run"] for s in summaries]

    def groups(records, name):
        return [v for v in records if v["run"] == name]

    boards = {
        name: item["settings"]["search"]["platforms"] for name, item in zip(names, settings["runs"])
    }
    labels = {
        s[
            "run"
        ]: f"{s['run']} · {s['strategy']} {s['sampler']} · L={s['L_s']:g}s S={s['S_s']:g}s · skip={s['skip_training']} · {s['energy_sources'] or s['measurement']}"
        for s in summaries
    }
    scope = settings["comparison"].title()
    ref = settings["energy_reference_mj"]

    def figure(n=1):
        fig, axs = plt.subplots(
            1, n, figsize=(max(7, 4.3 * n), 4.8), layout="constrained", squeeze=False
        )
        return fig, axs[0]

    def save(fig, name, data, keys):
        shared_legend = {}
        for ax in fig.axes:
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.2)
            handles, legends = ax.get_legend_handles_labels()
            if handles:
                unique = dict(zip(legends, handles))
                if name in {"fig09_e1", "fig10_e4"}:
                    ax.legend(
                        unique.values(),
                        unique.keys(),
                        fontsize=7,
                        loc="upper center",
                        bbox_to_anchor=(0.5, -0.2),
                    )
                else:
                    shared_legend.update(unique)
            if name in {"fig03_allocation", "fig08_feasibility"}:
                ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            if name in {"fig03_allocation", "fig06_skip"} or (
                name == "fig02_efficiency" and not settings["x_axis"].startswith("training_")
            ):
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if shared_legend:
            fig.legend(
                shared_legend.values(),
                shared_legend.keys(),
                loc="outside lower center",
                ncols=min(len(shared_legend), 2),
                fontsize=7,
            )
        titles = {
            "fig01_pareto": "Final feasible Pareto front",
            "fig02_efficiency": "Search efficiency",
            "fig03_allocation": "Cumulative hardware allocation",
            "fig04_distribution": "Final platform distribution",
            "fig05_training": "Recorded training effort",
            "fig06_skip": "Training skips by cause",
            "fig07_latency": "Latency and energy per window",
            "fig08_feasibility": "Primary trial outcomes",
            "fig09_e1": "Random-weight and trained-weight agreement",
            "fig10_e4": "Energy estimates and INA228 readings",
        }
        context = {
            "compare": scope + " comparison",
            "global": "Global selection · descriptive",
            "single": "Single study",
        }[settings["mode"]]
        if any(s["available_slots"] < s["planned_slots"] for s in summaries) or (
            settings["budget"] is None and len({s["finalized_slots"] for s in summaries}) > 1
        ):
            context += " · partial runs"
        fig.suptitle(titles[name] + "  |  " + context, fontsize=12)
        write_table(stage / (name + ".csv"), data, keys)
        for ext in ("png", "pdf"):
            fig.savefig(stage / f"{name}.{ext}", dpi=210, bbox_inches="tight")
        plt.close(fig)

    def series(ax, records, x, y, label, i):
        ax.plot(
            [v[x] for v in records],
            [v[y] for v in records],
            STYLES[i % 4],
            label=label,
            marker=".",
            ms=4,
        )

    fig, (ax,) = figure()
    data = []
    front_ids = {(r["run"], r["trial_num"]) for r in fronts}
    global_ids = {(r["run"], r["trial_num"]) for r in global_front}
    for i, name in enumerate(names):
        current = [r for r in groups(rows, name) if r["primary_outcome"] == "Feasible"]
        for r in current:
            data.append(
                dict(
                    r,
                    on_front=(name, r["trial_num"]) in front_ids,
                    on_global_front=(name, r["trial_num"]) in global_ids,
                )
            )
            ax.scatter(
                float(r["energy_mj"]),
                float(r["macro_f1"]),
                color=COLORS[r["platform"]],
                alpha=0.7,
                marker=MARKERS[i % len(MARKERS)],
                label=f"{r['platform']} · {r['energy_source']}",
            )
        front = sorted(groups(fronts, name), key=lambda r: float(r["energy_mj"]))
        ax.plot(
            [float(r["energy_mj"]) for r in front],
            [float(r["macro_f1"]) for r in front],
            STYLES[i % 4],
            marker=MARKERS[i % len(MARKERS)],
            ms=3,
            label=labels[name],
            alpha=0.75,
        )
    if global_front:
        pts = sorted((float(r["energy_mj"]), float(r["macro_f1"])) for r in global_front)
        ax.plot(*zip(*pts), color="black", lw=2, label="Pooled representative front")
    ax.set(
        xscale=settings["energy_scale"],
        xlabel="Energy per window (mJ)",
        ylabel="Validation macro-F1",
    )
    save(
        fig,
        "fig01_pareto",
        data,
        [
            "run",
            "trial_num",
            "architecture_id",
            "platform",
            "energy_source",
            "energy_mj",
            "macro_f1",
            "on_front",
            "on_global_front",
        ],
    )

    fig, (ax,) = figure()
    x = settings["x_axis"]
    for i, name in enumerate(names):
        series(ax, groups(progress, name), x, "hypervolume", labels[name], i)
    max_hv = max(v["hypervolume"] for v in progress)
    ax.set(
        xlabel=AXES[x],
        ylabel=f"Normalized hypervolume (reference {ref:g} mJ)",
        ylim=(0, min(1.02, max_hv * 1.08) if max_hv else 1),
    )
    save(
        fig,
        "fig02_efficiency",
        progress,
        list(dict.fromkeys(["run", "finalized_slots", x, "energy_reference_mj", "hypervolume"])),
    )

    fig, (ax,) = figure()
    allocation = []
    for i, name in enumerate(names):
        current = groups(progress, name)
        for b in boards[name]:
            ax.plot(
                [v["finalized_slots"] for v in current],
                [v[b] for v in current],
                STYLES[i % 4],
                color=COLORS[b],
                label=labels[name] + " · " + b,
            )
            allocation.extend(
                dict(run=name, platform=b, slots=v["finalized_slots"], samples=v[b])
                for v in current
            )
    ax.set(xlabel="Finalized trial slots", ylabel="Cumulative samples")
    save(fig, "fig03_allocation", allocation, ["run", "platform", "slots", "samples"])

    fig, (ax,) = figure()
    distribution = []
    for i, s in enumerate(summaries):
        left = 0
        for b in boards[s["run"]]:
            n = s[b]
            prop = n / s["finalized_slots"]
            distribution.append(dict(run=s["run"], platform=b, count=n, proportion=prop))
            ax.barh(i, prop, left=left, color=COLORS[b], label=b)
            if prop:
                ax.text(
                    left + prop / 2, i, f"{n}\n{prop:.0%}", ha="center", va="center", fontsize=8
                )
            left += prop
    ax.set(
        yticks=range(len(names)),
        yticklabels=names,
        xlabel="Fraction of finalized slots",
        xlim=(0, 1),
    )
    save(fig, "fig04_distribution", distribution, ["run", "platform", "count", "proportion"])

    metrics = {
        "training_seconds": "Recorded fit (s)",
        "epochs": "Recorded fresh epochs",
        "training_executions": "Known fresh fits",
        "training_cache_hits": "Cache hits",
        "canceled": "Canceled fits",
        "skipped_before_fit": "Skipped before fit",
        "recorded_trial_seconds": "Recorded slot duration (s)",
    }
    fig, axs = plt.subplots(2, 4, figsize=(13, 6.4), layout="constrained")
    training = []
    for ax, (k, title) in zip(axs.flat, metrics.items()):
        for i, s in enumerate(summaries):
            if s[k] is not None:
                ax.bar(i, s[k], color=f"C{i % 10}")
            training.append(dict(run=s["run"], metric=k, value=s[k], unit=title))
        ax.set(title=title, xticks=range(len(names)), xticklabels=names)
        ax.set_ylim(bottom=0)
        ax.tick_params(axis="x", labelrotation=35, labelsize=8)
    axs.flat[-1].remove()
    save(fig, "fig05_training", training, ["run", "metric", "value", "unit"])

    fig, (ax,) = figure()
    for i, name in enumerate(names):
        for color, k, title in [
            ("#444444", "skip_rate", "All skips"),
            ("#D55E00", "resource_skip_rate", "Constraint"),
            ("#0072B2", "error_skip_rate", "Measurement error"),
        ]:
            current = groups(progress, name)
            ax.plot(
                [v["finalized_slots"] for v in current],
                [v[k] for v in current],
                STYLES[i % 4],
                color=color,
                label=name + " · " + title,
            )
    ax.set(xlabel="Finalized trial slots", ylabel="Cumulative skip fraction", ylim=(0, 1.02))
    save(
        fig,
        "fig06_skip",
        progress,
        ["run", "finalized_slots", "skip_rate", "resource_skip_rate", "error_skip_rate"],
    )

    fig, axs = figure(len(names))
    data = []
    for ax, name, run in zip(axs, names, settings["runs"]):
        app = run["settings"]["application"]
        deadline = 1000 * app["S_s"]
        for r in groups(rows, name):
            if not r["telemetry_ok"] or r["measurement_kind"] == "error":
                continue
            data.append(dict(r, deadline_ms=deadline))
            ax.scatter(
                float(r["latency_ms"]),
                float(r["energy_mj"]),
                color=COLORS[r["platform"]],
                marker="x" if r["measurement_kind"] == "infeasible" else "o",
                label=f"{r['platform']} · {r['measurement_kind']} · {r['energy_source']}",
            )
        ax.axvline(deadline, color="black", ls=":", label="Stride deadline")
        ax.set(
            title=f"{name} · L={app['L_s']} s, S={app['S_s']} s",
            xlabel="Frontend + inference latency (ms)",
            ylabel="Energy per window (mJ)",
        )
    save(
        fig,
        "fig07_latency",
        data,
        [
            "run",
            "trial_num",
            "platform",
            "measurement_kind",
            "L_s",
            "S_s",
            "deadline_ms",
            "latency_ms",
            "energy_mj",
            "energy_source",
        ],
    )
    fig, axs = figure(len(names))
    data = []
    for ax, name, summary in zip(axs, names, summaries):
        current = groups(rows, name)
        for j, b in enumerate(boards[name]):
            bottom = 0
            for i, reason in enumerate(OUTCOMES):
                n = sum(r["primary_outcome"] == reason and r["platform"] == b for r in current)
                data.append(
                    dict(
                        run=name,
                        platform=b,
                        L_s=summary["L_s"],
                        S_s=summary["S_s"],
                        outcome=reason,
                        count=n,
                    )
                )
                ax.bar(j, n, bottom=bottom, color=f"C{i}", label=reason if n else None)
                bottom += n
        ax.set(
            title=f"{name} · L={summary['L_s']:g} s, S={summary['S_s']:g} s",
            xticks=range(len(boards[name])),
            xticklabels=boards[name],
            ylabel="Finalized trial slots",
        )
    save(fig, "fig08_feasibility", data, ["run", "platform", "L_s", "S_s", "outcome", "count"])

    for experiment, observations in pairs.items():
        panels = sorted(
            {
                (r["metric"], r["scope"], r["L_s"], r["S_s"], r["energy_source"])
                for r in observations
            }
        )
        fig, axs = figure(len(panels))
        for ax, (metric, scope_name, window, stride, source) in zip(axs, panels):
            subset = [
                r
                for r in observations
                if (r["metric"], r["scope"], r["L_s"], r["S_s"], r["energy_source"])
                == (metric, scope_name, window, stride, source)
            ]
            for r in subset:
                err = r["mean_absolute_relative_error"]
                label = (
                    r["platform"]
                    + " · "
                    + (f"MARE {err:.1%}" if err is not None else "MARE undefined")
                )
                ax.scatter(r["x"], r["y"], color=COLORS[r["platform"]], label=label)
            upper = max(max(r["x"], r["y"]) for r in subset) or 1
            ax.plot([0, upper], [0, upper], ":", color="black", label="Agreement")
            axis_label = {
                "energy_mj": "Energy (mJ)",
                "latency_ms": "Latency (ms)",
                "RAM_pass": "RAM pass (0/1)",
                "peak_ram_bytes": "RAM allocation (bytes)",
            }[metric]
            ax.set_aspect("equal", adjustable="box")
            ax.set(
                xlabel=f"{r['x_variant']} · {axis_label}",
                ylabel=f"{r['y_variant']} · {axis_label}",
                title=f"{scope_name} · L={window} s, S={stride} s {source}",
            )
        save(
            fig,
            "fig09_e1" if experiment == "e1" else "fig10_e4",
            observations,
            list(observations[0]),
        )

    fig, axs = plt.subplots(2, 3, figsize=(17, 9), layout="constrained")
    for ax, name in zip(
        axs.flat,
        [
            "fig01_pareto",
            "fig02_efficiency",
            "fig03_allocation",
            "fig05_training",
            "fig06_skip",
            "fig07_latency",
        ],
    ):
        ax.imshow(plt.imread(stage / (name + ".png")))
        ax.axis("off")
    fig.savefig(stage / "search.png", dpi=140)
    plt.close(fig)
