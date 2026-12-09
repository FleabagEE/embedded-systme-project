"""Native Optuna ask/tell with a portable replay store (no live Drive database)."""

import optuna
from optuna.distributions import CategoricalDistribution
from optuna.trial import TrialState, create_trial


def schedule(cfg):
    env, boards = cfg["environment"], cfg["search"]["platforms"]
    n = env["trials"]
    if env["hw_selection"] == "joint":
        return ["joint"] * n
    base, remainder = divmod(n, len(boards))
    return [b for i, b in enumerate(boards) for _ in range(base + (i < remainder))]


def choices(cfg, study_id):
    s = cfg["search"]
    options = {} if study_id != "joint" else {"platform": s["platforms"]}
    options["mel_bins"] = s["mel_bins"]
    for i, widths in enumerate(s["widths_by_stage"], 1):
        options.update(
            {
                f"s{i}_blocks": s["blocks_per_stage"],
                f"s{i}_conv": s["conv_types"],
                f"s{i}_kernel": [f"{h}x{w}" for h, w in s["kernels"]],
                f"s{i}_width": widths,
            }
        )
    return options


def architecture(params):
    return [
        dict(
            blocks=params[f"s{i}_blocks"],
            conv=params[f"s{i}_conv"],
            width=params[f"s{i}_width"],
            kernel=list(map(int, params[f"s{i}_kernel"].split("x"))),
        )
        for i in range(1, 4)
    ]


def constraints(trial):
    return (trial.user_attrs["constraint_violation"],)


def study(cfg, name, completed_count):
    e = cfg["environment"]
    # An interrupted session gets a reproducible new stream while retaining all evidence.
    seed = (e["sampler_seed"] + completed_count) % 2**32
    if e["sampler"] == "Random":
        sampler = optuna.samplers.RandomSampler(seed=seed)
    elif e["sampler"] == "NSGA-II":
        sampler = optuna.samplers.NSGAIISampler(
            seed=seed,
            population_size=e["population_size"],
            constraints_func=constraints,
        )
    else:
        sampler = optuna.samplers.TPESampler(
            seed=seed,
            multivariate=True,
            n_startup_trials=e["n_startup_trials"],
            constraints_func=constraints,
        )
    return optuna.create_study(
        study_name=name, sampler=sampler, directions=["maximize", "minimize"]
    )


def observation(row):
    attrs = {"trial_num": int(row["trial_num"])}
    if row["objective_f1"] == "":
        return TrialState.FAIL, None, attrs
    attrs["constraint_violation"] = 1 - int(row["valid_candidate"])
    return (
        TrialState.COMPLETE,
        [float(row["objective_f1"]), float(row["objective_energy_mj"])],
        attrs,
    )


def tell(study, trial, row):
    state, values, attrs = observation(row)
    for key, value in attrs.items():
        trial.set_user_attr(key, value)
    if isinstance(study.sampler, optuna.samplers.NSGAIISampler):
        # Fixed/enqueued proposals can bypass relative sampling. Assign their
        # generation while RUNNING so they participate in future parent selection.
        study.sampler.get_trial_generation(study, study.get_trials(deepcopy=False)[trial.number])
    if state == TrialState.FAIL:
        study.tell(trial, state=state)
    else:
        study.tell(trial, values=values, state=state)


def replay(study, options, params, row):
    if isinstance(study.sampler, optuna.samplers.NSGAIISampler):
        study.enqueue_trial(params)
        trial = study.ask()
        for key, values in options.items():
            trial.suggest_categorical(key, values)
        tell(study, trial, row)
        return
    state, values, attrs = observation(row)
    study.add_trial(
        create_trial(
            state=state,
            values=values,
            params=params,
            distributions={k: CategoricalDistribution(v) for k, v in options.items()},
            user_attrs=attrs,
            system_attrs={"constraints": [attrs["constraint_violation"]]} if values else {},
        )
    )
