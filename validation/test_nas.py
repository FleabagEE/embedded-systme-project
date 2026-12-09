"""CPU acceptance checks using real WAV, Keras, Optuna and the TFLite interpreter."""

import csv
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from nas import search
from nas.analysis import hypervolume, pareto
from nas.config import ROOT, load_config
from nas.data import representative, datasets, load, inventory, frontend
from nas.model import activation_peak, build, export, macs
from nas.protocol import COLUMNS, Conflict, Report, feasible, proxy
from nas.run import run
from validation.fixture import create


class Contract(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.cfg = load_config(ROOT / "configs/smoke.yaml")
        self.report = Report(self.folder, "r")
        self.initial = dict.fromkeys(COLUMNS, "")
        self.initial.update(
            run_id="r",
            trial_num="1",
            attempt_id="a",
            study_id="joint",
            S_s="1",
            trial_status="active",
            measurement_status="pending",
            platform="Pi4",
            model_hash="hash",
            MACs="150000",
            estimated_ram_bytes="500",
            mel_bins="64",
        )
        self.report.change(1, None, self.initial)

    def config_with(self, settings):
        path = self.folder / "settings.yaml"
        path.write_text(json.dumps(settings))
        return load_config(path)

    def test_platform_config_resolution(self):
        from nas.config import PLATFORM_FIELDS, board_value
        from nas.protocol import energy_reference

        default = self.config_with({})
        for boards in (
            ["RP2040"],
            ["ESP32-S3", "Pi4"],
            ["Pi4", "ESP32-S3"],
            ["Pi4", "RP2040", "ESP32-S3"],
        ):
            with self.subTest(boards=boards):
                cfg = self.config_with({"search": {"platforms": boards}})
                for section, keys in PLATFORM_FIELDS.items():
                    for key in keys:
                        self.assertEqual(list(cfg[section][key]), boards)
                        self.assertEqual(
                            cfg[section][key],
                            {b: default[section][key][b] for b in boards},
                        )
        settings = {
            "search": {"platforms": ["Pi4", "ESP32-S3"], "mel_bins": [64, 128]},
            "application": {
                "platform_power_mw": [7000, 300],
                "weights_in_ram": [True, {"64": False, "128": True}],
                "fixed_runtime_overhead_bytes": [0, {"64": 111, "128": 222}],
            },
        }
        cfg = self.config_with(settings)
        self.assertEqual(energy_reference(cfg), 7000)
        self.assertEqual(cfg["application"]["platform_power_mw"], {"Pi4": 7000, "ESP32-S3": 300})
        self.assertEqual(
            board_value(cfg["application"]["fixed_runtime_overhead_bytes"], "ESP32-S3", 128),
            222,
        )
        self.assertIs(board_value(cfg["application"]["weights_in_ram"], "ESP32-S3", 64), False)
        settings["application"]["platform_power_mw"] = {
            "RP2040": 9000,
            "Pi4": 7000,
            "ESP32-S3": 300,
        }
        self.assertEqual(self.config_with(settings), cfg)
        for section, override in [
            ("search", {"platforms": []}),
            ("search", {"platforms": ["Pi4", "Pi4"]}),
            ("search", {"platforms": ["new"]}),
            ("application", {"weights_in_ram": [1]}),
            ("proxy", {"macs_per_ms": [1, 2]}),
            ("application", {"ram_platform_kib": ["1 MiB"]}),
            ("application", {"ram_platform_kib": [-1]}),
            ("application", {"platform_power_mw": {"typo": 1, "Pi4": 1}}),
            ("proxy", {"frontend_ms_64": {"RP2040": 1}}),
            ("application", {"fixed_runtime_overhead_bytes": [{"128": 12}]}),
            ("application", {"fixed_runtime_overhead_bytes": [1.5]}),
            ("application", {"energy_reference_mj": 0}),
            ("application", {"energy_reference_mj": "1 J"}),
            ("application", {"energy_reference_mj": float("inf")}),
            ("application", {"energy_reference_mj": True}),
            ("training", {"monitor": "macro_f1"}),
        ]:
            with self.subTest(invalid=override), self.assertRaises(ValueError):
                self.config_with({"search": {"platforms": ["Pi4"]}, section: override})

    def test_reference_provenance_and_comparison(self):
        import copy
        import yaml
        from nas.protocol import energy_reference, objective_fields, penalty_values
        from nas.analysis import analyze
        from nas.run import setup

        cfg = self.config_with({"search": {"platforms": ["RP2040", "ESP32-S3"]}})
        self.assertEqual(energy_reference(cfg), 225)
        root = self.folder / "joint"
        root.mkdir()
        cfg["application"]["energy_reference_mj"] = 1000
        data = {64: {"fingerprint": "cache"}}
        run_id = setup(root, cfg, data)
        snapshot = yaml.safe_load((root / "config.txt").read_text())
        self.assertEqual(snapshot["resolved_energy_reference_mj"], 1000)
        row = dict(
            self.initial,
            run_id=run_id,
            platform="RP2040",
            measurement_status="valid",
            RAM_pass="1",
            training_status="completed",
            trial_status="finalized",
            energy_source="proxy",
            energy_mj="50",
            latency_ms="3",
            logmel_latency_ms="1",
            inference_latency_ms="2",
            macro_f1="0.5",
            val_accuracy="0.5",
            val_accuracy_fp32="0.5",
            test_accuracy="0.5",
            test_macro_f1="0.5",
            epochs="1",
            skipped="0",
            training_time_s="1",
            training_cache_hit="0",
            restart_count="0",
        )
        self.assertEqual(penalty_values(dict(row, RAM_pass="0"), cfg), (1.01, 2020))
        row.update(objective_fields(row, cfg))
        Report(root, run_id).change(1, None, row)
        separate = self.folder / "separate"
        import shutil

        shutil.copytree(root, separate)
        snapshot["settings"]["environment"]["hw_selection"] = "separate"
        (separate / "config.txt").write_text(yaml.safe_dump(snapshot))
        table = self.folder / "analysis"
        analyze([root, separate], table)
        with (table / "progress.csv").open() as f:
            for item in csv.DictReader(f):
                self.assertAlmostEqual(float(item["hypervolume"]), 0.475)
                self.assertEqual(float(item["energy_reference_mj"]), 1000)
        snapshot["settings"]["application"]["energy_reference_mj"] = 500
        snapshot["resolved_energy_reference_mj"] = 500
        (separate / "config.txt").write_text(yaml.safe_dump(snapshot))
        with self.assertRaisesRegex(ValueError, "energy references"):
            analyze([root, separate], table)
        for section, key, val in (
            ("application", "energy_reference_mj", 500),
            ("training", "monitor", "val_loss"),
            ("search", "platforms", ["ESP32-S3", "RP2040"]),
            ("application", "ram_platform_kib", {"RP2040": 300, "ESP32-S3": 4096}),
        ):
            changed = copy.deepcopy(cfg)
            changed[section][key] = val
            with self.assertRaisesRegex(ValueError, key):
                setup(root, changed, data)
        # A Phase 1 subset historically included inactive Pi4 power in its reference.
        legacy = yaml.safe_load((root / "config.txt").read_text())
        del legacy["settings"]["application"]["energy_reference_mj"]
        legacy.pop("resolved_energy_reference_mj")
        legacy["settings"]["application"]["platform_power_mw"]["Pi4"] = 7500
        (root / "config.txt").write_text(yaml.safe_dump(legacy))
        cfg["application"]["energy_reference_mj"] = None
        with self.assertRaisesRegex(ValueError, "energy_reference_mj"):
            setup(root, cfg, data)
        cfg["application"]["energy_reference_mj"] = 7500
        self.assertEqual(setup(root, cfg, data), run_id)

    def test_monitor_restoration_and_cache(self):
        from nas.train import train

        data = {"fingerprint": "cache", "calibration_sha256": "cal"}
        x = np.ones((2, 1), np.float32)
        for split in ("train", "val", "test"):
            data[split] = (x, np.zeros(2, np.int32))
        model = tf.keras.Sequential([tf.keras.layers.Dense(1, use_bias=False, input_shape=(1,))])
        monitors = []
        exported = []

        def fit(*args, callbacks, **kwargs):
            early = callbacks[1]
            monitors.append(early.monitor)
            self.assertTrue(early.restore_best_weights)
            for cb in callbacks:
                cb.set_model(model)
                cb.on_train_begin()
            for epoch, (loss, acc) in enumerate([(0.3, 0.5), (0.4, 0.9), (0.8, 0.4)]):
                model.set_weights([np.array([[epoch + 1]], np.float32)])
                for cb in callbacks:
                    cb.on_epoch_begin(epoch)
                    cb.on_epoch_end(
                        epoch,
                        dict(loss=loss, accuracy=acc, val_loss=loss, val_accuracy=acc),
                    )
            for cb in callbacks:
                cb.on_train_end()
            model.set_weights(
                [np.array([[99]], np.float32)]
            )  # Exercise explicit pre-export restoration.

        def export(model, samples):
            exported.append(model.get_weights()[0].item())
            return b"trained", None

        with (
            patch.object(model, "fit", side_effect=fit),
            patch.object(model, "evaluate", return_value={"accuracy": 0.8}),
            patch("nas.train.export", side_effect=export),
            patch("nas.train.metrics", return_value=(0.8, 0.7)),
        ):
            hits = []
            for monitor in ("val_acc", "val_accuracy", "val_loss"):
                cfg = self.config_with({"training": {"monitor": monitor, "epochs": 3}})
                stats, _ = train(
                    model,
                    data,
                    x,
                    cfg,
                    self.initial,
                    self.folder / "trained",
                    self.folder / "cache",
                    lambda: self.initial,
                    lambda ended: None,
                    lambda seconds: None,
                )
                self.assertEqual(stats["training_status"], "completed", stats)
                hits.append(stats["training_cache_hit"])
        self.assertEqual(monitors, ["val_accuracy", "val_loss"])
        self.assertEqual(exported, [2, 1])
        self.assertEqual(hits, [0, 1, 0])

    def test_terminal_and_late(self):
        for status in ("valid", "infeasible", "error"):
            initial = self.initial
            data = proxy(initial, self.cfg, 2048)
            data["measurement_status"] = status
            row = self.report.measurement(initial, data)
            self.assertEqual(row["model_hash"], "hash")
            self.assertEqual(feasible(row, self.cfg), status == "valid")
            with self.assertRaises(Conflict):
                self.report.measurement(initial, data)
            self.initial = {**initial, "attempt_id": initial["attempt_id"] + "x"}
            self.report.change(1, row, self.initial)
            with self.assertRaises(Conflict):
                self.report.measurement(initial, data)
        row = self.report.wait(self.initial, time.monotonic(), 0.01)
        self.assertEqual(row["measurement_failure_reason"], "timeout")
        self.assertEqual(row["energy_mj"], "")
        with self.assertRaises(Conflict):
            self.report.measurement(self.initial, data)
        final = {**row, "trial_status": "finalized"}
        self.report.change(1, row, final)
        with self.assertRaises(Conflict):
            self.report.change(1, final, row)
        self.report.prefix = [final]
        self.report.path.write_text(self.report.path.read_text().replace("timeout", "late_result"))
        with self.assertRaises(Conflict):
            self.report.read()

    def test_feasibility_hv_schema(self):
        expected = (
            (ROOT / "Hardware_Integration_Guide.md")
            .read_text()
            .split("```csv\n")[1]
            .splitlines()[0]
        )
        self.assertEqual(",".join(COLUMNS), expected)
        row = self.report.measurement(self.initial, proxy(self.initial, self.cfg, 9))
        for k, v in (
            ("RAM_pass", "0"),
            ("energy_mj", "nan"),
            ("energy_mj", "-1"),
            ("latency_ms", "1001"),
            ("energy_source", "measured"),
            ("logmel_latency_ms", ""),
        ):
            self.assertFalse(feasible({**row, k: v}, self.cfg))
        self.cfg["application"]["energy_limit_mj"] = 0
        self.assertFalse(feasible(row, self.cfg))
        points = [(0.5, 2), (0.8, 4), (0.2, 6), (0.5, 2), (0.9, 11)]
        self.assertEqual(pareto(points), [(0.5, 2), (0.8, 4), (0.9, 11)])
        self.assertAlmostEqual(hypervolume(points, 10), 0.58)
        self.assertEqual(hypervolume([], 10), 0)

    def test_nsga2_population_and_replay(self):
        from nas.run import setup
        from optuna.trial import TrialState

        cfg = self.config_with({"environment": {"sampler": "NSGA-II", "population_size": 2}})
        self.assertEqual(cfg["environment"]["run_name"], "audio_nas_nsga2")
        for invalid in (1, True, 2.5):
            with self.assertRaisesRegex(ValueError, "population_size"):
                self.config_with({"environment": {"population_size": invalid}})
        for name in ("joint", "Pi4"):
            live = search.study(cfg, name, 0)
            restored = search.study(cfg, name, 4)
            options = search.choices(cfg, name)
            self.assertEqual(options, search.choices(self.cfg, name))
            self.assertEqual("platform" in options, name == "joint")
            for number, (f1, energy, valid) in enumerate(
                [(".7", "50", "1"), ("", "", "0"), ("0", "16000", "0"), (".8", "40", "1")], 1
            ):
                row = dict(
                    trial_num=str(number),
                    objective_f1=f1,
                    objective_energy_mj=energy,
                    valid_candidate=valid,
                )
                trial = live.ask()
                params = {
                    key: trial.suggest_categorical(key, values) for key, values in options.items()
                }
                search.tell(live, trial, row)
                search.replay(restored, options, params, row)
                self.assertEqual(live.trials[-1].params, restored.trials[-1].params)
                self.assertEqual(
                    live.trials[-1].system_attrs.get("constraints"),
                    restored.trials[-1].system_attrs.get("constraints"),
                )
                self.assertEqual(live.trials[-1].state, restored.trials[-1].state)
                self.assertEqual(live.trials[-1].values, restored.trials[-1].values)
            for study in (live, restored):
                self.assertEqual(study.trials[1].state, TrialState.FAIL)
                self.assertNotIn("constraints", study.trials[1].system_attrs)
                self.assertEqual(tuple(study.trials[2].system_attrs["constraints"]), (1,))
                self.assertEqual([t.number for t in study.sampler.get_population(study, 0)], [0, 2])
                self.assertEqual([t.number for t in study.sampler.get_population(study, 1)], [3])
                child = study.ask()
                for key, values in options.items():
                    self.assertIn(child.suggest_categorical(key, values), values)
                self.assertEqual(len(study.sampler.get_parent_population(study, 1)), 2)
        changed = self.config_with({"environment": {"sampler": "NSGA-II", "population_size": 3}})
        folder = self.folder / "nsga2"
        folder.mkdir()
        data = {64: {"fingerprint": "test"}}
        setup(folder, cfg, data)
        with self.assertRaisesRegex(ValueError, "population_size"):
            setup(folder, changed, data)
        for sampler in ("MOTPE", "Random"):
            other = self.config_with(
                {"environment": {"sampler": sampler, "run_name": "audio_nas_nsga2"}}
            )
            with self.assertRaisesRegex(ValueError, "sampler"):
                setup(folder, other, data)

    def test_outcomes_live_and_replayed(self):
        from optuna.trial import TrialState
        from nas.protocol import objective_fields, verify_outcome, Conflict, RAM_POLICY

        cfg = self.cfg
        cfg["environment"]["measurement"] = "HIL"
        cfg["application"]["energy_limit_mj"] = 100
        base = dict(
            self.initial,
            RAM_pass="1",
            measurement_status="valid",
            trial_status="finalized",
            training_status="completed",
            energy_source="measured",
            logmel_latency_ms="10",
            inference_latency_ms="20",
            latency_ms="30",
            energy_mj="50",
            macro_f1="0.7",
            val_accuracy="0.8",
            val_accuracy_fp32="0.8",
            test_macro_f1="0.7",
            test_accuracy="0.8",
        )
        cases = [
            ({}, "feasible"),
            (dict(RAM_pass="0", training_status="error"), "infeasible"),
            (dict(inference_latency_ms="1000", latency_ms="1010"), "infeasible"),
            (dict(energy_mj="101"), "infeasible"),
            (dict(energy_mj="nan"), "failed"),
            (dict(latency_ms="1050"), "failed"),
            (dict(training_status="error"), "failed"),
            (dict(macro_f1=""), "failed"),
            (
                dict(
                    measurement_status="infeasible",
                    measurement_failure_reason="latency_limit",
                    latency_ms="",
                ),
                "failed",
            ),
        ]
        for reason in (
            "connection_error",
            "USB disconnect",
            "timeout",
            "board_quarantined",
            "dummy_export_error",
        ):
            cases.append(
                (
                    dict(
                        measurement_status="error",
                        measurement_failure_reason=reason,
                        RAM_pass="0",
                    ),
                    "failed",
                )
            )
        original = search.study(cfg, "joint", 0)
        restored = search.study(cfg, "joint", 0)
        options = search.choices(cfg, "joint")
        for i, (updates, kind) in enumerate(cases, 1):
            with self.subTest(updates=updates):
                row = dict(base, trial_num=str(i), **updates)
                row.update(objective_fields(row, cfg))
                verify_outcome(row, cfg)
                trial = original.ask()
                params = {k: trial.suggest_categorical(k, v) for k, v in options.items()}
                search.tell(original, trial, row)
                search.replay(restored, options, params, row)
                for frozen in (original.trials[-1], restored.trials[-1]):
                    self.assertEqual(frozen.params, params)
                    if kind == "failed":
                        self.assertEqual(frozen.state, TrialState.FAIL)
                        self.assertIsNone(frozen.values)
                        self.assertNotIn("constraint_violation", frozen.user_attrs)
                        self.assertNotIn("constraints", frozen.system_attrs)
                        self.assertEqual(
                            (row["objective_f1"], row["objective_energy_mj"]), ("", "")
                        )
                    else:
                        self.assertEqual(frozen.state, TrialState.COMPLETE)
                        self.assertEqual(
                            frozen.user_attrs["constraint_violation"],
                            int(kind == "infeasible"),
                        )
                        expected = (
                            [0, float(row["penalty_energy_mj"])]
                            if kind == "infeasible"
                            else [0.7, 50]
                        )
                        self.assertEqual(frozen.values, expected)
        legacy = dict(base, measurement_status="error")
        legacy.update(objective_fields(legacy, cfg, RAM_POLICY))
        verify_outcome(legacy, cfg, RAM_POLICY)
        with self.assertRaises(Conflict):
            verify_outcome(legacy, cfg)

    def test_mcu_memory_limits(self):
        from nas.protocol import ram_fit

        app = self.cfg["application"]
        for board, capacity, overhead in [
            ("ESP32-S3", 4194304, 79072),
            ("RP2040", 225000, 84580),
        ]:
            self.assertEqual(app["ram_platform_kib"][board] * 1024, capacity)
            self.assertEqual(app["fixed_runtime_overhead_bytes"][board], overhead)
            for delta in (0, 1):
                row = dict(
                    self.initial,
                    platform=board,
                    estimated_ram_bytes=str(capacity + delta),
                )
                self.assertEqual(ram_fit(row, self.cfg), delta == 0)
                self.assertEqual(proxy(row, self.cfg, 2048)["RAM_pass"], int(delta == 0))

    def test_ram_evidence_and_penalty(self):
        from nas.protocol import ram_fit, penalty_values

        self.cfg["environment"]["measurement"] = "HIL"
        app = self.cfg["application"]
        capacity = app["ram_platform_kib"]["Pi4"] * 1024
        ref = max(app["platform_power_mw"].values()) * app["S_s"]
        for ratio in (0.5, 1.5):
            pending = dict(self.initial, estimated_ram_bytes=str(int(ratio * capacity)))
            self.assertEqual(ram_fit(pending, self.cfg), ratio <= 1)
            for flag in ("1", True, "0", False, ""):
                row = dict(
                    pending,
                    measurement_status="valid",
                    RAM_pass=flag,
                    latency_ms="3",
                    logmel_latency_ms="2",
                    inference_latency_ms="1",
                    energy_mj="10",
                    energy_source="measured",
                )
                row.pop("peak_ram_bytes")
                fit = True if flag in ("1", True) else False if flag in ("0", False) else None
                self.assertIs(ram_fit(row, self.cfg), fit)
                self.assertEqual(feasible(row, self.cfg), fit is True)
                if fit is False:
                    self.assertEqual(
                        penalty_values(row, self.cfg),
                        (max(1.01, ratio), 2 * ref * max(1.01, ratio)),
                    )
                self.assertEqual(
                    penalty_values(row, self.cfg),
                    penalty_values(dict(row, peak_ram_bytes="999999999"), self.cfg),
                )
            for reason in ("connection_error", "timeout", "deployment_error"):
                row = dict(pending, measurement_status="error", measurement_failure_reason=reason)
                self.assertIsNone(ram_fit(row, self.cfg))
                self.assertFalse(feasible(row, self.cfg))
                self.assertEqual(penalty_values(row, self.cfg), (ratio, ref * (2 + ratio)))

    def test_optional_peak_column_round_trip(self):
        columns = [k for k in COLUMNS if k != "peak_ram_bytes"]
        with self.report.path.open("w", newline="") as out:
            writer = csv.DictWriter(out, columns)
            writer.writeheader()
            writer.writerow({k: self.initial[k] for k in columns})
        (pending,) = self.report.read()
        self.assertEqual(pending["peak_ram_bytes"], "")
        updates = proxy(pending, self.cfg, 100)
        updates.pop("peak_ram_bytes")
        row = self.report.measurement(pending, updates)
        self.assertTrue(feasible(row, self.cfg))
        self.assertEqual(self.report.path.read_text().splitlines()[0], ",".join(columns))
        self.assertEqual(self.report.read(), [row])

    def test_timeout_racing_a_readback_conflict_halts(self):
        with patch.object(
            self.report, "measurement", side_effect=Conflict("CSV read-back conflict")
        ):
            with self.assertRaisesRegex(Conflict, "read-back"):
                self.report.wait(self.initial, time.monotonic(), 0.01)

    def test_config_guards(self):
        import yaml

        path = self.folder / "settings.yaml"
        for override in (
            {"application": {"L_s": 2.00001}},
            {"search": {"platforms": ["unknown"]}},
            {"search": {"mel_bins": [40]}},
            {"environment": {"run_name": "../other"}},
            {"training": {"online_augmentation": True}},
        ):
            path.write_text(yaml.safe_dump(override))
            with self.assertRaises(ValueError):
                load_config(path)
        path.write_text(
            yaml.safe_dump({"environment": {"measurement": "HIL"}, "search": {"mel_bins": [128]}})
        )
        self.assertEqual(load_config(path)["search"]["mel_bins"], [128])
        path.write_text(
            yaml.safe_dump(
                {
                    "application": {
                        "weights_in_ram": {
                            "RP2040": {64: False, 128: True},
                            "ESP32-S3": False,
                            "Pi4": True,
                        }
                    }
                }
            )
        )
        self.assertEqual(
            load_config(path)["application"]["weights_in_ram"]["RP2040"],
            {"64": False, "128": True},
        )

    def test_resume_compatibility(self):
        import copy
        import yaml
        from nas.config import LEGACY_HIL_FIELDS
        from nas.run import setup

        study = self.folder / "study"
        study.mkdir()
        config = self.folder / "settings.yaml"
        legacy = dict.fromkeys(LEGACY_HIL_FIELDS, False)
        config.write_text(yaml.safe_dump({"environment": legacy}))
        with self.assertWarnsRegex(UserWarning, "obsolete"):
            cfg = load_config(config)
        data = {64: {"fingerprint": "original"}}
        with patch("nas.run.versions", return_value={"git_sha": "first", "tensorflow": "original"}):
            run_id = setup(study, cfg, data)
        path = study / "config.txt"
        snapshot = yaml.safe_load(path.read_text())
        snapshot["settings"]["environment"].pop("population_size")  # Pre-NSGA-II snapshot
        snapshot["settings"]["environment"].update(legacy)

        path.write_text(yaml.safe_dump(snapshot))
        original = path.read_bytes()
        with patch(
            "nas.run.versions",
            return_value={"git_sha": "second", "tensorflow": "original"},
        ):
            with self.assertLogs("nas.progress", level="WARNING") as logs:
                self.assertEqual(run_id, setup(study, cfg, data))
            self.assertIn("git_sha", logs.output[0])
            self.assertEqual(original, path.read_bytes())
            for section, key, value in (
                ("environment", "measurement", "HIL"),
                ("training", "epochs", 3),
                ("search", "mel_bins", [128]),
            ):
                changed = copy.deepcopy(cfg)
                changed[section][key] = value
                with self.assertRaisesRegex(ValueError, f"settings.{section}.{key}"):
                    setup(study, changed, data)
            with self.assertRaisesRegex(ValueError, "cache_fingerprints.64"):
                setup(study, cfg, {64: {"fingerprint": "different"}})

        with patch("nas.run.versions", return_value={"git_sha": "first", "tensorflow": "updated"}):
            with self.assertLogs("nas.progress", level="WARNING") as logs:
                self.assertEqual(run_id, setup(study, cfg, data))
            self.assertIn("versions.tensorflow", logs.output[0])
        with patch("nas.run.OBJECTIVE_POLICY", "different-penalty"):
            with self.assertRaisesRegex(ValueError, "objective_policy"):
                setup(study, cfg, data)
        self.assertEqual(original, path.read_bytes())
        from nas.protocol import RAM_POLICY

        snapshot["objective_policy"] = RAM_POLICY
        path.write_text(yaml.safe_dump(snapshot))
        with self.assertRaisesRegex(ValueError, "objective_policy"):
            setup(study, cfg, data)
        snapshot.pop("objective_policy")
        path.write_text(yaml.safe_dump(snapshot))
        with self.assertRaisesRegex(ValueError, "objective_policy"):
            setup(study, cfg, data)

    def test_live_and_stale_host_lock(self):
        import subprocess
        import sys
        from nas.protocol import lock

        path = self.folder / ".host.lock"
        script = (
            "from nas.protocol import lock; from pathlib import Path; import sys,time; "
            "guard=lock(Path(sys.argv[1]), blocking=False); guard.__enter__(); "
            "print('locked',flush=True); time.sleep(60)"
        )
        with subprocess.Popen(
            [sys.executable, "-c", script, str(path)], stdout=subprocess.PIPE, text=True
        ) as host:
            try:
                self.assertEqual(host.stdout.readline().strip(), "locked")
                with (
                    self.assertRaisesRegex(Conflict, "holds the lock"),
                    lock(path, blocking=False),
                ):
                    self.fail("second host acquired live lock")
            finally:
                host.kill()
        self.assertTrue(path.exists())
        with lock(path, blocking=False):
            pass

    def notebook_source(self, cell_id):
        cells = json.loads((ROOT / "run_nas.ipynb").read_text())["cells"]
        return "".join(next(c["source"] for c in cells if c["id"] == cell_id))

    def test_notebook_form_matches_schema(self):
        import ast
        import yaml

        form = self.notebook_source("nas-2")
        defaults = yaml.safe_load((ROOT / "configs/nas.yaml").read_text())
        controls = {line.split("=")[0].strip() for line in form.splitlines() if "#@param" in line}
        tree = ast.parse(form)
        settings = next(
            n.value
            for n in tree.body
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "SETTINGS" for t in n.targets)
        )
        self.assertEqual(
            {k.value: {f.value for f in v.keys} for k, v in zip(settings.keys, settings.values)},
            {s: set(fields) for s, fields in defaults.items()},
        )
        for fields in defaults.values():
            self.assertFalse(set(fields) - controls)

        def fill(**edits):
            # Edit the form defaults exactly as the Colab controls would.
            lines = [
                line.split("=")[0] + "= " + repr(edits[line.split("=")[0].strip()])
                if "#@param" in line and line.split("=")[0].strip() in edits
                else line
                for line in form.splitlines()
            ]
            scope = {}
            exec("\n".join(lines), scope)
            return self.config_with(scope["SETTINGS"])

        self.assertEqual(fill(), load_config(ROOT / "configs/nas.yaml"))
        boards = '["Pi4", "ESP32-S3"]'
        cfg = fill(platforms=boards, platform_power_mw="[7100, 200]")
        self.assertEqual(cfg["application"]["platform_power_mw"], {"Pi4": 7100, "ESP32-S3": 200})
        self.assertEqual(cfg["application"]["ram_platform_kib"], {"Pi4": 4194304, "ESP32-S3": 4096})
        with self.assertRaisesRegex(ValueError, "platform_power_mw"):
            fill(platforms=boards, platform_power_mw="[1]")
        with self.assertRaisesRegex(ValueError, "platforms"):
            fill(platforms="Pi4,")
        with self.assertRaisesRegex(ValueError, "feature_cache_dir"):
            fill(feature_cache_dir="42")

    def test_notebook_python_bootstrap(self):
        from contextlib import nullcontext
        import os
        import subprocess
        import sys

        checkout = self.folder / "repo"
        checkout.mkdir()
        training = checkout / "requirements-training.txt"
        colab = checkout / "requirements-colab.txt"
        training.write_text("PyYAML")
        colab.write_text("-r requirements-training.txt")
        venv = self.folder / "venv"
        python = venv / "bin/python"
        calls = []
        version_ok = True

        def execute(*cmd, **kwargs):
            calls.append(cmd)
            if len(cmd) > 1 and cmd[1] == "venv":
                python.parent.mkdir(parents=True)
                python.touch()
                (venv / "pyvenv.cfg").touch()

        scope = dict(
            CHECKOUT=checkout,
            venv=venv,
            require_gpu=True,
            uv_version="0.8.22",
            target_python="3.11",
            Path=Path,
            os=os,
            subprocess=subprocess,
            sys=sys,
            json=json,
            SETTINGS={},
            execute=execute,
            checkout_lock=lambda **kw: nullcontext(),
        )

        def output(args, **kwargs):
            return str(venv) if version_ok else ""

        def run_setup():
            calls.clear()
            exec(self.notebook_source("nas-5"), scope)
            self.addCleanup(scope["config"].unlink, missing_ok=True)
            self.assertTrue(any(cmd[1:3] == ("pip", "check") for cmd in calls))
            self.assertTrue(
                any(cmd[:4] == (python, "-u", "run_nas.py", "resolve") for cmd in calls)
            )
            return any("-r" in cmd for cmd in calls)

        with patch.object(subprocess, "check_output", side_effect=output):
            self.assertTrue(run_setup())
            self.assertTrue(any(cmd[1:] == ("python", "install", "3.11") for cmd in calls))
            self.assertTrue(
                any(
                    cmd[1:] == ("venv", "--managed-python", "--python", "3.11", venv)
                    for cmd in calls
                )
            )
            self.assertFalse(run_setup())
            self.assertFalse(any(len(cmd) > 1 and cmd[1] == "venv" for cmd in calls))
            for req in (training, colab):
                req.write_text(req.read_text() + "\n# changed")
                self.assertTrue(run_setup())
            version_ok = False
            self.assertTrue(run_setup())
            self.assertTrue(any(self.folder.glob("venv.old-*")))
            gpu_probe = next(cmd[2] for cmd in calls if cmd[:2] == (python, "-c"))
            with patch.object(tf.config, "list_physical_devices", return_value=[]), patch.object(
                sys, "argv", ["probe", "True"]
            ), patch.object(tf, "__version__", "2.15.1"):
                with self.assertRaisesRegex(SystemExit, "GPU requested"):
                    exec(gpu_probe, {})
                sys.argv[1] = "False"
                exec(gpu_probe, {})
            calls.clear()
            exec(self.notebook_source("nas-6"), scope)
            self.assertEqual(
                calls, [(python, "-u", "run_nas.py", "check", "--config", scope["config"])]
            )
            (venv / "pyvenv.cfg").unlink()
            with self.assertRaisesRegex(RuntimeError, "Refusing to replace"):
                run_setup()
            with self.assertRaisesRegex(RuntimeError, "Complete environment setup"):
                scope["nas"]("run")
        self.assertIn('nas("prepare")', self.notebook_source("nas-7"))
        self.assertIn('nas("run")', self.notebook_source("nas-8"))

    def test_cli_resolve_and_check_do_not_train(self):
        from contextlib import redirect_stdout
        import io
        import sys
        import run_nas

        for command in ("resolve", "check"):
            output = io.StringIO()
            with (
                patch.object(sys, "argv", ["run_nas.py", command]),
                redirect_stdout(output),
                patch("nas.run.run") as train,
                patch("nas.data.datasets") as datasets,
            ):
                run_nas.main()
                train.assert_not_called()
                datasets.assert_not_called()
            if command == "resolve":
                resolved = json.loads(output.getvalue())
                self.assertEqual(
                    resolved["settings"]["application"]["ram_platform_kib"]["RP2040"],
                    219.7265625,
                )
                self.assertEqual(resolved["resolved_energy_reference_mj"], 7500)

    def test_notebook_streams_failure_and_interrupts_child(self):
        import os
        import select
        import signal
        import subprocess
        import sys

        notebook = json.loads((ROOT / "run_nas.ipynb").read_text())
        cell = next(c for c in notebook["cells"] if c["id"] == "nas-4")
        helper = "".join(cell["source"]).split("if not CHECKOUT.exists():")[0]
        for interrupt in (False, True):
            # A blocking stdin read keeps the child alive until the parent
            # has actually observed the first streamed line.
            child = (
                "import os,sys; print(os.getpid(), flush=True); input(); "
                "print('from stderr', file=sys.stderr); raise ValueError('child detail')"
            )
            wrapper = helper + f"execute(sys.executable, '-u', '-c', {child!r})"
            with subprocess.Popen(
                [sys.executable, "-u", "-c", wrapper],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            ) as host:
                try:
                    self.assertTrue(select.select([host.stdout], [], [], 10)[0])
                    pid = int(host.stdout.readline())
                    self.assertIsNone(host.poll())
                    if interrupt:
                        host.send_signal(signal.SIGINT)
                        host.communicate(timeout=10)
                        with self.assertRaises(ProcessLookupError):
                            os.kill(pid, 0)
                    else:
                        output, error = host.communicate(input="go\n", timeout=10)
                        self.assertIn("from stderr", output)
                        self.assertIn("ValueError: child detail", output)
                        self.assertIn("exit status 1", error)
                        self.assertIn("Last subprocess output:", error)
                        self.assertIn("ValueError: child detail", error)
                finally:
                    host.kill()

    def test_mount_without_flock(self):
        import errno
        from nas.protocol import lock

        with patch(
            "nas.protocol.fcntl.flock",
            side_effect=[OSError(errno.EOPNOTSUPP, "unsupported"), None],
        ) as flock:
            with lock(self.folder / "remote.lock", blocking=False):
                self.assertEqual(flock.call_count, 2)

    def test_window_stride_configuration_and_proxy(self):
        from nas.audio import frame_count, window_samples
        from nas.protocol import energy_reference

        row = dict(self.initial, platform="ESP32-S3", MACs="70000")
        for length, frames in [(0.5, 51), (1.0, 101), (1.5, 151), (2.0, 201)]:
            for stride in (0.25, 0.5, 1.0, 1.5, 2.0):
                cfg = self.config_with({"application": {"L_s": length, "S_s": stride}})
                self.assertEqual(frame_count(window_samples(length)), frames)
                result = proxy(row, cfg, 1024)
                front = 67 * frames / 101
                self.assertAlmostEqual(result["logmel_latency_ms"], front)
                active = (front + 1) / 1000
                self.assertAlmostEqual(
                    result["energy_mj"], 225 * (active + 0.25 * (stride - active))
                )
                self.assertEqual(energy_reference(cfg), 7500 * stride)
        late = proxy(dict(row, MACs="140000000"), cfg, 1024)
        self.assertEqual(late["measurement_failure_reason"], "latency_limit")
        self.assertAlmostEqual(late["energy_mj"], 225 * late["latency_ms"] / 1000)
        for k, vals in {
            "L_s": [0, -1, 0.50001, 4.1, float("nan"), float("inf")],
            "S_s": [0, -1, 61, float("nan"), float("inf")],
        }.items():
            for v in vals:
                with self.assertRaisesRegex(ValueError, k):
                    self.config_with({"application": {k: v}})

    def test_allocation(self):
        self.cfg["environment"].update(hw_selection="separate", trials=8)
        self.assertEqual(search.schedule(self.cfg), ["RP2040"] * 3 + ["ESP32-S3"] * 3 + ["Pi4"] * 2)


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.addClassCleanup(cls.temp.cleanup)
        cls.raw = cls.root / "audio-fixture"
        create(cls.raw)
        cls.cfg = load_config(ROOT / "configs/smoke.yaml")
        cls.cfg["environment"]["local_dataset_path"] = str(cls.raw)
        cls.datapatch = patch("nas.data.ROOT", cls.root)
        cls.datapatch.start()
        cls.addClassCleanup(cls.datapatch.stop)
        cls.cfg["search"]["mel_bins"] = [64, 128]
        cls.data = datasets(cls.cfg)

    def test_legacy_one_second_feature_identity(self):
        import shutil
        from nas.config import digest
        from nas.data import read_cache

        for mel, expected in [
            (64, "a2405da37f7c86cda94e4d08a490231821dfa9184973bf974f6c3c5af240ab8c"),
            (128, "804d2825f3a5f1846978e31e5bf6374ffe80016aab300aa7eaffdd4053d2d75c"),
        ]:
            ds = self.data[mel]
            spec = frontend(mel, 1.0)
            self.assertEqual(digest(spec), expected)
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp) / "legacy"
                shutil.copytree(ds["folder"], folder)
                file = folder / "manifest.json"
                manifest = json.loads(file.read_text())
                manifest.pop("audio_samples", None)
                file.write_text(json.dumps(manifest))
                self.assertEqual(read_cache(folder, spec)["fingerprint"], ds["fingerprint"])
                manifest["audio_samples"] = 8000
                file.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "sample/frame"):
                    read_cache(folder, spec)

    def test_dynamic_features_models_and_archive(self):
        import copy
        from nas.data import crops, extract, package_cache, stage_cache

        cfg = copy.deepcopy(self.cfg)
        cfg["search"]["mel_bins"] = [64]
        clip = next((self.raw / "audio/fold1").glob("*.wav"))
        baseline = self.data[64]["fingerprint"]
        fingerprints = set()
        for i, (length, frames) in enumerate([(0.5, 51), (1.5, 151), (2.0, 201)]):
            cfg["application"]["L_s"] = length
            ds = datasets(cfg)[64]
            fingerprints.add(ds["fingerprint"])
            self.assertNotEqual(ds["fingerprint"], baseline)
            self.assertEqual(ds["train"][0].shape, (240, frames, 64, 1))
            samples = representative(ds, 200)
            self.assertEqual(samples.shape, (200, frames, 64, 1))
            (wave,) = crops(clip, clip.name, False, round(16000 * length))
            self.assertEqual(len(wave), round(16000 * length))
            if length > 1:
                self.assertEqual((wave[0], wave[-1]), (0.0, 0.0))
            self.assertEqual(extract(wave, 64).shape, (frames, 64))
            ops = [["SC", "DW", "IR2"], ["IR4", "DW", "SC"], ["DW", "IR2", "IR4"]][i]
            model = build(
                samples.shape[1:],
                [dict(conv=c, width=16, blocks=1, kernel=[3, 3]) for c in ops],
                42,
            )
            self.assertGreater(macs(model), 0)
            _, runner = export(model, samples)
            self.assertEqual(runner(samples[:1]).shape, (1, 10))
            self.assertGreater(activation_peak(runner), frames * 64)
            if length == 1.5:
                archive = package_cache(ds["folder"], self.root / "dynamic-export")
                self.assertIn("24000samples", archive.name)
                staged = stage_cache(
                    archive, self.root / "dynamic-staged", frontend(64, length), None
                )
                np.testing.assert_array_equal(samples, staged["calibration"])
        self.assertEqual(len(fingerprints), 3)

    def test_stride_changes_only_measurement_and_resume(self):
        import copy
        from nas.run import setup

        cfg = copy.deepcopy(self.cfg)
        cfg["search"].update(
            platforms=["Pi4"],
            mel_bins=[64],
            conv_types=["DW"],
            blocks_per_stage=[1],
            kernels=[[3, 3]],
            widths_by_stage=[[16], [24], [32]],
        )
        cfg["application"].update(L_s=1.5, S_s=0.25)
        cfg["environment"].update(
            trials=1, run_name="dynamic-short", training_cache_dir=str(self.root / "shared-fit")
        )
        cfg["training"]["epochs"] = 1
        with patch("nas.run.ROOT", self.root):
            first = run(cfg)
            ds = datasets(cfg)
            for key in ("L_s", "S_s"):
                changed = copy.deepcopy(cfg)
                changed["application"][key] = 2.0
                with self.assertRaisesRegex(ValueError, "new run_name"):
                    setup(first, changed, ds)
            cfg["environment"]["run_name"] = "dynamic-long"
            cfg["application"]["S_s"] = 2.0
            with patch.object(
                tf.keras.Model, "fit", side_effect=AssertionError("shared cache miss")
            ):
                second = run(cfg)
        for folder, stride, hit in [(first, 0.25, "0"), (second, 2.0, "1")]:
            req = json.loads((folder / "trial_001_config.json").read_text())
            self.assertEqual(
                (req["audio_samples"], req["time_frames"], req["S_s"]), (24000, 151, stride)
            )
            self.assertEqual(req["input_shape"], [1, 151, 64, 1])
            self.assertEqual(req["additional_pcm_bytes"], 16000)
            self.assertEqual(
                req["estimated_ram_bytes"],
                sum(
                    req[k]
                    for k in [
                        "additional_pcm_bytes",
                        "activation_peak_bytes",
                        "weights_estimate_bytes",
                        "fixed_runtime_overhead_bytes",
                    ]
                ),
            )
            with (folder / "report.csv").open() as f:
                (row,) = csv.DictReader(f)
            self.assertEqual(row["training_cache_hit"], hit)
            if folder == first:
                previous = req
                energy = float(row["energy_mj"])
            else:
                for key in (
                    "architecture_id",
                    "cache_fingerprint",
                    "calibration_sha256",
                    "input_shape",
                ):
                    self.assertEqual(req[key], previous[key])
                self.assertGreater(float(row["energy_mj"]), energy)
                self.assertEqual(
                    (first / "trial_001_trained.tflite").read_bytes(),
                    (folder / "trial_001_trained.tflite").read_bytes(),
                )

    def test_hardware_calibration(self):
        from nas.run import check_input

        ds = self.data[64]
        samples = representative(ds, 200)
        self.assertEqual(len(samples), 200)
        np.testing.assert_array_equal(samples, representative(ds, 200))
        self.assertEqual(ds["fingerprint"], ds["manifest"]["cache_fingerprint"])
        tensor = dict(scale=0.125, zero_point=-2, shape=[1, 101, 64, 1], dtype="int8")
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            check_input(folder, ds["fingerprint"], tensor)
            with self.assertWarns(RuntimeWarning):
                original = check_input(folder, ds["fingerprint"], dict(tensor, zero_point=1))
            self.assertEqual(original, tensor)

    def test_cache_and_graphs(self):
        for mel, data in self.data.items():
            with self.subTest(mel=mel):
                x, y = data["train"]
                self.assertEqual(x.shape, (240, 101, mel, 1))
                self.assertEqual(x.dtype, np.float32)
                self.assertEqual(set(y), set(range(10)))
                self.assertTrue(np.allclose(x.mean((0, 1)), 0, atol=2e-4))
                source = data["manifest"]["dataset_sha256"]
                (folder,) = (self.root / "communications/.feature-cache").glob(f"v1_1s_{mel}_*")
                with self.assertRaises(ValueError):
                    load(folder, frontend(128 if mel == 64 else 64), source, inventory(self.raw))
                for op in ("SC", "DW", "IR2", "IR4"):
                    stages = [
                        dict(blocks=2, conv=op, kernel=k, width=w)
                        for k, w in zip([[3, 3], [5, 1], [1, 5]], [16, 24, 32])
                    ]
                    model = build(x.shape[1:], stages, 42)
                    self.assertEqual(model.output_shape, (None, 10))
                    h, f, cin = 101, mel, 1
                    expected = 320
                    for i, s in enumerate(stages):
                        area, cout = int(np.prod(s["kernel"])), s["width"]
                        for _ in range(2):
                            if op == "SC":
                                expected += h * f * area * cin * cout
                            elif op == "DW":
                                expected += h * f * cin * (area + cout)
                            else:
                                expected += h * f * (cin * int(op[-1])) * (cin + area + cout)
                            cin = cout
                        if i < 2:
                            h, f = h // 2, f // 2
                    self.assertEqual(macs(model), expected)
                    content, runner = export(model, representative(data, 4))
                    self.assertGreater(len(content), 0)
                    self.assertGreaterEqual(activation_peak(runner), 101 * mel * 16)
                    self.assertEqual("ADD" in runner.metadata()["operators"], op.startswith("IR"))

    def test_resume_mid_epoch_and_rebuild(self):
        import copy

        cfg = copy.deepcopy(self.cfg)
        cfg["environment"].update(
            run_name="resume",
            hw_selection="separate",
            sampler="Random",
            trials=3,
            skip_training=False,
        )
        cfg["training"]["epochs"] = 2
        cfg["proxy"]["macs_per_ms"]["RP2040"] = 1
        cfg["search"].update(
            mel_bins=[64],
            conv_types=["DW"],
            blocks_per_stage=[1],
            kernels=[[3, 3]],
            widths_by_stage=[[16], [24], [32]],
        )
        real_fit = tf.keras.Model.fit

        class Interrupt(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                raise KeyboardInterrupt()

        def interrupted_fit(model, *args, **kwargs):
            kwargs["callbacks"].append(Interrupt())
            return real_fit(model, *args, **kwargs)

        folder = self.root / "communications/resume"
        with (
            patch("nas.run.ROOT", self.root),
            patch("nas.run.datasets", return_value=self.data),
        ):
            with (
                patch.object(tf.keras.Model, "fit", interrupted_fit),
                self.assertRaises(KeyboardInterrupt),
            ):
                run(cfg)
            req = json.loads((folder / "trial_001_config.json").read_text())
            from nas.run import attempt

            def stop_before_second(*args):
                if args[6] == 2:
                    raise KeyboardInterrupt()
                return attempt(*args)

            with (
                patch("nas.run.attempt", stop_before_second),
                self.assertRaises(KeyboardInterrupt),
            ):
                run(cfg)
            with (folder / "report.csv").open() as f:
                (first,) = csv.DictReader(f)
            with (
                patch.object(tf.keras.Model, "fit", interrupted_fit),
                self.assertRaises(KeyboardInterrupt),
            ):
                run(cfg)
            second_path = folder / "trial_002_config.json"
            second = json.loads(second_path.read_text())
            second_path.unlink()  # Recover via durable proposal after CSV publication.
            (folder / "trial_002_dummy.tflite").write_bytes(b"partial")
            run(cfg)
            second_new = json.loads(second_path.read_text())
            self.assertEqual(second_new["architecture"], second["architecture"])
            self.assertEqual(second_new["platform"], second["platform"])
            self.assertNotEqual(second_new["attempt_id"], second["attempt_id"])
            new = json.loads((folder / "trial_001_config.json").read_text())
            self.assertNotEqual(req["attempt_id"], new["attempt_id"])
            self.assertEqual(req["architecture"], new["architecture"])
            saved = (folder / "report.csv").read_bytes()
            with (folder / "report.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0], first)
            self.assertEqual([r["trial_num"] for r in rows], ["1", "2", "3"])
            self.assertEqual([r["restart_count"] for r in rows], ["1", "1", "0"])
            self.assertEqual([r["training_cache_hit"] for r in rows], ["0", "0", "1"])
            self.assertEqual(rows[0]["valid_candidate"], "0")
            self.assertTrue(rows[0]["test_accuracy"])
            self.assertEqual(rows[0]["objective_energy_mj"], rows[0]["penalty_energy_mj"])
            self.assertNotEqual(rows[0]["objective_energy_mj"], rows[0]["energy_mj"])
            log = (folder / "nas.log").read_text()
            self.assertIn("Resume=True finalized=0/3 starting_trial=1", log)
            self.assertIn("Resume=True finalized=1/3 starting_trial=2", log)
            self.assertIn("Progress 3/3 (100.0%)", log)
            self.assertIn("[Trial 001/003][Epoch 01/02]", log)
            for row in rows:
                self.assertIn(
                    f"objective_f1={row['objective_f1']} objective_energy_mj={row['objective_energy_mj']}",
                    log,
                )
            journal = folder / "optuna_history.json"
            original = json.loads(journal.read_text())
            self.assertEqual(len(original["trials"]), 3)
            self.assertGreater(original["trials"][0]["known_restarted_training_s"], 0)
            # Crash after durable history, before final CSV replacement.
            with (folder / "report.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=COLUMNS)
                w.writeheader()
                w.writerows([*rows[:-1], original["trials"][-1]["before_final"]])
            run(cfg)
            self.assertEqual(saved, (folder / "report.csv").read_bytes())
            journal.unlink()
            run(cfg)
            self.assertEqual(saved, (folder / "report.csv").read_bytes())
            replay = json.loads(journal.read_text())["trials"]
            self.assertEqual(
                [(e["params"], e["final"]) for e in replay],
                [(e["params"], e["final"]) for e in original["trials"]],
            )
            cfg["training"]["patience"] += 1
            with self.assertRaises(ValueError):
                run(cfg)

    def test_recover_joint_publication_boundaries(self):
        import copy
        from nas.run import reconcile

        cfg = copy.deepcopy(self.cfg)
        cfg["environment"].update(trials=1, run_name="publication")
        cfg["search"].update(platforms=["Pi4"], mel_bins=[64])
        cfg["training"]["epochs"] = 1
        folder = self.root / "communications/publication"
        store = folder / "optuna_history.json"
        with (
            patch("nas.run.ROOT", self.root),
            patch("nas.run.datasets", return_value=self.data),
        ):
            with (
                patch("nas.run.export", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                run(cfg)
            proposal = json.loads(store.read_text())
            with (folder / "report.csv").open() as f:
                self.assertEqual(list(csv.DictReader(f)), [])
            with (
                patch("nas.run.train", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                run(cfg)
            req = json.loads((folder / "trial_001_config.json").read_text())
            report = Report(folder, req["run_id"])
            (active,) = report.read()
            dummy = folder / "trial_001_dummy.tflite"
            # Keep only the request as proposal evidence. A missing/damaged
            # dummy cannot invalidate the architecture of an unfinished trial.
            for partial in (None, b"partial"):
                store.unlink()
                if partial is None:
                    dummy.unlink()
                else:
                    dummy.write_bytes(partial)
                history = reconcile(report, store, folder, ["joint"], cfg)
                self.assertEqual(history["trials"][0]["params"], proposal["trials"][0]["params"])
            report.path.unlink()
            store.unlink()  # Only the first unfinished request remains.
            run(cfg)
            (row,) = report.read()
            self.assertEqual(row["architecture_id"], active["architecture_id"])
            self.assertNotEqual(row["attempt_id"], active["attempt_id"])
            self.assertEqual(row["trial_status"], "finalized")
            with self.assertRaises(Conflict):
                report.measurement(active, {"measurement_status": "error"})
            dummy.write_bytes(b"corrupt finalized model")
            with self.assertRaisesRegex(Conflict, "Dummy artifact"):
                run(cfg)

    def test_timeout_after_training_and_corrupt_training_cache(self):
        import copy
        import nas.run as host

        cfg = copy.deepcopy(self.cfg)
        cfg["environment"].update(
            measurement="HIL",
            run_name="timeout",
            trials=2,
            hw_selection="separate",
            measurement_timeout_s=0.01,
            poll_interval_s=0.005,
        )
        cfg["training"]["epochs"] = 1
        cfg["search"].update(
            platforms=["RP2040", "Pi4"],
            mel_bins=[64],
            conv_types=["DW"],
            blocks_per_stage=[1],
            kernels=[[3, 3]],
            widths_by_stage=[[16], [24], [32]],
        )
        folder = self.root / "communications/timeout"
        original = host.train

        def training(*args, **kwargs):
            for file in (folder / "training_cache").glob("*.zip"):
                file.write_bytes(b"corrupt cache")
            return original(*args, **kwargs)

        with (
            patch("nas.run.ROOT", self.root),
            patch("nas.run.datasets", return_value=self.data),
            patch("nas.run.train", training),
        ):
            with (
                patch.object(Report, "wait", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                run(cfg)
            with (folder / "report.csv").open() as stream:
                (pending,) = csv.DictReader(stream)
            self.assertEqual(pending["measurement_status"], "pending")
            journal = json.loads((folder / "optuna_history.json").read_text())
            self.assertGreater(
                journal["trials"][0]["training_seconds_by_attempt"][pending["attempt_id"]],
                0,
            )
            run(cfg)
        with (folder / "report.csv").open() as f:
            rows = list(csv.DictReader(f))
        log = (folder / "nas.log").read_text()
        self.assertNotEqual(rows[0]["attempt_id"], pending["attempt_id"])
        self.assertEqual(rows[0]["architecture_id"], pending["architecture_id"])
        self.assertEqual(rows[0]["restart_count"], "1")
        self.assertIn("Waiting for hardware", log)
        self.assertIn("reason=timeout", log)
        self.assertIn("HW=PENDING", log)
        for row in rows:
            self.assertTrue((folder / f"trial_{int(row['trial_num']):03}_dummy.tflite").is_file())
            self.assertTrue((folder / f"trial_{int(row['trial_num']):03}_config.json").is_file())
            self.assertEqual(row["trial_status"], "finalized")
            self.assertEqual(row["objective_energy_mj"], "")
            self.assertEqual(row["measurement_failure_reason"], "timeout")
            self.assertEqual(row["energy_mj"], "")
            self.assertEqual(row["training_cache_hit"], "0")
            self.assertEqual(row["epochs"], "1")
            self.assertTrue(row["macro_f1"])
            self.assertEqual(row["objective_f1"], "")
            self.assertEqual(row["valid_candidate"], "0")

        # Simulate a crash between durable FAIL and final CSV replacement.
        journal = json.loads((folder / "optuna_history.json").read_text())
        saved_report = (folder / "report.csv").read_bytes()
        with (folder / "report.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, COLUMNS)
            writer.writeheader()
            writer.writerows([rows[0], journal["trials"][1]["before_final"]])
        studies = []
        make_study = search.study

        def capture(*args):
            study = make_study(*args)
            studies.append(study)
            return study

        with (
            patch("nas.run.ROOT", self.root),
            patch("nas.run.datasets", return_value=self.data),
            patch("nas.search.study", capture),
            patch("nas.run.attempt", side_effect=AssertionError("repeated finalized slot")),
        ):
            run(cfg)
        self.assertEqual((folder / "report.csv").read_bytes(), saved_report)
        for study in studies:
            self.assertEqual(study.trials[0].state.name, "FAIL")
            self.assertIsNone(study.trials[0].values)
        from nas.analysis import analyze

        output = self.root / "timeout-analysis"
        analyze([folder], output)
        with (output / "pareto.csv").open() as f:
            self.assertEqual(list(csv.DictReader(f)), [])
        with (output / "progress.csv").open() as f:
            last = list(csv.DictReader(f))[-1]
        self.assertEqual(float(last["hypervolume"]), 0)
        self.assertEqual(
            (last["finalized_requests_issued"], last["known_requests_issued"]),
            ("2", "3"),
        )
        self.assertEqual(
            (
                last["finalized_slots"],
                last["optuna_failed"],
                last["hardware_completed"],
                last["hardware_errors"],
            ),
            ("2", "2", "0", "2"),
        )
        self.assertAlmostEqual(
            float(last["training_seconds"]),
            sum(float(r["training_time_s"]) for r in rows)
            + journal["trials"][0]["known_restarted_training_s"],
        )

    def test_portable_archive_without_raw_audio(self):
        import copy
        from nas.data import package_cache

        cfg = copy.deepcopy(self.cfg)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cache = self.data[64]
            archive = package_cache(cache["folder"], base / "drive")
            self.assertTrue(archive.is_file())
            cfg["environment"].update(
                host="colab",
                feature_cache_dir=str(archive.parent),
                local_cache_dir=str(base / "local"),
                dataset_drive_path=str(base / "absent"),
            )
            cfg["search"]["mel_bins"] = [64]
            with patch("nas.data.inventory", side_effect=AssertionError("raw audio accessed")):
                copied = datasets(cfg)[64]
                self.assertEqual(cache["fingerprint"], copied["fingerprint"])
                np.testing.assert_array_equal(cache["calibration"], copied["calibration"])
                with patch(
                    "nas.data.shutil.copyfile",
                    side_effect=AssertionError("redundant transfer"),
                ):
                    self.assertEqual(datasets(cfg)[64]["folder"], copied["folder"])

    def test_colab_cache_staging_and_repair(self):
        import copy

        cfg = copy.deepcopy(self.cfg)
        drive = self.root / "simulated-drive"
        local = self.root / "simulated-content"
        cfg["environment"].update(
            host="colab", dataset_drive_path=str(self.raw), output_root=str(drive)
        )
        cfg["search"]["mel_bins"] = [64]
        with patch("nas.data.COLAB_CACHE", local):
            first = datasets(cfg)[64]
            self.assertEqual(first["fingerprint"], self.data[64]["fingerprint"])
            with patch(
                "nas.data.shutil.copytree",
                side_effect=AssertionError("redundant session copy"),
            ):
                second = datasets(cfg)[64]
                self.assertEqual(first["fingerprint"], second["fingerprint"])
            (staged,) = local.glob("v1*/train_index.npz")
            staged.write_bytes(b"damaged")
            recovered = datasets(cfg)[64]
            self.assertEqual(recovered["fingerprint"], first["fingerprint"])
            self.assertEqual(staged.read_bytes(), b"damaged")

    def test_training_failure_preserves_proxy_result(self):
        import copy

        cfg = copy.deepcopy(self.cfg)
        cfg["environment"].update(run_name="failed_fit", trials=1)
        cfg["search"].update(platforms=["Pi4"], mel_bins=[64])
        with (
            patch("nas.run.ROOT", self.root),
            patch("nas.run.datasets", return_value=self.data),
            patch.object(tf.keras.Model, "fit", side_effect=RuntimeError("failed fit")),
        ):
            folder = run(cfg)
        with (folder / "report.csv").open() as f:
            (row,) = csv.DictReader(f)
        self.assertEqual((row["measurement_status"], row["training_status"]), ("valid", "error"))
        self.assertEqual(row["valid_candidate"], "0")
        self.assertEqual(row["test_accuracy"], "")
        self.assertEqual(row["objective_energy_mj"], "")
        self.assertNotEqual(row["energy_mj"], row["objective_energy_mj"])

    def test_dummy_export_failure(self):
        import copy

        cfg = copy.deepcopy(self.cfg)
        cfg["environment"].update(run_name="bad_export", trials=1)
        cfg["search"].update(platforms=["RP2040"], mel_bins=[64])
        with (
            patch("nas.run.ROOT", self.root),
            patch("nas.run.datasets", return_value=self.data),
            patch("nas.run.export", side_effect=ValueError("conversion failed")),
        ):
            folder = run(cfg)
        with (folder / "report.csv").open() as f:
            (row,) = csv.DictReader(f)
        self.assertGreater(int(row["estimated_ram_bytes"]), 0)
        self.assertEqual(row["measurement_failure_reason"], "dummy_export_error")
        self.assertEqual(row["objective_energy_mj"], "")
        self.assertFalse((folder / "trial_001_dummy.tflite").exists())

    def test_hil_fit_overrides_high_estimate_without_peak_header(self):
        import copy
        from nas.train import train

        cfg = copy.deepcopy(self.cfg)
        cfg["environment"].update(measurement="HIL", trials=1, run_name="overestimate")
        cfg["search"].update(platforms=["RP2040"], mel_bins=[64])
        cfg["application"]["ram_platform_kib"]["RP2040"] = 1
        cfg["training"]["epochs"] = 1
        folder = self.root / "communications/overestimate"

        def worker_and_train(*args, **kwargs):
            initial = args[4]
            self.assertGreater(float(initial["violation_ratio"]), 1)
            request = json.loads((folder / "trial_001_config.json").read_text())
            self.assertEqual(
                request["estimated_ram_bytes"],
                request["activation_peak_bytes"] + request["weights_estimate_bytes"] + 84580,
            )
            report = Report(folder, initial["run_id"])
            columns = [k for k in COLUMNS if k != "peak_ram_bytes"]
            with report.path.open("w", newline="") as f:
                writer = csv.DictWriter(f, columns)
                writer.writeheader()
                writer.writerow({k: initial[k] for k in columns})
            report.measurement(
                initial,
                dict(
                    measurement_status="valid",
                    RAM_pass=True,
                    logmel_latency_ms=10,
                    inference_latency_ms=20,
                    latency_ms=30,
                    energy_mj=100,
                    energy_source="measured",
                ),
            )
            return train(*args, **kwargs)

        with (
            patch("nas.run.ROOT", self.root),
            patch("nas.run.datasets", return_value=self.data),
        ):
            with patch("nas.run.train", worker_and_train):
                run(cfg)
            saved = (folder / "report.csv").read_bytes()
            run(cfg)
            self.assertEqual(saved, (folder / "report.csv").read_bytes())
        with (folder / "report.csv").open() as f:
            (row,) = csv.DictReader(f)
        self.assertNotIn("peak_ram_bytes", row)
        self.assertEqual((row["valid_candidate"], row["epochs"], row["skipped"]), ("1", "1", "0"))
        self.assertEqual(row["objective_energy_mj"], row["energy_mj"])
        self.assertEqual(row["objective_f1"], row["macro_f1"])

    def test_external_result_at_epoch_boundary(self):
        import copy

        cfg = copy.deepcopy(self.cfg)
        cfg["environment"].update(
            measurement="HIL",
            run_name="external_mock",
            trials=1,
        )
        cfg["search"]["mel_bins"] = [64]
        real_fit = tf.keras.Model.fit
        folder = self.root / "communications/external_mock"

        class ExternalResult(tf.keras.callbacks.Callback):
            def on_epoch_begin(self, epoch, logs=None):
                request = json.loads((folder / "trial_001_config.json").read_text())
                report = Report(folder, request["run_id"])
                (row,) = report.read()
                report.measurement(
                    row,
                    dict(
                        measurement_status="infeasible",
                        RAM_pass=0,
                        measurement_failure_reason="ram_limit",
                    ),
                )

        def fit(model, *args, **kwargs):
            kwargs["callbacks"].append(ExternalResult())
            return real_fit(model, *args, **kwargs)

        with (
            patch("nas.run.ROOT", self.root),
            patch("nas.run.datasets", return_value=self.data),
            patch.object(tf.keras.Model, "fit", fit),
        ):
            run(cfg)
        with (folder / "report.csv").open() as f:
            (row,) = csv.DictReader(f)
        self.assertEqual(
            (row["epochs"], row["skipped"], row["training_status"]),
            ("1", "1", "canceled"),
        )
        self.assertEqual(row["test_accuracy"], "")
        from nas.protocol import penalty_values

        ratio, energy = penalty_values(row, cfg)
        self.assertEqual(float(row["violation_ratio"]), ratio)
        self.assertEqual(float(row["objective_energy_mj"]), energy)
        self.assertEqual(float(row["objective_f1"]), 0)
        self.assertIn("Hardware stopped training after 1 epochs", (folder / "nas.log").read_text())
        self.assertFalse((folder / "trial_001_trained.tflite").exists())


if __name__ == "__main__":
    unittest.main()
