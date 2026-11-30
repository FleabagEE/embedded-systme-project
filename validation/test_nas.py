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
            {"application": {"L_s": 2}},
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
            load_config(path)["application"]["weights_in_ram"]["RP2040"], {"64": False, "128": True}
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
        snapshot["settings"]["environment"].update(legacy)

        path.write_text(yaml.safe_dump(snapshot))
        original = path.read_bytes()
        with patch(
            "nas.run.versions", return_value={"git_sha": "second", "tensorflow": "original"}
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
                with self.assertRaisesRegex(Conflict, "holds the lock"), lock(path, blocking=False):
                    self.fail("second host acquired live lock")
            finally:
                host.kill()
        self.assertTrue(path.exists())
        with lock(path, blocking=False):
            pass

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
            "nas.protocol.fcntl.flock", side_effect=[OSError(errno.EOPNOTSUPP, "unsupported"), None]
        ) as flock:
            with lock(self.folder / "remote.lock", blocking=False):
                self.assertEqual(flock.call_count, 2)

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
        with patch("nas.run.ROOT", self.root), patch("nas.run.datasets", return_value=self.data):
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

            with patch("nas.run.attempt", stop_before_second), self.assertRaises(KeyboardInterrupt):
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
        with patch("nas.run.ROOT", self.root), patch("nas.run.datasets", return_value=self.data):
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
                journal["trials"][0]["training_seconds_by_attempt"][pending["attempt_id"]], 0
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
            self.assertEqual(row["objective_energy_mj"], row["penalty_energy_mj"])
            self.assertEqual(row["measurement_failure_reason"], "timeout")
            self.assertEqual(row["energy_mj"], "")
            self.assertEqual(row["training_cache_hit"], "0")
            self.assertEqual(row["epochs"], "1")
            self.assertTrue(row["macro_f1"])
            self.assertEqual(row["objective_f1"], "0.0")
            self.assertEqual(row["valid_candidate"], "0")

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
                    "nas.data.shutil.copyfile", side_effect=AssertionError("redundant transfer")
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
                "nas.data.shutil.copytree", side_effect=AssertionError("redundant session copy")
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
        self.assertEqual(row["objective_energy_mj"], row["penalty_energy_mj"])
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
        self.assertEqual(row["objective_energy_mj"], row["penalty_energy_mj"])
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

        with patch("nas.run.ROOT", self.root), patch("nas.run.datasets", return_value=self.data):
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
            (row["epochs"], row["skipped"], row["training_status"]), ("1", "1", "canceled")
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
