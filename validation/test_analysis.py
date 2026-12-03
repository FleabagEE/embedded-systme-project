"""Offline reports from synthetic durable trial records; no model runtime is needed."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from nas.analysis import analyze, inspect_trials, load_run
from nas.config import ROOT, digest, load_config
from nas.protocol import COLUMNS, LEGACY_POLICY, OBJECTIVE_POLICY, objective_fields
from nas.report_figures import paired_data


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


class Reporting(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.out = self.root / "report"

    def fixture(self, name, changes, policy=OBJECTIVE_POLICY, strategy="joint"):
        path = self.root / name
        path.mkdir()
        cfg = load_config(ROOT / "configs/nas.yaml")
        cfg["environment"].update(trials=len(changes), hw_selection=strategy)
        saved = dict(
            run_id=name, settings=cfg, objective_policy=policy, cache_fingerprints={64: "fixture"}
        )
        (path / "config.txt").write_text(yaml.safe_dump(saved))
        with (path / "report.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[k for k in COLUMNS if k != "peak_ram_bytes"])
            writer.writeheader()
            for i, extra in enumerate(changes, 1):
                row = dict.fromkeys(writer.fieldnames, "")
                row.update(
                    run_id=name,
                    study_id="joint" if strategy == "joint" else "Pi4",
                    trial_num=str(i),
                    attempt_id=f"a{i}",
                    architecture_id=f"arch{i}",
                    model_hash="dummy",
                    platform="Pi4",
                    mel_bins="64",
                    L_s="1",
                    S_s="1",
                    trial_status="finalized",
                    measurement_status="valid",
                    RAM_pass="1",
                    training_status="completed",
                    estimated_ram_bytes="100",
                    energy_source="proxy",
                    energy_mj="20",
                    logmel_latency_ms="1",
                    inference_latency_ms="2",
                    latency_ms="3",
                    macro_f1=".8",
                    val_accuracy=".8",
                    val_accuracy_fp32=".8",
                    test_accuracy=".2",
                    test_macro_f1=".2",
                    training_cache_hit="0",
                    skipped="0",
                    epochs="2",
                    training_time_s="4",
                    total_trial_time_s="6",
                    restart_count="0",
                )
                row.update(extra)
                row.update(objective_fields(row, cfg, policy))
                writer.writerow(row)
        return path

    def test_single_exports_and_accounting(self):
        folder = self.fixture(
            "single",
            [
                {},
                dict(
                    energy_mj="25",
                    macro_f1=".7",
                    training_cache_hit="1",
                    epochs="45",
                    training_time_s="500",
                ),
                dict(RAM_pass="0", skipped="1", training_status="canceled", restart_count="1"),
                dict(
                    RAM_pass="",
                    training_status="skipped",
                    skipped="1",
                    epochs="0",
                    training_time_s="0",
                ),
                dict(measurement_status="error", measurement_failure_reason="timeout"),
            ],
        )
        (folder / "optuna_history.json").write_text(
            json.dumps(
                dict(
                    run_id="single",
                    trials=[
                        {"study_id": "joint"},
                        {"study_id": "joint"},
                        {
                            "study_id": "joint",
                            "training_seconds_by_attempt": {"old": 3, "a3": 4},
                            "restarted_attempts": {"old": {"request_publication_verified": True}},
                        },
                    ],
                )
            )
        )
        before = (folder / "report.csv").read_bytes()
        analyze([folder], self.out, min_f1=0.9, max_energy=20)
        self.assertEqual((folder / "report.csv").read_bytes(), before)
        summary = read(self.out / "experiment_summary.csv")[0]
        self.assertEqual(float(summary["training_seconds"]), 15)
        self.assertEqual(int(summary["known_requests_issued"]), 6)
        self.assertEqual(int(summary["training_cache_hits"]), 1)
        self.assertEqual(read(self.out / "pareto.csv")[0]["trial_num"], "1")
        self.assertEqual(len(read(self.out / "pareto.csv")), 1)
        self.assertEqual(
            [r["primary_outcome"] for r in read(self.out / "trial_outcomes.csv")],
            [
                "Feasible",
                "Feasible",
                "RAM infeasible",
                "Unknown or malformed telemetry",
                "Proxy evaluation error",
            ],
        )
        selected = json.loads((self.out / "selected_models.json").read_text())
        self.assertEqual(selected[0]["artifact_status"], "missing")
        self.assertEqual(selected[3]["status"], "no_match")
        for ext in ("png", "pdf", "csv"):
            self.assertEqual(len(list(self.out.glob(f"fig*.{ext}"))), 8)
        self.assertTrue((self.out / "search.png").is_file())

    def test_global_repeats_and_budget(self):
        a = self.fixture("a", [{}, dict(energy_mj="10", macro_f1=".6")])
        b = self.fixture(
            "b", [dict(energy_mj="1", macro_f1=".99"), dict(RAM_pass="0"), {}], strategy="separate"
        )
        with self.assertRaisesRegex(ValueError, "budget"):
            analyze([a, b], self.out, mode="global")
        with patch("nas.report_figures.render"):
            analyze(
                [b, a], self.out, mode="global", budget=2, reference=500, max_energy=12, min_f1=0.7
            )
        global_front = read(self.out / "pareto_global.csv")
        self.assertEqual({r["run"] for r in global_front}, {"a"})
        self.assertEqual({r["matched_evaluations"] for r in global_front}, {"2"})
        selected = read(self.out / "selected_models.csv")
        self.assertEqual([r["trial_num"] for r in selected], ["1", "2", "1", "1", "2"])
        self.assertEqual(float(read(self.out / "progress.csv")[0]["energy_reference_mj"]), 500)
        saved = yaml.safe_load((b / "config.txt").read_text())
        saved["cache_fingerprints"] = {64: "other"}
        (b / "config.txt").write_text(yaml.safe_dump(saved))
        with self.assertRaisesRegex(ValueError, "cache_fingerprints"):
            analyze([a, b], self.out, budget=2)
        with patch("nas.report_figures.render"):
            result = analyze([a, b], self.out, comparison="exploratory")
        self.assertTrue(any("Partial" in w for w in result["warnings"]))

    def test_legacy_no_feasible_and_identity(self):
        folder = self.fixture(
            "legacy", [dict(measurement_status="error"), dict(RAM_pass="0")], LEGACY_POLICY
        )
        run = load_run(folder)
        rows, prog = inspect_trials(dict(run, label="legacy"), None, 7500)
        self.assertTrue(all(r["objective_f1"] for r in rows))
        self.assertEqual(prog[-1]["hypervolume"], 0)
        folder = self.fixture("new", [{}])
        req = dict(
            run_id="new",
            trial_num=1,
            attempt_id="a1",
            architecture=[{"width": 16}],
            frontend={"mel_bins": 64},
            dummy_sha256="dummy",
            platform="Pi4",
            mel_bins=64,
            trained_input_metadata="trained.json",
        )
        req["architecture_id"] = digest([req["architecture"], req["frontend"]])
        path = folder / "report.csv"
        path.write_text(path.read_text().replace("arch1", req["architecture_id"]))
        (folder / "trial_001_config.json").write_text(json.dumps(req))
        (folder / "trial_001_trained.tflite").write_bytes(b"fixture")
        import hashlib

        meta = dict(
            run_id="new",
            trial_num=1,
            attempt_id="a1",
            model_sha256=hashlib.sha256(b"fixture").hexdigest(),
        )
        (folder / "trained.json").write_text(json.dumps(meta))
        with patch("nas.report_figures.render"):
            analyze([folder], self.out)
        self.assertEqual(
            read(self.out / "selected_models.csv")[0]["artifact_status"], "sha256_verified"
        )
        (folder / "trial_001_trained.tflite").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "identity"):
            analyze([folder], self.out)

    def test_optional_pairs_and_cpu_cli(self):
        folder = self.fixture("cpu", [dict(RAM_pass="0")])
        files = {}
        for experiment, variants, metric in [
            ("e1", ["random", "trained"], "latency_ms"),
            ("e4", ["estimated", "ina228"], "energy_mj"),
        ]:
            file = self.root / (experiment + ".csv")
            files[experiment] = file
            file.write_text(
                "pair_id,architecture_id,platform,runtime_id,quantization_id,L_s,S_s,scope,variant,"
                + metric
                + "\n"
                + "".join(f"p,arch,Pi4,r,q,1,1,window,{v},{n}\n" for v, n in zip(variants, [9, 10]))
            )
        block = "import sys,runpy; sys.modules['tensorflow']=None; runpy.run_path('run_nas.py',run_name='__main__'); assert 'nas.run' not in sys.modules"
        subprocess.run(
            [
                sys.executable,
                "-c",
                block,
                "analyze",
                "--runs",
                str(folder),
                "--output",
                str(self.out),
                "--e1",
                str(files["e1"]),
                "--e4",
                str(files["e4"]),
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
        for name in ("fig09_e1", "fig10_e4"):
            self.assertTrue((self.out / (name + ".pdf")).is_file())
            self.assertAlmostEqual(
                float(read(self.out / (name + ".csv"))[0]["absolute_relative_error"]), 0.1
            )
        self.assertFalse(read(self.out / "pareto.csv"))
        file = files["e1"]
        file.write_text(file.read_text().replace("window,trained", "inference,trained"))
        with self.assertRaisesRegex(ValueError, "Incompatible pair"):
            paired_data(file, "e1")
        with self.assertRaisesRegex(ValueError, "separate"):
            analyze([folder], folder)

    def test_outcome_priority_and_axes(self):
        from nas.analysis import classify

        path = self.fixture("hil", [{}])
        run = load_run(path)
        cfg = run["cfg"]
        cfg["environment"]["measurement"] = "HIL"
        cfg["application"]["energy_limit_mj"] = 5
        row = dict(
            run["rows"][0],
            valid_candidate="0",
            energy_source="measured",
            energy_mj="6",
            inference_latency_ms="1099",
            latency_ms="1100",
        )
        for update, expected in [
            ({"RAM_pass": "0"}, "RAM infeasible"),
            ({}, "Latency infeasible"),
            ({"latency_ms": "3", "inference_latency_ms": "2"}, "Energy infeasible"),
            (
                {"measurement_status": "infeasible", "measurement_failure_reason": "flash_limit"},
                "Other infeasible",
            ),
            ({"measurement_status": "error"}, "Hardware measurement error"),
            (
                {
                    "energy_mj": "3",
                    "latency_ms": "3",
                    "inference_latency_ms": "2",
                    "training_status": "error",
                },
                "Training failure",
            ),
        ]:
            self.assertEqual(classify(dict(row, **update), cfg), expected)
        with self.assertRaisesRegex(ValueError, "does not apply"):
            analyze([path], self.out, x_axis="hardware_completed")
        with self.assertRaisesRegex(ValueError, "physical hardware"):
            analyze([path], self.out, x_axis="physical_attempts")

    def test_paired_wide_and_zero_reference(self):
        p = self.root / "wide.csv"
        p.write_text(
            "candidate_id,architecture_id,platform,runtime_id,quantization_id,L_s,S_s,scope,meter,estimated_energy_mj,measured_energy_mj\n"
            "candidate,arch,RP2040,r,q,1,1,full window,INA228,2,0\n"
        )
        self.assertIsNone(paired_data(p, "e4")[0]["absolute_relative_error"])
        p.write_text(p.read_text().replace("INA228", "unknown"))
        with self.assertRaisesRegex(ValueError, "meter"):
            paired_data(p, "e4")

    def test_stride_sweep_uses_measured_latency_only(self):
        folder = self.fixture(
            "measured",
            [{}, dict(training_status="skipped", skipped="1", RAM_pass="0", macro_f1="")],
        )
        snapshot = folder / "config.txt"
        saved = yaml.safe_load(snapshot.read_text())
        cfg = saved["settings"]
        cfg["application"].update(L_s=1.5, S_s=0.25)
        cfg["environment"]["measurement"] = "HIL"
        snapshot.write_text(yaml.safe_dump(saved))
        report = folder / "report.csv"
        rows = read(report)
        with report.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            for r in rows:
                r.update(L_s="1.5", S_s=".25", energy_source="measured")
                r.update(objective_fields(r, cfg))
                writer.writerow(r)
        with patch("nas.report_figures.render"):
            analyze([folder], self.out, stride_sweep=[0.001, 0.5])
        results = read(self.out / "trial_outcomes.csv")
        self.assertEqual(float(results[0]["average_power_mw"]), 80)
        self.assertEqual(results[1]["average_power_mw"], "")
        sweep = read(self.out / "posthoc_stride_sweep.csv")
        self.assertEqual([r["latency_deadline_pass"] for r in sweep], ["False", "True"] * 2)
        self.assertNotIn("energy_mj", sweep[0])
        self.assertNotIn("macro_f1", sweep[0])
