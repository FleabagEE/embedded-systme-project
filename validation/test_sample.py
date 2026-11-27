"""Exercise the shipped measurement-only package with a simulated external worker."""

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import yaml
from nas.config import ROOT
from nas.model import dense_quantization
from nas.protocol import COLUMNS, HW, Report, verify_outcome
from quantization.validate_int8 import TFLiteRunner

SAMPLE = ROOT / "deployment/sample_64"


class HardwarePackage(unittest.TestCase):
    def test_files_and_protocol(self):
        saved = yaml.safe_load((SAMPLE / "config.txt").read_text())
        (initial,) = Report(SAMPLE, saved["run_id"]).read()
        self.assertEqual(initial["measurement_status"], "pending")
        self.assertFalse(any(initial[k] for k in HW[1:]))
        with (SAMPLE / "report_example.csv").open() as f:
            reader = csv.DictReader(f)
            self.assertEqual(reader.fieldnames, COLUMNS)
            example = list(reader)
        saved["settings"]["environment"]["measurement"] = "proxy"
        for row in example[:-1]:
            verify_outcome(row, saved["settings"])
        architectures = []
        for n, board in enumerate(("RP2040", "ESP32-S3", "Pi4"), 1):
            base = f"trial_{n:03}"
            req = json.loads((SAMPLE / f"{base}_config.json").read_text())
            path = SAMPLE / f"{base}_dummy.tflite"
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), req["dummy_sha256"])
            manifest = json.loads((SAMPLE / req["feature_manifest"]).read_text())
            self.assertEqual(req["cache_fingerprint"], manifest["cache_fingerprint"])
            self.assertEqual(req["platform"], board)
            runner = TFLiteRunner(model_path=path, require_int8=True)
            self.assertEqual(
                runner.metadata()["input"],
                dict(
                    shape=req["input_shape"], dtype=req["input_dtype"], **req["input_quantization"]
                ),
            )
            self.assertEqual(dense_quantization(runner), req["dense_weight_quantization"])
            self.assertEqual(runner(np.zeros(req["input_shape"], np.float32)).shape, (1, 10))
            architectures.append(req["architecture_id"])
        self.assertEqual(len(set(architectures)), 1)
        with tempfile.TemporaryDirectory() as tmp:
            live = Path(tmp) / "worker"
            proc = subprocess.Popen(
                [sys.executable, str(SAMPLE / "publish.py"), str(live), "--timeout", "20"]
            )
            try:
                for n in range(1, 4):
                    request = live / f"trial_{n:03}_config.json"
                    deadline = time.monotonic() + 20
                    while not request.exists():
                        self.assertIsNone(proc.poll())
                        self.assertLess(time.monotonic(), deadline)
                        time.sleep(0.05)
                    req = json.loads(request.read_text())
                    report = Report(live, req["run_id"])
                    rows = report.read()
                    self.assertEqual(len(rows), n)
                    self.assertEqual(rows[-1]["attempt_id"], req["attempt_id"])
                    self.assertEqual(rows[-1]["model_hash"], req["dummy_sha256"])
                    self.assertTrue(all(r["trial_status"] == "finalized" for r in rows[:-1]))
                    report.measurement(
                        rows[-1],
                        dict(
                            measurement_status="error",
                            measurement_failure_reason="simulated_validation",
                        ),
                    )
                self.assertEqual(proc.wait(timeout=10), 0)
                self.assertEqual(report.read()[-1]["trial_status"], "finalized")
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
