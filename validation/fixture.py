"""Create a small generated audio dataset for proxy smoke tests only."""

import csv
from pathlib import Path

import numpy as np
import soundfile as sf
from nas.data import CLASS_NAMES


def create(root):
    root = Path(root)
    if root.exists():
        raise FileExistsError(f"Fixture already exists: {root}")
    (root / "metadata").mkdir(parents=True)
    with (root / "metadata/UrbanSound8K.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["slice_file_name", "fold", "classID", "class"])
        for label, name in enumerate(CLASS_NAMES):
            for fold in (1 + label % 8, 9, 10):
                folder = root / "audio" / f"fold{fold}"
                folder.mkdir(parents=True, exist_ok=True)
                clip = f"fixture_{fold}_{label}.wav"
                sr = 16000 if fold % 2 else 22050
                t = np.arange(int(sr * (0.8 if fold % 3 else 1.3))) / sr
                rng = np.random.default_rng(10 * fold + label)
                sf.write(
                    folder / clip,
                    0.3 * np.sin(2 * np.pi * (170 + 75 * label) * t) + rng.normal(0, 0.04, len(t)),
                    sr,
                )
                writer.writerow([clip, fold, label, name])
