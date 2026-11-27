# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""CREST fixed-fold crops and per-bin train normalization, adapted to one second."""

import csv
import hashlib
import importlib.metadata as metadata
import json
import shutil
import tempfile
from pathlib import Path
from zipfile import BadZipFile

import librosa
import numpy as np
import soundfile as sf

from .config import ROOT, digest

CLASS_NAMES = (
    "air_conditioner",
    "car_horn",
    "children_playing",
    "dog_bark",
    "drilling",
    "engine_idling",
    "gun_shot",
    "jackhammer",
    "siren",
    "street_music",
)
COLAB_CACHE = Path("/content/nas-features")
FOLDS = {"train": list(range(1, 9)), "val": [9], "test": [10]}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def frontend(mel):
    return dict(
        schema=1,
        L_s=1,
        mel_bins=mel,
        sample_rate_hz=16000,
        window="hann",
        win_length=400,
        hop_length=160,
        n_fft=512,
        center=True,
        pad_mode="constant",
        frames=1 + 16000 // 160,
        power=2,
        log="natural",
        log_floor=1e-6,
        dtype="float32",
        fmin=0,
        fmax=8000,
        htk=False,
        mel_norm="slaney",
        res_type="soxr_hq",
        normalization="train per-mel mean/std",
        epsilon=1e-8,
        fold_split=FOLDS,
        train_crops=3,
        crop_seed=1337,
        eval_crop="center",
        short_clip_pad="symmetric zeros",
        class_order=list(CLASS_NAMES),
        versions={
            p: metadata.version(p) for p in ("librosa", "numpy", "soundfile", "soxr", "scipy")
        },
    )


def inventory(root):
    records = []
    with (root / "metadata/UrbanSound8K.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            name, fold, label = row["slice_file_name"], int(row["fold"]), int(row["classID"])
            if (
                Path(name).name != name
                or fold not in range(1, 11)
                or not 0 <= label < 10
                or row["class"] != CLASS_NAMES[label]
            ):
                raise ValueError(f"Invalid UrbanSound8K record {name}")
            path = root / "audio" / f"fold{fold}" / name
            records.append((name, fold, label, sha(path)))
    if len({r[0] for r in records}) != len(records) or {r[1] for r in records} != set(range(1, 11)):
        raise ValueError("Expected unique clips and all ten UrbanSound8K folds")
    return sorted(records)


def crops(path, clip_id, train):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    wave = librosa.resample(audio.mean(axis=1), orig_sr=sr, target_sr=16000, res_type="soxr_hq")
    room = max(0, len(wave) - 16000)
    if train:
        clip_hash = int.from_bytes(hashlib.sha256(clip_id.encode()).digest()[:8], "little")
        rng = np.random.default_rng((1337 + clip_hash) % (2**63 - 1))
        starts = rng.integers(0, room + 1, size=3)
    else:
        starts = [room // 2]
    missing = max(0, 16000 - len(wave))
    wave = np.pad(wave, (missing // 2, missing - missing // 2))
    for start in starts:
        yield wave[start : start + 16000]


def extract(wave, mel):
    power = librosa.feature.melspectrogram(
        y=wave,
        sr=16000,
        n_fft=512,
        hop_length=160,
        win_length=400,
        window="hann",
        n_mels=mel,
        center=True,
        pad_mode="constant",
        power=2.0,
        fmin=0,
        fmax=8000,
        htk=False,
        norm="slaney",
    )
    return np.log(np.maximum(power, 1e-6)).T.astype(np.float32)


def members(records, split):
    return [
        (name, fold, label)
        for name, fold, label, _ in records
        if fold in FOLDS[split]
        for _ in range(3 if split == "train" else 1)
    ]


def build(folder, root, records, spec, source_hash):
    mel, frames = spec["mel_bins"], spec["frames"]
    arrays = {}
    for split in FOLDS:
        rows = members(records, split)
        x = np.lib.format.open_memmap(
            folder / f"{split}.npy", mode="w+", dtype="float32", shape=(len(rows), frames, mel, 1)
        )
        i = 0
        for name, fold, _, _ in records:
            if fold in FOLDS[split]:
                for wave in crops(root / "audio" / f"fold{fold}" / name, name, split == "train"):
                    x[i, :, :, 0] = extract(wave, mel)
                    i += 1
        np.savez(
            folder / f"{split}_index.npz",
            clip_ids=[r[0] for r in rows],
            folds=[r[1] for r in rows],
            labels=[r[2] for r in rows],
        )
        arrays[split] = x
    # Chunk both reductions to bound peak memory on Colab.
    train = arrays["train"][..., 0]
    n = train.shape[0] * frames
    mean = (
        sum(train[i : i + 64].sum(axis=(0, 1), dtype=np.float64) for i in range(0, len(train), 64))
        / n
    )
    var = (
        sum(np.square(train[i : i + 64] - mean).sum(axis=(0, 1)) for i in range(0, len(train), 64))
        / n
    )
    mean, std = mean.astype("float32"), np.sqrt(var).astype("float32")
    for x in arrays.values():
        for i in range(0, len(x), 64):
            x[i : i + 64, ..., 0] = (x[i : i + 64, ..., 0] - mean) / (std + spec["epsilon"])
        x.flush()
    manifest = dict(
        frontend=spec,
        dataset_sha256=source_hash,
        mean=mean.tolist(),
        std=std.tolist(),
        files={p.name: sha(p) for p in folder.iterdir()},
    )
    manifest.update(manifest_metadata(manifest))
    (folder / "manifest.json").write_text(json.dumps(manifest, allow_nan=False))


def manifest_metadata(manifest):
    core = {k: manifest[k] for k in ("frontend", "dataset_sha256", "mean", "std", "files")}
    return dict(
        cache_fingerprint=digest(core),
        feature_layout="NHWC",
        normalization_formula="(log_mel - mean) / (std + epsilon)",
        epsilon=manifest["frontend"]["epsilon"],
        std_clipping=None,
        statistics_split="train",
    )


def load(folder, spec, source_hash, records):
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["frontend"] != spec or manifest["dataset_sha256"] != source_hash:
        raise ValueError("Cache provenance mismatch")
    for key in ("mean", "std"):
        v = np.asarray(manifest[key])
        if (
            v.shape != (spec["mel_bins"],)
            or not np.isfinite(v).all()
            or (key == "std" and (v < 0).any())
        ):
            raise ValueError("Invalid normalization stats")
    metadata = manifest_metadata(manifest)
    if any(manifest.get(k, "missing") != v for k, v in metadata.items()):
        raise ValueError("Cache manifest requires updated hardware metadata")
    data = {"fingerprint": metadata["cache_fingerprint"], "manifest": manifest}
    for split in FOLDS:
        rows = members(records, split)
        for file in (f"{split}.npy", f"{split}_index.npz"):
            if sha(folder / file) != manifest["files"][file]:
                raise ValueError(f"Cache checksum mismatch: {folder / file}")
        x = np.load(folder / f"{split}.npy", mmap_mode="r")
        with np.load(folder / f"{split}_index.npz", allow_pickle=False) as idx:
            if list(zip(idx["clip_ids"], idx["folds"], idx["labels"])) != rows:
                raise ValueError(
                    f"Incorrect {split} labels, clip identities or fold/crop membership"
                )
            y = idx["labels"].astype("int32")
        if x.shape != (len(rows), spec["frames"], spec["mel_bins"], 1) or x.dtype != np.float32:
            raise ValueError(f"Incorrect {split} features")
        data[split] = (x, y)
    return data


def datasets(cfg):
    env = cfg["environment"]
    colab = env["host"] == "colab"
    root = Path(env["dataset_drive_path"]) if colab else ROOT / env["local_dataset_path"]
    records = inventory(root)
    source_hash = digest(records)
    store = (Path(env["output_root"]) if colab else ROOT / "communications") / ".feature-cache"
    store.mkdir(parents=True, exist_ok=True)
    result = {}
    for mel in cfg["search"]["mel_bins"]:
        spec = frontend(mel)
        name = f"v1_1s_{mel}_{digest([spec, source_hash])}"
        revision = 0
        while True:
            candidate = name if revision == 0 else f"{name}-repair-{revision}"
            folder = store / candidate
            local = COLAB_CACHE / candidate if colab else folder
            local.parent.mkdir(parents=True, exist_ok=True)
            newly_built = not folder.exists()
            if newly_built:
                # Writable memory maps stay on local disk even when Drive is mounted via FUSE.
                with tempfile.TemporaryDirectory(dir=local.parent) as staging:
                    staged = Path(staging) / candidate
                    staged.mkdir()
                    build(staged, root, records, spec, source_hash)
                    if colab:
                        with tempfile.TemporaryDirectory(dir=store) as upload:
                            copied = Path(upload) / candidate
                            shutil.copytree(staged, copied)
                            copied.rename(folder)
                    if not local.exists():
                        staged.rename(local)
            try:
                if colab and not local.exists():
                    local.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.TemporaryDirectory(dir=local.parent) as staging:
                        copied = Path(staging) / candidate
                        shutil.copytree(folder, copied)
                        copied.rename(local)
                result[mel] = load(local, spec, source_hash, records)
                break
            except (ValueError, KeyError, EOFError, FileNotFoundError, BadZipFile) as exc:
                if newly_built:
                    raise
                print(f"Rejected immutable cache {local}: {exc}", flush=True)
                revision += 1
        print(
            f"Verified {mel}-mel manifest {(folder / 'manifest.json').resolve()}, train shape {result[mel]['train'][0].shape}",
            flush=True,
        )
    return result
