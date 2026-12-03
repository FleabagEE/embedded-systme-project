# Copyright (c) 2026 UCLA Networked & Embedded Systems Laboratory
# SPDX-License-Identifier: BSD-3-Clause
"""CREST fixed-fold crops and per-bin train normalization, with configurable crop length."""

import csv
import hashlib
import time
import json
import shutil
import tempfile
from pathlib import Path
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED

import librosa
import numpy as np
import soundfile as sf

from .audio import FFT_SIZE, HOP, SAMPLE_RATE, frame_count, window_samples
from .progress import event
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
COLAB_CACHE = Path("/content/feature-cache")
FOLDS = {"train": list(range(1, 9)), "val": [9], "test": [10]}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def frontend(mel, L_s=1):
    samples = window_samples(L_s)
    spec = dict(
        schema=1,
        L_s=1 if samples == SAMPLE_RATE else samples / SAMPLE_RATE,
        mel_bins=mel,
        sample_rate_hz=SAMPLE_RATE,
        window="hann",
        win_length=400,
        hop_length=HOP,
        n_fft=FFT_SIZE,
        center=True,
        pad_mode="constant",
        frames=frame_count(samples),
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
    )
    # Preserve the canonical v1 one-second frontend and all existing fingerprints.
    if samples != SAMPLE_RATE:
        spec["audio_samples"] = samples
    return spec


def dataset_root(path):
    path = Path(path).expanduser().resolve()
    for root in (path, path.parent, path / "UrbanSound8K", path / "urbansound8k"):
        if (root / "metadata/UrbanSound8K.csv").is_file() and (root / "audio").is_dir():
            return root
    raise FileNotFoundError(f"Cannot locate UrbanSound8K metadata and audio under {path}")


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
            info = sf.info(path)
            if min(info.frames, info.samplerate, info.channels) < 1:
                raise ValueError(f"Invalid audio header: {path}")
            records.append((name, fold, label, sha(path)))
    if len({r[0] for r in records}) != len(records) or {r[1] for r in records} != set(range(1, 11)):
        raise ValueError("Expected unique clips and all ten UrbanSound8K folds")
    return sorted(records)


def crops(path, clip_id, train, samples=SAMPLE_RATE):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    wave = librosa.resample(
        audio.mean(axis=1), orig_sr=sr, target_sr=SAMPLE_RATE, res_type="soxr_hq"
    )
    room = max(0, len(wave) - samples)
    if train:
        clip_hash = int.from_bytes(hashlib.sha256(clip_id.encode()).digest()[:8], "little")
        rng = np.random.default_rng((1337 + clip_hash) % (2**63 - 1))
        starts = rng.integers(0, room + 1, size=3)
    else:
        starts = [room // 2]
    missing = max(0, samples - len(wave))
    wave = np.pad(wave, (missing // 2, missing - missing // 2))
    for start in starts:
        yield wave[start : start + samples]


def extract(wave, mel):
    power = librosa.feature.melspectrogram(
        y=wave,
        sr=SAMPLE_RATE,
        n_fft=FFT_SIZE,
        hop_length=HOP,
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
    samples = window_samples(spec["L_s"])
    arrays = {}
    for split in FOLDS:
        rows = members(records, split)
        x = np.lib.format.open_memmap(
            folder / f"{split}.npy", mode="w+", dtype="float32", shape=(len(rows), frames, mel, 1)
        )
        i = 0
        for name, fold, _, _ in records:
            if fold in FOLDS[split]:
                for wave in crops(
                    root / "audio" / f"fold{fold}" / name, name, split == "train", samples
                ):
                    feature = extract(wave, mel)
                    if feature.shape != (frames, mel):
                        raise ValueError(
                            f"Extracted {feature.shape}; expected {(frames, mel)} for {samples} samples"
                        )
                    x[i, :, :, 0] = feature
                    i += 1
                    if i % 1000 == 0 or i == len(rows):
                        event(f"{split}: {i}/{len(rows)} feature rows")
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
    (folder / "inventory.json").write_text(json.dumps(records))
    manifest = dict(
        frontend=spec,
        audio_samples=samples,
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
        cache_fingerprint=digest([manifest["frontend"], manifest["dataset_sha256"]]),
        content_sha256=digest(core),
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
    samples = window_samples(spec["L_s"])
    if manifest.get("audio_samples", samples) != samples or spec["frames"] != frame_count(samples):
        raise ValueError("Cache audio sample/frame count disagrees with frontend")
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
            if (
                any(idx[k].shape != (len(rows),) for k in ("clip_ids", "folds", "labels"))
                or idx["clip_ids"].dtype.kind != "U"
                or any(idx[k].dtype.kind not in "iu" for k in ("folds", "labels"))
                or list(zip(idx["clip_ids"], idx["folds"], idx["labels"])) != rows
            ):
                raise ValueError(
                    f"Incorrect {split} labels, clip identities or fold/crop membership"
                )
            y = idx["labels"].astype("int32")
        if x.shape != (len(rows), spec["frames"], spec["mel_bins"], 1) or x.dtype != np.float32:
            raise ValueError(f"Incorrect {split} features")
        data[split] = (x, y)
    return data


def representative(data, count):
    x, y = data["train"]
    # Round-robin over classes and use one variant per clip for calibration.
    if len(y) < count:
        raise ValueError(f"Calibration requires {count} distinct training rows, found {len(y)}")
    indices = []
    for variant in range(3):
        groups = [np.flatnonzero(y[variant::3] == label) * 3 + variant for label in range(10)]
        indices.extend(g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g))
        if len(indices) >= count:
            break
    return x[indices[:count]]


CACHE_FILES = {"manifest.json", "inventory.json"} | {
    split + suffix for split in FOLDS for suffix in (".npy", "_index.npz")
}


def read_cache(folder, spec, expected_source=None):
    records = json.loads((folder / "inventory.json").read_text())
    source = digest(records)
    if expected_source and source != expected_source:
        raise ValueError("different dataset identity")
    if (
        not records
        or any(not isinstance(r, list) or len(r) != 4 for r in records)
        or len({r[0] for r in records}) != len(records)
        or {r[1] for r in records} != set(range(1, 11))
        or any(not 0 <= r[2] < len(CLASS_NAMES) for r in records)
    ):
        raise ValueError("invalid cached UrbanSound8K inventory")
    data = load(folder, spec, source, records)
    if sha(folder / "inventory.json") != data["manifest"]["files"]["inventory.json"]:
        raise ValueError("inventory checksum mismatch")
    data["folder"] = folder
    data["calibration"] = representative(data, 200)
    return data


def cache_prefix(spec):
    samples = window_samples(spec["L_s"])
    tag = "1s" if samples == SAMPLE_RATE else f"{samples}samples"
    return f"v1_{tag}_{spec['mel_bins']}_"


def package_cache(folder, output):
    folder, output = Path(folder).resolve(), Path(output).resolve()
    manifest = json.loads((folder / "manifest.json").read_text())
    spec = frontend(manifest["frontend"]["mel_bins"], manifest["frontend"]["L_s"])
    read_cache(folder, spec)
    output.mkdir(parents=True, exist_ok=True)
    name = f"{cache_prefix(spec)}{manifest['cache_fingerprint']}.zip"
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        path = Path(tmp) / name
        with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=1) as archive:
            for file in sorted(CACHE_FILES):
                archive.write(folder / file, file)
        path.replace(output / name)
    print(
        f"Portable archive: {output / name} ({(output / name).stat().st_size:,} bytes)", flush=True
    )
    return output / name


def stage_cache(source, target, spec, identity):
    # Publish only a complete validated local copy. Preserve damaged session copies.
    index = 0
    while target.exists():
        try:
            return read_cache(target, spec, identity)
        except CACHE_ERRORS as exc:
            event(f"Rejected {target}: {exc}")
            index += 1
            target = target.parent / f"{source.stem}-restaged-{index}"
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "cache"
        if source.is_dir():
            shutil.copytree(source, stage)
        else:
            stage.mkdir()
            archive_path = Path(tmp) / "transfer.zip"
            shutil.copyfile(source, archive_path)
            with ZipFile(archive_path) as archive:
                if sorted(archive.namelist()) != sorted(CACHE_FILES):
                    raise ValueError("archive has unexpected or missing cache files")
                archive.extractall(stage)
        read_cache(stage, spec, identity)
        stage.rename(target)
    return read_cache(target, spec, identity)


CACHE_ERRORS = (
    ValueError,
    KeyError,
    IndexError,
    TypeError,
    EOFError,
    FileNotFoundError,
    BadZipFile,
)


def datasets(cfg):
    env = cfg["environment"]
    colab = env["host"] == "colab"
    default_store = (
        Path(env["output_root"]).parent / "FeatureCache"
        if colab
        else ROOT / "communications/.feature-cache"
    )
    store = Path(env.get("feature_cache_dir") or default_store).expanduser().resolve()
    local = Path(env.get("local_cache_dir") or COLAB_CACHE) if colab else store
    store.mkdir(parents=True, exist_ok=True)
    local.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    records = root = None
    if not colab:
        root = dataset_root(ROOT / env["local_dataset_path"])
        event(f"Checking metadata, audio headers and hashes at {root}")
        records = inventory(root)
        event(f"Validated {len(records)} clips at {root}")
    identity = digest(records) if records else None
    result = {}
    with tempfile.TemporaryDirectory(dir=local) as scratch:
        for mel in cfg["search"]["mel_bins"]:
            spec = frontend(mel, cfg["application"]["L_s"])
            prefix = cache_prefix(spec)
            candidates = sorted(
                store.glob(prefix + (digest([spec, identity]) if identity else "") + "*")
            )
            data = None
            for source in candidates:
                if not source.is_dir() and source.suffix != ".zip":
                    continue
                try:
                    found = (
                        stage_cache(source, local / source.stem, spec, identity)
                        if colab or source.is_file()
                        else read_cache(source, spec, identity)
                    )
                except CACHE_ERRORS as exc:
                    event(f"Cannot reuse {source}: {exc}")
                    continue
                if data and found["fingerprint"] != data["fingerprint"]:
                    raise ValueError(
                        f"Multiple compatible datasets in {store}; select a single-dataset cache directory"
                    )
                data = found
                if identity:
                    break
            cache_hit = data is not None
            if data is None:
                event(f"No validated {mel}-mel cache in {store}. Preparing locally.")
                if root is None:
                    raw = Path(scratch) / "raw"
                    raw_path = Path(env["dataset_drive_path"])
                    archive_path = (
                        Path(env["raw_archive"])
                        if env.get("raw_archive")
                        else raw_path.with_suffix(".zip")
                    )
                    if archive_path.is_file():
                        event(f"Staging raw archive {archive_path}")
                        local_archive = Path(scratch) / "audio.zip"
                        shutil.copyfile(archive_path, local_archive)
                        with ZipFile(local_archive) as archive:
                            archive.extractall(raw)
                        root = dataset_root(raw)
                    else:
                        src = dataset_root(env["dataset_drive_path"])
                        shutil.copytree(src / "metadata", raw / "metadata")
                        shutil.copytree(src / "audio", raw / "audio")
                        root = raw
                    records = inventory(root)
                    if identity and digest(records) != identity:
                        raise ValueError("Raw dataset differs from selected feature cache")
                    identity = digest(records)
                name = prefix + digest([spec, identity])
                folder = store / name
                revision = 0
                while folder.exists() or (local / folder.name).exists():
                    revision += 1
                    folder = store / f"{name}-repair-{revision}"
                staged = Path(scratch) / folder.name
                staged.mkdir()
                build(staged, root, records, spec, identity)
                read_cache(staged, spec, identity)
                if local != store:
                    with tempfile.TemporaryDirectory(dir=store) as tmp:
                        copy = Path(tmp) / "cache"
                        shutil.copytree(staged, copy)
                        copy.rename(folder)
                staged.rename(local / folder.name)
                data = read_cache(local / folder.name, spec, identity)
            identity = data["manifest"]["dataset_sha256"]
            data["cache_hit"] = cache_hit
            result[mel] = data
            folder = data["folder"]
            size = sum((folder / name).stat().st_size for name in CACHE_FILES)
            event(
                f"Cache ready: {folder.resolve() / 'manifest.json'} ({size:,} bytes, {time.monotonic() - started:.1f}s); persistent directory: {store}"
            )
    return result
