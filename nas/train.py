"""Epoch-boundary cancellation and completed-result cache."""

import hashlib
import io
import json
import math
import time
import zipfile

import tensorflow as tf

from .config import digest
from .model import export, metrics
from .protocol import Conflict, atomic, feasible


def cache_read(path, key, test):
    try:
        with zipfile.ZipFile(path) as cache:
            model = cache.read("trained.tflite")
            entry = json.loads(cache.read("metrics.json"))
        values = entry["metrics"]
        names = {"macro_f1", "val_accuracy", "val_accuracy_fp32"}
        if test:
            names.update(("test_accuracy", "test_macro_f1"))
        if (
            entry["key"] != key
            or entry["model_sha256"] != hashlib.sha256(model).hexdigest()
            or set(values) != names
            or not all(math.isfinite(v) and 0 <= v <= 1 for v in values.values())
        ):
            raise ValueError("Invalid cache contents")
        return model, values
    except (OSError, KeyError, TypeError, ValueError, zipfile.BadZipFile) as exc:
        print(f"Training cache miss: {exc}", flush=True)
        return None


def train(
    model,
    data,
    samples,
    cfg,
    initial,
    trained_path,
    cache_dir,
    observed,
    training_ended,
    record_training,
):
    e, t = cfg["environment"], cfg["training"]
    completed = dict(
        training_status="completed", skipped=0, epochs=0, training_time_s=0, training_cache_hit=0
    )
    key = digest(
        [
            "dense-per-tensor-v1",
            data["calibration_sha256"],
            initial["architecture_id"],
            data["fingerprint"],
            t,
            cfg["quantization"],
        ]
    )
    path = cache_dir / f"{key}.zip"
    status = dict(completed)

    def cancel():
        row = observed()
        return (
            e["skip_training"] and row["measurement_status"] != "pending" and not feasible(row, cfg)
        )

    if cancel():
        return dict(status, skipped=1, training_status="skipped"), time.monotonic()
    if e["training_cache"] and path.exists():
        cached = cache_read(path, key, t["test_every_trial"])
        if cached:
            content, values = cached
            atomic(trained_path, content)
            return dict(status, training_cache_hit=1, **values), time.monotonic()

    def batch(split):
        x, y = data[split]
        base = data.setdefault("tf_datasets", {})
        if split not in base:
            base[split] = tf.data.Dataset.from_tensor_slices((x, y))
        ds = base[split]
        if split == "train":
            ds = ds.shuffle(len(y), seed=t["training_seed"])
        return ds.batch(t["batch_size"]).prefetch(tf.data.AUTOTUNE)

    started = ended = None
    try:
        model.compile(
            optimizer=tf.keras.optimizers.Adam(t["learning_rate"]),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        class Boundary(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                status["epochs"] = epoch + 1
                if cancel():
                    self.model.stop_training = True
                    status.update(skipped=1, training_status="canceled")
                print(
                    f"epoch {epoch + 1} loss={logs['loss']:.4f} val_accuracy={logs['val_accuracy']:.4f} "
                    f"elapsed={time.monotonic() - started:.2f}s",
                    flush=True,
                )

        early = tf.keras.callbacks.EarlyStopping(
            monitor=t["monitor"], patience=t["patience"], restore_best_weights=True
        )
        train_ds, val_ds = batch("train"), batch("val")
        started = time.monotonic()
        try:
            model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=t["epochs"],
                callbacks=[Boundary(), early],
                verbose=0,
            )
        finally:
            ended = time.monotonic()
            status["training_time_s"] = ended - started
            record_training(status["training_time_s"])
        if status["skipped"]:
            print("Training canceled by hardware")
            return status, ended
        training_ended(ended)
        # TF 2.15 also needs restoration when max_epochs wins over patience.
        if early.best_weights is None:
            raise ValueError("No finite validation checkpoint")
        model.set_weights(early.best_weights)
        print("Stopped on validation patience" if early.stopped_epoch else "Reached epoch budget")
        val_fp = float(model.evaluate(val_ds, verbose=0, return_dict=True)["accuracy"])
        content, runner = export(model, samples)
        val_acc, f1 = metrics(runner, data["val"])
        values = dict(val_accuracy_fp32=val_fp, val_accuracy=val_acc, macro_f1=f1)
        if t["test_every_trial"]:
            values["test_accuracy"], values["test_macro_f1"] = metrics(runner, data["test"])
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in values.values()):
            raise ValueError("Non-finite training metrics")
        atomic(trained_path, content)
        print(f"Exported {trained_path.name}", flush=True)
        if e["training_cache"]:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as cache:
                cache.writestr("trained.tflite", content)
                cache.writestr(
                    "metrics.json",
                    json.dumps(
                        dict(
                            key=key,
                            metrics=values,
                            epochs=status["epochs"],
                            training_time_s=status["training_time_s"],
                            model_sha256=hashlib.sha256(content).hexdigest(),
                        )
                    ),
                )
            cache_dir.mkdir(exist_ok=True)
            atomic(path, buf.getvalue())
        return dict(status, **values), ended
    except Conflict:
        raise
    except Exception as exc:
        ended = ended or time.monotonic()
        if started is not None:
            status["training_time_s"] = ended - started
        return dict(
            status, training_status="error", training_failure_reason=f"{type(exc).__name__}: {exc}"
        ), ended
