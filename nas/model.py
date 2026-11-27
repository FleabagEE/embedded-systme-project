"""The three-stage search graph and fixed batch-one integer artifact inspection."""

import math

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers as L

from quantization.validate_int8 import TFLiteRunner


def build(shape, stages, seed):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    inputs = L.Input(shape=shape)
    x = inputs

    def unit(x, conv, activate=True):
        x = L.BatchNormalization(momentum=0.99, epsilon=0.001)(conv(x))
        return L.ReLU()(x) if activate else x

    def conv(x, width, kernel, activate=True):
        return unit(x, L.Conv2D(width, kernel, padding="same", use_bias=False), activate)

    def dw(x, kernel):
        return unit(x, L.DepthwiseConv2D(kernel, padding="same", use_bias=False))

    for i, stage in enumerate(stages):
        width, kernel, kind = stage["width"], stage["kernel"], stage["conv"]
        for _ in range(stage["blocks"]):
            if kind == "SC":
                x = conv(x, width, kernel)
            elif kind == "DW":
                x = conv(dw(x, kernel), width, 1)
            else:
                residual = x
                x = conv(x, x.shape[-1] * int(kind[-1]), 1)
                x = conv(dw(x, kernel), width, 1, activate=False)
                if residual.shape == x.shape:
                    x = L.Add()([residual, x])
        if i < 2:
            x = L.MaxPool2D(2)(x)
    return tf.keras.Model(inputs, L.Softmax()(L.Dense(10)(L.GlobalAveragePooling2D()(x))))


def macs(model):
    total = 0
    for layer in model.layers:
        if isinstance(layer, (L.DepthwiseConv2D, L.Conv2D)):
            _, h, w, cout = layer.output.shape
            channels = 1 if isinstance(layer, L.DepthwiseConv2D) else layer.input.shape[-1]
            total += h * w * cout * channels * math.prod(layer.kernel_size)
        elif isinstance(layer, L.Dense):
            total += layer.input.shape[-1] * layer.units
    return int(total)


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


def export(model, samples):
    # Keep the training graph flexible; export the same weights at fixed batch one.
    fixed = tf.keras.models.clone_model(
        model, input_tensors=L.Input(batch_shape=(1, *samples.shape[1:]))
    )
    fixed.set_weights(model.get_weights())
    converter = tf.lite.TFLiteConverter.from_keras_model(fixed)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: ([sample[None]] for sample in samples)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = converter.inference_output_type = tf.int8
    flag = "_experimental_disable_per_channel_quantization_for_dense_layers"
    supported = hasattr(converter, flag)
    if supported:
        converter._experimental_disable_per_channel_quantization_for_dense_layers = True
    content = converter.convert()
    runner = TFLiteRunner(model_content=content, require_int8=True)
    runner.dense_flag_supported = supported
    runner.dense_weights = dense_quantization(runner)
    info = runner.metadata()
    if info["input"]["shape"] != [1, *samples.shape[1:]] or info["output"]["shape"] != [1, 10]:
        raise ValueError("TFLite shape mismatch")
    if not all(np.isfinite(info[k]["scale"]) and info[k]["scale"] > 0 for k in ("input", "output")):
        raise ValueError("Invalid quantization")
    allowed = {
        "CONV_2D",
        "DEPTHWISE_CONV_2D",
        "FULLY_CONNECTED",
        "ADD",
        "MEAN",
        "MAX_POOL_2D",
        "SOFTMAX",
        "RESHAPE",
        "RELU",
        "QUANTIZE",
        "DELEGATE",
    }
    if set(info["operators"]) - allowed:
        raise ValueError(f"Unexpected operators: {info['operators']}")
    runner(samples[:1])
    return content, runner


def dense_quantization(runner):
    interpreter = runner.interpreter
    tensors = {t["index"]: t for t in interpreter.get_tensor_details()}
    weights = []
    for op in interpreter._get_ops_details():
        if op["op_name"] == "FULLY_CONNECTED":
            tensor = tensors[int(op["inputs"][1])]
            q = tensor["quantization_parameters"]
            scales, zeros = q["scales"].tolist(), q["zero_points"].tolist()
            if (
                tensor["dtype"] != np.int8
                or len(scales) != 1
                or zeros != [0]
                or not np.isfinite(scales[0])
                or scales[0] <= 0
            ):
                raise ValueError(
                    f"Incompatible FullyConnected weight quantization: {scales}, {zeros}"
                )
            weights.append(
                dict(
                    scales=scales,
                    zero_points=zeros,
                    quantized_dimension=int(q["quantized_dimension"]),
                )
            )
    if not weights:
        raise ValueError("Missing FullyConnected weights")
    return weights


def activation_peak(runner):
    interpreter = runner.interpreter
    ops = [op for op in interpreter._get_ops_details() if op["op_name"] != "DELEGATE"]
    sizes = {
        t["index"]: int(np.prod(t["shape"])) * np.dtype(t["dtype"]).itemsize
        for t in interpreter.get_tensor_details()
    }
    # Only the input and operator outputs are activations. Keep skip edges live
    # through the consuming ADD, including its output before releasing inputs.
    live = {runner.input["index"]}
    last = {int(t): i for i, op in enumerate(ops) for t in op["inputs"]}
    peak = 0
    for i, op in enumerate(ops):
        live.update(map(int, op["outputs"]))
        peak = max(peak, sum(sizes[t] for t in live))
        live = {t for t in live if last.get(t, -1) > i}
    return peak


def metrics(runner, split):
    x, y = split
    pred = np.argmax(runner(x), axis=1)
    cm = np.bincount(10 * y + pred, minlength=100).reshape(10, 10)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * cm.diagonal(), denom, out=np.zeros(10), where=denom > 0)
    return float(np.mean(pred == y)), float(f1.mean())
