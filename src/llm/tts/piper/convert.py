#!/usr/bin/env python3
"""Pack a Piper VITS voice (ONNX and its .onnx.json) as GGUF for micro-root."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from gguf import GGUFWriter
from onnx import numpy_helper

# SHA-256 of the ONNX files this converter was checked against.
VOICES = {
    "0a85e2cf8ccfc6f7a4466ca2fb74f72a51df7c60a6ef0eb24a2a02a7063ec05f": "en_US-nikki-cain-medium",
    "3dc5cad033a7fec5bd9b17d8a55e70715c813516facdd96ab506e1f4a1025577": "en_US-nikki-cain-medium",
    "4f8f25e20e0b83cf36dddff2ac5062c4c8c9543b5626bdfdbf1c282e30f94dbe": "en_US-nikki-cain-medium",
    "7b27bb12901a55f565fb0d7867f81bbbb00729b5e865eab513ef95ab88427c5d": "en_US-nikki-cain-medium",
    "4ced46a312c4d37071d1ef7ce97895ac93c07473707d9fb0da15c28d062a7f3d": "en_US-nikki-cain-medium",
    "be3164a179ed399fa7255cea384a6ec8779c81914736edfdb3eb2d9836116302": "en_US-nikki-cain-medium",
    "794aad432139e39caef3180ac3738a802e049b34638a48e827bfe29fd5b3b595": "en_US-nikki-cain-medium",
    "d2c9224e122321aac3c33343957fff4d0f465226cb74c66b0f520ca3f8c0dd07": "es_ES-davefx-medium",
    "6ca4b9bc22b3fa19792c212822186fa0f34cb73c1bdced6be83e4038aa946e10": "es_MX-ald-medium",
    "5cd711846720e261c2a176f6924c198a7424d0a75dd4b0a5357a5fb9cb739285": "fr_FR-gilles-low",
    "0ed223f78466917f2bae05ee90096ce69ab1fdeb251f55590d0e7422d234e162": "fr_FR-mls_1840-medium",
    "b1d946fd68d0347155fa59bce0a018924abbef3c1561181db45ca463d83963ef": "fr_FR-siwis-medium",
    "7462fbdf03727fb4c0c161286ad538fe6436b7e4b1c3059ef52930032475955f": "it_IT-serena-high",
    "f9b8658aa8c01f8280aa88488f6e7643a639b6225a81514c40440a01f6364a20": "it_IT-paola-medium",
    "6f52a751e2349abe7a76735eb09dc1875298c77ea2342ffd2fef79ff81b87f22": "en_US-ljspeech-medium",
}
MODULES = ("enc_p.", "dp.", "flow.", "dec.")
# The ONNX export folds exp(-logs) of the duration predictor's affine flow.
FOLDED = {
    "/dp/flows.0/Exp_output_0": "dp.flows.0.inverse_scale",
    "onnx::Mul_7227": "dp.flows.0.inverse_scale",  # MLS Medium
}


def module_path(node):
    """'/flow/flows.6/enc/in_layers.0/Conv' -> 'flow.flows.6.enc.in_layers.0'."""
    parts = node.name.strip("/").split("/")
    return ".".join(parts[:-1])


def tensor_names(graph):
    """Map initializer names to module names; the export leaves weight-norm folds anonymous."""
    names = {}
    for node in graph.node:
        if node.op_type in ("Conv", "ConvTranspose"):
            prefix = module_path(node)
            # The MLS export keeps module names on biases after renaming nodes.
            if not prefix and len(node.input) > 2 and node.input[2].endswith(".bias"):
                prefix = node.input[2].removesuffix(".bias")
            if not prefix:
                continue
            for index, suffix in ((1, "weight"), (2, "bias")):
                if index < len(node.input) and node.input[index]:
                    names[node.input[index]] = f"{prefix}.{suffix}"
        elif node.op_type == "Gather" and node.name == "/enc_p/emb/Gather":
            names[node.input[0]] = "enc_p.emb.weight"
    return names


def fold_mls_speaker(weights, speaker):
    """Fold the fixed speaker's 1x1 projections into existing convolution biases."""
    for projection, target in (("dp.cond", "dp.pre"), ("dec.cond", "dec.conv_pre")):
        weights[target + ".bias"] = weights[target + ".bias"] + (
            weights.pop(projection + ".weight")[:, :, 0] @ speaker
            + weights.pop(projection + ".bias")
        )
    for index in (0, 2, 4, 6):
        prefix = f"flow.flows.{index}.enc"
        projection = f"{prefix}.cond_layer"
        condition = weights.pop(projection + ".weight")[:, :, 0] @ speaker
        condition += weights.pop(projection + ".bias")
        for layer, bias in enumerate(np.split(condition, 4)):
            name = f"{prefix}.in_layers.{layer}.bias"
            weights[name] = weights[name] + bias


def prepare(name, array, depthwise):
    """Lay a tensor out the way the engine reads it; large weights as F16."""
    if name in depthwise:
        # Depthwise convolution [channels, 1, kernel] -> [channels, kernel].
        return array[:, 0, :].astype(np.float32)
    if array.ndim == 3 and name.endswith(".weight"):
        # Convolution [output, input, kernel] -> [output, kernel, input].
        return np.ascontiguousarray(array.transpose(0, 2, 1).astype(np.float16))
    if array.ndim == 3:
        # Relative position embeddings [1, 2 * window + 1, channels].
        array = array[0]
    elif array.ndim == 2 and array.shape[1] == 1:
        array = array[:, 0]
    return np.ascontiguousarray(array.astype(np.float32))


def upsampling_phases(prefix, weight, bias):
    """A transposed convolution with stride s and kernel 2s as s two-tap
    convolutions, one per output phase r: output row q * s + r is row q (or
    q + 1 when r + s / 2 >= s) of phase r's convolution with padding 1.

    Input row i reaches output row i * s + k - s / 2 through tap k, so phase r
    takes taps c + s and c (c = r + s / 2 < s) from input rows q - 1 and q, or
    taps c and c - s (c >= s) from rows q and q + 1.
    """
    _, _, kernel = weight.shape
    stride = kernel // 2
    if kernel != 2 * stride or stride % 2:
        raise ValueError(f"{prefix}: expected a kernel of twice an even stride")
    for r in range(stride):
        c = r + stride // 2
        taps = (c + stride, c) if c < stride else (c, c - stride)
        # [input, output] per tap -> [output, tap, input].
        phase = np.stack([weight[:, :, k].T for k in taps], axis=1)
        yield f"{prefix}.phase.{r}.weight", np.ascontiguousarray(phase.astype(np.float16))
        yield f"{prefix}.phase.{r}.bias", bias.astype(np.float32)


def phoneme_map(config):
    """'<id>\\t<symbol>' lines; multi-symbol entries only for the voice's vowel clusters."""
    clusters = {"".join(cluster) for cluster in config.get("vowel_clusters", [])}
    lines = []
    for symbol, ids in config["phoneme_id_map"].items():
        if len(ids) != 1 or not 0 <= ids[0] < config["num_symbols"] or "\n" in symbol:
            raise ValueError(f"unsupported phoneme id map entry {symbol!r}")
        if len(symbol) > 1 and symbol not in clusters:
            continue
        lines.append(f"{ids[0]}\t{symbol}")
    return "\n".join(lines)


def convert(model_path, output):
    with model_path.open("rb") as source:
        voice = VOICES.get(hashlib.file_digest(source, "sha256").hexdigest())
    if voice is None:
        raise ValueError("ONNX SHA-256 does not match a known Piper voice")
    config = json.loads(Path(f"{model_path}.json").read_text(encoding="utf-8"))
    mls = voice == "fr_FR-mls_1840-medium"
    expected_speakers = 125 if mls else 1
    if config.get("num_speakers", 1) != expected_speakers or config.get("phoneme_type", "espeak") != "espeak":
        raise ValueError(f"expected an eSpeak voice with {expected_speakers} speaker(s)")
    if mls and config["speaker_id_map"]["1840"] != 0:
        raise ValueError("expected MLS speaker 1840 at index 0")
    graph = onnx.load(model_path).graph
    names = tensor_names(graph)
    depthwise = {
        names.get(node.input[1], node.input[1]) for node in graph.node
        if node.op_type == "Conv" and any(a.name == "group" and a.i > 1 for a in node.attribute)
    }
    weights = {}
    speaker = None
    for initializer in graph.initializer:
        if mls and initializer.name == "emb_g.weight":
            speaker = numpy_helper.to_array(initializer)[0]
        name = FOLDED.get(initializer.name) or names.get(initializer.name, initializer.name)
        if not name.startswith(MODULES):
            continue
        array = numpy_helper.to_array(initializer)
        if array.dtype != np.float32:
            raise ValueError(f"{name}: expected float32")
        weights[name] = array
    if mls:
        if speaker is None:
            raise ValueError("missing MLS speaker embedding")
        fold_mls_speaker(weights, speaker)
    tensors = {name: prepare(name, array, depthwise) for name, array in weights.items()}
    # Some exports leave the affine flow's Exp in the graph. Evaluate it
    # here so inference receives the same inverse scale in both cases.
    if "dp.flows.0.inverse_scale" not in tensors:
        initializers = {initializer.name: initializer for initializer in graph.initializer}
        for node in graph.node:
            if node.op_type == "Exp" and list(node.output) == ["/dp/flows.0/Exp_output_0"]:
                exponent = numpy_helper.to_array(initializers[node.input[0]])
                if exponent.dtype != np.float32 or exponent.size != 2:
                    raise ValueError("expected two float32 affine-flow exponents")
                tensors["dp.flows.0.inverse_scale"] = np.exp(exponent).reshape(2)
                break
        else:
            raise ValueError("missing duration predictor inverse scale")
    for prefix in sorted({name.rsplit(".", 1)[0] for name in tensors if name.startswith("dec.ups.")}):
        weight = weights[prefix + ".weight"]
        bias = tensors.pop(prefix + ".bias")
        del tensors[prefix + ".weight"]
        tensors.update(upsampling_phases(prefix, weight, bias))
    if len(tensors) < 300:
        raise ValueError(f"only {len(tensors)} weights found")
    inference = config["inference"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / output.name
        writer = GGUFWriter(staged, arch="piper")
        try:
            writer.add_string("piper.version", "2")
            writer.add_string("general.name", voice)
            writer.add_string("piper.espeak-voice", config["espeak"]["voice"])
            writer.add_string("piper.sample-rate", str(config["audio"]["sample_rate"]))
            writer.add_string("piper.noise-scale", str(inference["noise_scale"]))
            writer.add_string("piper.length-scale", str(inference["length_scale"]))
            writer.add_string("piper.noise-w", str(inference["noise_w"]))
            writer.add_string("piper.phonemes", phoneme_map(config))
            for name in sorted(tensors):
                writer.add_tensor(name, tensors[name])
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()
        staged.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="the voice's .onnx file, with its .onnx.json beside it")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        convert(args.model, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Conversion failed: {error}\n")


if __name__ == "__main__":
    main()
