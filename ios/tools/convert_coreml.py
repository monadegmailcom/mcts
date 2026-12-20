"""Converts a trained cube network (`checkpoints/<name>.safetensors`, the ResMlp tower of
`src/nn.rs`) into a Core ML model for the iOS solver.

    uv venv -p 3.13 .venv && uv pip install coremltools numpy
    .venv/bin/python ios/tools/convert_coreml.py checkpoints/rubiks_best_t2.safetensors \
        ios/CubeSolver/CubeSolver/CubeNet3.mlpackage [--fixtures ios/generated/fixtures.json]

Input `x`: one-hot stickers, `[batch, 36 n²]` (324 for the 3x3x3); outputs `logits` `[batch, moves]`
(12 for the 3x3x3, 6 for the 2x2x2) and `value` `[batch, 1]`. The sizes come from the weights.
The batch is one of a few fixed sizes (the solver pads to the next one), so the model can run on the
Neural Engine; the solver loads one instance per size, as switching an instance's size costs ~25 ms. With `--fixtures`, the model's outputs are compared with the Rust network's.
"""
import argparse, json, struct

import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import get_new_symbol

BATCHES = [16, 32, 64, 128, 256, 384, 512]
COLORS = 6


def load_safetensors(path):
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
        data = f.read()
    tensors = {}
    for name, t in header.items():
        if name == "__metadata__":
            continue
        assert t["dtype"] == "F32", (name, t["dtype"])
        begin, end = t["data_offsets"]
        tensors[name] = np.frombuffer(data[begin:end], dtype=np.float32).reshape(t["shape"])
    return tensors


def build(w, inputs):
    blocks = sorted({int(k.split(".")[0][4:]) for k in w if k.startswith("res_")})
    linear = lambda x, n: mb.linear(x=x, weight=w[n + ".weight"], bias=w[n + ".bias"])
    norm = lambda x, n: mb.layer_norm(x=x, axes=[-1], gamma=w[n + ".weight"], beta=w[n + ".bias"], epsilon=1e-5)

    @mb.program(input_specs=[mb.TensorSpec(shape=(get_new_symbol(), inputs))], opset_version=ct.target.iOS17)
    def program(x):
        h = mb.relu(x=norm(linear(x, "input_fc"), "input_norm"))
        for b in blocks:
            r = mb.relu(x=norm(linear(h, f"res_{b}.fc1"), f"res_{b}.norm1"))
            r = norm(linear(r, f"res_{b}.fc2"), f"res_{b}.norm2")
            h = mb.relu(x=mb.add(x=h, y=r))
        logits = linear(mb.relu(x=linear(h, "policy_fc1")), "policy_fc2", )
        value = mb.tanh(x=linear(mb.relu(x=linear(h, "value_fc1")), "value_fc2"))
        return mb.identity(x=logits, name="logits"), mb.identity(x=value, name="value")

    return program


def one_hot(stickers, inputs):
    x = np.zeros(inputs, dtype=np.float32)
    x[np.arange(len(stickers)) * COLORS + np.asarray(stickers)] = 1.0
    return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights")
    p.add_argument("out")
    p.add_argument("--fixtures")
    p.add_argument("--precision", choices=["float16", "float32"], default="float16")
    a = p.parse_args()

    weights = load_safetensors(a.weights)
    inputs = weights["input_fc.weight"].shape[1]
    model = ct.convert(
        build(weights, inputs),
        convert_to="mlprogram",
        inputs=[ct.TensorType(name="x", shape=ct.EnumeratedShapes(shapes=[(b, inputs) for b in BATCHES], default=(256, inputs)))],
        compute_precision=ct.precision.FLOAT16 if a.precision == "float16" else ct.precision.FLOAT32,
        minimum_deployment_target=ct.target.iOS17,
    )
    size = round((inputs / COLORS / 6) ** 0.5)
    model.short_description = f"{size}x{size}x{size} cube network: move logits and value (γ^moves to solved) per cube"
    model.save(a.out)
    print("saved", a.out)

    if a.fixtures:
        cases = json.load(open(a.fixtures))["net"]
        x = np.zeros((BATCHES[1], inputs), dtype=np.float32)
        for i, c in enumerate(cases):
            x[i] = one_hot(c["stickers"], inputs)
        for units in [ct.ComputeUnit.CPU_ONLY, ct.ComputeUnit.ALL]:
            m = ct.models.MLModel(a.out, compute_units=units)
            out = m.predict({"x": x})
            logits, value = out["logits"][: len(cases)], out["value"][: len(cases), 0]
            want_l = np.array([c["logits"] for c in cases])
            want_v = np.array([c["value"] for c in cases])
            same_best = np.mean(np.argmax(logits, 1) == np.argmax(want_l, 1))
            print(f"{units.name}: logits max |Δ| {np.abs(logits - want_l).max():.4f} · value max |Δ| "
                  f"{np.abs(value - want_v).max():.5f} (values {want_v.min():.4f}..{want_v.max():.4f}) · same best move {same_best:.0%}")


if __name__ == "__main__":
    main()
