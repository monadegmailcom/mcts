"""Converts the cube network (`checkpoints/<name>.safetensors`, the brick network of `src/nn.rs`) into
a Core ML model of one cube size for the iOS solver.

    uv venv -p 3.13 .venv && uv pip install coremltools numpy
    .venv/bin/python ios/tools/convert_coreml.py checkpoints/chosen234_epoch012.safetensors \
        ios/generated/fixtures3.json ios/CubeSolver/CubeSolver/CubeNet3.mlpackage

The network's weights fit every cube size; what depends on the size is its geometry: which stickers
make a brick, where the bricks and layers sit, and which layer each move turns. The fixtures file
(`cube_fixtures`) holds that geometry as the Rust solver computes it, and everything that follows
from it alone is computed here once, so the model is plain layers:

- the bricks' colours and positions become one linear layer from the stickers,
- the weights of the brick mixtures and of the moves become constants: a turn's from its layer's
  position, and those of a sequence of turns that is a move from the positions of its turns'
  layers (`sequence_fc`), after the turns' in the order of the fixtures.

Input `x`: one-hot stickers, `[batch, 36 n²]`; outputs `logits` `[batch, moves]` and `value`
`[batch, 1]`. The batch is one of a few fixed sizes (the solver pads to the next one), so the model
can run on the Neural Engine; the solver loads one instance per size, as switching an instance's
size costs ~25 ms. The model's outputs are compared with the Rust network's in the fixtures.
"""
import argparse, json, struct

import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import get_new_symbol

BATCHES = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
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


def geometry(w, layout):
    """What the network computes from the cube's geometry alone (`Trunk::Brick` in `src/nn_tch.rs`).

    Returns the linear layer from the one-hot stickers to every brick's `brick_dim` numbers before
    their norm (weight `[bricks × brick_dim, inputs]` and bias), the mixtures' weights
    `[filters, bricks]` and the moves' weights `[moves, head_hidden]`, sequences included.
    """
    bricks = layout["bricks"]
    stickers = np.array(layout["stickers"]).reshape(bricks, 6)
    brick_position = np.array(layout["brick_position"], dtype=np.float32).reshape(bricks, -1)
    layer_position = np.array(layout["layer_position"], dtype=np.float32).reshape(-1, brick_position.shape[1])
    linear = lambda x, n: x @ w[n + ".weight"].T + w[n + ".bias"]
    relu = lambda x: np.maximum(x, 0)

    colors, dim = w["colors_fc.weight"], w["colors_fc.weight"].shape[0]
    blank = stickers.max()  # the sticker number of a side without one
    weight = np.zeros((bricks, dim, blank * COLORS), dtype=np.float32)
    for brick in range(bricks):
        for side, sticker in enumerate(stickers[brick]):
            if sticker != blank:
                weight[brick, :, sticker * COLORS:(sticker + 1) * COLORS] = colors[:, side * COLORS:(side + 1) * COLORS]
    bias = w["colors_fc.bias"] + linear(brick_position, "position_fc")
    filters = linear(relu(linear(brick_position, "filter_fc1")), "filter_fc2").T / np.sqrt(bricks)
    head = w["policy_fc1.weight"].shape[0]
    moves = linear(relu(linear(layer_position, "layer_fc1")), "layer_fc2").reshape(-1, head)[layout["moves"]]
    sequences = np.array(layout.get("sequence_position", []), dtype=np.float32)
    if sequences.size:
        sequences = sequences.reshape(-1, w["sequence_fc1.weight"].shape[1])
        moves = np.concatenate([moves, linear(relu(linear(sequences, "sequence_fc1")), "sequence_fc2")])
    return weight.reshape(bricks * dim, -1), bias.reshape(-1), filters.astype(np.float32), moves.astype(np.float32)


def build(w, layout):
    blocks = sorted({int(k.split(".")[0][4:]) for k in w if k.startswith("res_")})
    linear = lambda x, n: mb.linear(x=x, weight=w[n + ".weight"], bias=w[n + ".bias"])
    norm = lambda x, n: mb.layer_norm(x=x, axes=[-1], gamma=w[n + ".weight"], beta=w[n + ".bias"], epsilon=1e-5)
    weight, bias, filters, moves = geometry(w, layout)
    bricks, mixtures = layout["bricks"], filters.shape[0]

    @mb.program(input_specs=[mb.TensorSpec(shape=(get_new_symbol(), weight.shape[1]))], opset_version=ct.target.iOS17)
    def program(x):
        t = mb.reshape(x=mb.linear(x=x, weight=weight, bias=bias), shape=[-1, bricks, weight.shape[0] // bricks])
        t = mb.relu(x=norm(t, "brick_norm"))
        mixed = mb.reshape(x=mb.matmul(x=filters, y=t), shape=[-1, mixtures * weight.shape[0] // bricks])
        h = mb.relu(x=norm(linear(mixed, "input_fc"), "input_norm"))
        for b in blocks:
            r = mb.relu(x=norm(linear(h, f"res_{b}.fc1"), f"res_{b}.norm1"))
            r = norm(linear(r, f"res_{b}.fc2"), f"res_{b}.norm2")
            h = mb.relu(x=mb.add(x=h, y=r))
        logits = mb.linear(x=mb.relu(x=linear(h, "policy_fc1")), weight=moves)
        value = mb.tanh(x=linear(mb.relu(x=linear(h, "value_fc1")), "value_fc2"))
        return mb.identity(x=logits, name="logits"), mb.identity(x=value, name="value")

    return program, weight.shape[1]


def one_hot(stickers, inputs):
    x = np.zeros(inputs, dtype=np.float32)
    x[np.arange(len(stickers)) * COLORS + np.asarray(stickers)] = 1.0
    return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights")
    p.add_argument("fixtures")
    p.add_argument("out")
    p.add_argument("--precision", choices=["float16", "float32"], default="float16")
    a = p.parse_args()

    fixtures = json.load(open(a.fixtures))
    program, inputs = build(load_safetensors(a.weights), fixtures["layout"])
    model = ct.convert(
        program,
        convert_to="mlprogram",
        inputs=[ct.TensorType(name="x", shape=ct.EnumeratedShapes(shapes=[(b, inputs) for b in BATCHES], default=(256, inputs)))],
        compute_precision=ct.precision.FLOAT16 if a.precision == "float16" else ct.precision.FLOAT32,
        minimum_deployment_target=ct.target.iOS17,
    )
    size = round((inputs / COLORS / 6) ** 0.5)
    model.short_description = f"{size}x{size}x{size} cube network: move logits and value (γ^moves to solved) per cube"
    model.save(a.out)
    print("saved", a.out)

    cases = fixtures["net"]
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
        # The beam weighs values by their logarithm.
        log_value = np.abs(np.log(np.maximum(value, 1e-6)) - np.log(np.maximum(want_v, 1e-6))).max()
        print(f"{units.name}: logits max |Δ| {np.abs(logits - want_l).max():.4f} · value max |Δ| "
              f"{np.abs(value - want_v).max():.5f} (values {want_v.min():.4f}..{want_v.max():.4f}) · "
              f"ln value max |Δ| {log_value:.4f} · same best move {same_best:.0%}")


if __name__ == "__main__":
    main()
