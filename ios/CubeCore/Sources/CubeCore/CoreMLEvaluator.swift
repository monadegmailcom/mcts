import CoreML

/// A cube size's network as a Core ML model (made by `ios/tools/convert_coreml.py`): input `x`,
/// one-hot stickers `[batch, 36 n²]`; outputs `logits` `[batch, moves]` and `value` `[batch, 1]`.
///
/// The model takes a few fixed batch sizes, so it can run on the Neural Engine; each call is padded
/// to the next one. Every batch size gets its own instance of the model: an instance prepares for
/// the size it last ran, and switching costs far more (~25 ms on an M-series Mac) than a call.
public final class CoreMLEvaluator: CubeEvaluator {
    public static let batchSizes = [16, 32, 64, 128, 256, 384, 512]

    let url: URL
    public let size: Int
    let configuration = MLModelConfiguration()
    /// Per batch size: its instance of the model and its input, made on first use.
    private var instances: [Int: (model: MLModel, input: MLMultiArray)] = [:]

    /// Uses a compiled model (`.mlmodelc`) of the `size`-cube's network.
    public init(compiledModel url: URL, size: Int, computeUnits: MLComputeUnits = .all) {
        self.url = url
        self.size = size
        configuration.computeUnits = computeUnits
    }

    /// Loads and prepares the model for every batch size, so no search waits for it.
    public func prepare() throws {
        var values: [Float] = [], logPriors: [Float] = []
        for size in Self.batchSizes {
            try evaluate(Array(repeating: Cube.solved(self.size), count: size)[...], values: &values, logPriors: &logPriors)
        }
    }

    public func evaluate(_ cubes: ArraySlice<Cube>, values: inout [Float], logPriors: inout [Float]) throws {
        let (stickers, moves) = (6 * size * size, CubeGeometry.of(size).moveCount)
        let inputs = stickers * 6
        var start = cubes.startIndex
        while start < cubes.endIndex {
            let count = min(Self.batchSizes.last!, cubes.endIndex - start)
            let batch = Self.batchSizes.first { $0 >= count }!
            let (model, x) = try instance(batch)
            let pointer = x.dataPointer.bindMemory(to: Float.self, capacity: batch * inputs)
            pointer.update(repeating: 0, count: batch * inputs)
            for (i, cube) in cubes[start..<start + count].enumerated() {
                precondition(cube.size == size, "a cube of another size")
                for sticker in 0..<stickers {
                    pointer[i * inputs + sticker * 6 + Int(cube[sticker])] = 1
                }
            }
            let output = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["x": x]))
            let logits = output.featureValue(for: "logits")!.multiArrayValue!
            let value = output.featureValue(for: "value")!.multiArrayValue!
            Self.append(value, rows: count, columns: 1, to: &values)
            Self.append(logits, rows: count, columns: moves, to: &logPriors)
            start += count
        }
    }

    private func instance(_ batch: Int) throws -> (model: MLModel, input: MLMultiArray) {
        if let instance = instances[batch] { return instance }
        let instance = (
            try MLModel(contentsOf: url, configuration: configuration),
            try MLMultiArray(shape: [batch, 36 * size * size] as [NSNumber], dataType: .float32)
        )
        instances[batch] = instance
        return instance
    }

    /// Appends the first `rows` rows of a 2-D float32 or float16 output to `out`.
    private static func append(_ array: MLMultiArray, rows: Int, columns: Int, to out: inout [Float]) {
        let (rowStride, columnStride) = (array.strides[0].intValue, array.strides[1].intValue)
        func append<T: BinaryFloatingPoint>(_ type: T.Type) {
            let data = array.dataPointer.assumingMemoryBound(to: T.self)
            for row in 0..<rows {
                for column in 0..<columns { out.append(Float(data[row * rowStride + column * columnStride])) }
            }
        }
        if array.dataType == .float16 { append(Float16.self) } else { append(Float.self) }
    }
}
