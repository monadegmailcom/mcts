import CoreML

/// The network for one cube size as a Core ML model (made by `ios/tools/convert_coreml.py`):
/// input `x`, one-hot stickers `[batch, 36 n²]`; outputs `logits` `[batch, moves]` and `value`
/// `[batch, 1]`. The moves are those of the network's [`MoveSet`]: the cube's turns and, for a
/// network with sequences of turns as moves, those after them.
///
/// The model takes a few fixed batch sizes, so it can run on the Neural Engine; each call is padded
/// to the next one. Every batch size gets its own instance of the model: an instance prepares for
/// the size it last ran, and switching costs far more (~25 ms on an M-series Mac) than a call.
public final class CoreMLEvaluator: CubeEvaluator {
    public static let batchSizes = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]

    let url: URL
    public let size: Int
    let configuration = MLModelConfiguration()
    /// Per batch size: its instance of the model and its input, made on first use.
    private var instances: [Int: (model: MLModel, input: MLMultiArray)] = [:]

    /// Uses a compiled model (`.mlmodelc`) of the network for the `size`-cube.
    public init(compiledModel url: URL, size: Int, computeUnits: MLComputeUnits = .all) {
        self.url = url
        self.size = size
        configuration.computeUnits = computeUnits
    }

    /// A batch size at which the model answers otherwise than at the smallest: Core ML computes
    /// some batch sizes wrongly on some compute units (batch 64 with `.all` on an M-series Mac).
    public struct WrongAnswers: Error, CustomStringConvertible {
        public let batch: Int
        public var description: String { "the network answers wrongly at batch size \(batch) on these compute units" }
    }

    /// Loads and prepares the model for batches of up to `cubes`, so no search waits for it, and
    /// checks that every batch size answers alike: the solved cube's outputs, first and last in
    /// each batch. With `moves`, also that the network answers for that many moves, as the
    /// solver's [`MoveSet`] must have.
    public func prepare(cubes: Int = batchSizes.last!, moves solver: Int? = nil) throws {
        let net = NetCube.of(size)
        var expected: [Float] = []
        for batch in Self.batchSizes where batch <= max(cubes, Self.batchSizes[0]) {
            var values: [Float] = [], logits: [Float] = []
            let stickers = [UInt8](Array(repeating: net.solved, count: batch).joined())
            try stickers.withUnsafeBufferPointer { try evaluate(stickers: $0, count: batch, values: &values, logits: &logits) }
            let moves = logits.count / batch
            if let solver, moves != solver { throw WrongMoves(network: moves, solver: solver) }
            for cube in [0, batch - 1] {
                let outputs = [values[cube]] + logits[cube * moves..<(cube + 1) * moves]
                if expected.isEmpty { expected = outputs }
                guard zip(outputs, expected).allSatisfy({ abs($0 - $1) < 0.25 }) else { throw WrongAnswers(batch: batch) }
            }
        }
    }

    public func evaluate(stickers: UnsafeBufferPointer<UInt8>, count cubes: Int, values: inout [Float], logits: inout [Float]) throws {
        let net = NetCube.of(size)
        let inputs = net.stickerCount * 6
        precondition(stickers.count == cubes * net.stickerCount, "cubes of another size")
        var start = 0
        while start < cubes {
            let count = min(Self.batchSizes.last!, cubes - start)
            let batch = Self.batchSizes.first { $0 >= count }!
            let (model, x) = try instance(batch)
            let pointer = x.dataPointer.bindMemory(to: Float.self, capacity: batch * inputs)
            pointer.update(repeating: 0, count: batch * inputs)
            for sticker in 0..<count * net.stickerCount {
                pointer[sticker * 6 + Int(stickers[start * net.stickerCount + sticker])] = 1
            }
            // A prediction's outputs are freed here, not when the whole search returns.
            try autoreleasepool {
                let output = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["x": x]))
                Self.append(output.featureValue(for: "value")!.multiArrayValue!, rows: count, to: &values)
                Self.append(output.featureValue(for: "logits")!.multiArrayValue!, rows: count, to: &logits)
            }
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
    private static func append(_ array: MLMultiArray, rows: Int, to out: inout [Float]) {
        let columns = array.shape[1].intValue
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
