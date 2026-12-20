/// Standard cube notation: `U D L R F B` turn a face clockwise, `'` counter-clockwise, `2` twice.
public enum Notation {
    public struct ParseError: Error, CustomStringConvertible {
        public let token: String
        public var description: String { "unknown move \(token): only U D L R F B, with ' or 2" }
    }

    /// The quarter turns of a sequence such as `R U2 F' L D' B2`.
    public static func parse(_ text: String) throws -> [Move] {
        var moves: [Move] = []
        for token in text.split(whereSeparator: \.isWhitespace) {
            guard let face = Move.faceNames.firstIndex(of: String(token.prefix(1))) else { throw ParseError(token: String(token)) }
            switch token.dropFirst() {
            case "": moves.append(Move(face: face, prime: false))
            case "'", "’": moves.append(Move(face: face, prime: true))
            case "2", "2'", "2’": moves += [Move(face: face, prime: false), Move(face: face, prime: false)]
            default: throw ParseError(token: String(token))
            }
        }
        return moves
    }

    /// Writes quarter turns compactly: consecutive turns of the same face combine (`R R` is `R2`,
    /// `R R R` is `R'`, and turns that cancel out vanish).
    public static func format(_ moves: [Move]) -> String {
        tokens(moves).joined(separator: " ")
    }

    /// The tokens of [`format`].
    public static func tokens(_ moves: [Move]) -> [String] {
        groups(moves).compactMap(\.token)
    }

    /// Consecutive turns of the same face, with their combined token (`nil`: they cancel out).
    public static func groups(_ moves: [Move]) -> [(range: Range<Int>, token: String?)] {
        var groups: [(range: Range<Int>, token: String?)] = []
        var start = 0
        while start < moves.count {
            let face = moves[start].face
            var end = start
            var quarters = 0
            while end < moves.count, moves[end].face == face {
                quarters += moves[end].isPrime ? 3 : 1
                end += 1
            }
            let name = Move.faceNames[face]
            let token: String? = switch quarters % 4 {
            case 1: name
            case 2: name + "2"
            case 3: name + "'"
            default: nil
            }
            groups.append((start..<end, token))
            start = end
        }
        return groups
    }

    /// A random scramble of `length` face turns, as official scrambles are written: no face
    /// twice in a row, and no three turns in a row on one axis (as `U D U`).
    public static func randomScramble(length: Int = 25, using rng: inout some RandomNumberGenerator) -> String {
        var faces: [Int] = []
        while faces.count < length {
            let face = Int.random(in: 0..<6, using: &rng)
            if let last = faces.last, last == face { continue }
            if faces.count >= 2, faces[faces.count - 1] / 2 == face / 2, faces[faces.count - 2] / 2 == face / 2 { continue }
            faces.append(face)
        }
        return faces.map { Move.faceNames[$0] + ["", "'", "2"].randomElement(using: &rng)! }.joined(separator: " ")
    }
}
