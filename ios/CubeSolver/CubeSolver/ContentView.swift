import CubeCore
import SwiftUI

struct ContentView: View {
    @Bindable var solver: Solver

    var body: some View {
        ScrollViewReader { scroll in
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    Picker("Cube", selection: Binding(get: { solver.size }, set: solver.select(size:))) {
                        ForEach(Solver.sizes, id: \.self) { Text(Solver.name($0)) }
                    }
                    .pickerStyle(.segmented)
                    .id("top")
                    CubeSceneView(cube: solver.scene)
                        .frame(height: 320)
                        .frame(maxWidth: .infinity)
                    moves
                    scramble
                    solve {
                        withAnimation { scroll.scrollTo("top", anchor: .top) }
                        solver.play()
                    }
                }
                .padding()
            }
        }
    }

    /// The cube's quarter turns (12 on the 3×3×3, 6 on the 2×2×2): clockwise above,
    /// counter-clockwise below.
    private var moves: some View {
        Grid(horizontalSpacing: 8, verticalSpacing: 8) {
            ForEach([0, 1], id: \.self) { prime in
                GridRow {
                    ForEach(solver.moves.filter { Int($0.index % 2) == prime }, id: \.self) { move in
                        Button(move.name) { solver.turn(move) }
                            .font(.body.monospaced().bold())
                            .frame(maxWidth: .infinity)
                            .buttonStyle(.bordered)
                    }
                }
            }
        }
    }

    private var scramble: some View {
        GroupBox("Scramble") {
            VStack(alignment: .leading, spacing: 10) {
                Text(solver.scramble.isEmpty ? "Tap the moves above, or Random" : Notation.format(solver.scramble))
                    .font(.body.monospaced())
                    .foregroundStyle(solver.scramble.isEmpty ? .secondary : .primary)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, minHeight: 24, alignment: .leading)
                    .padding(8)
                    .background(Color(.systemBackground), in: RoundedRectangle(cornerRadius: 6))
                HStack {
                    Button("Random", action: solver.randomScramble)
                    Spacer()
                    Button("Reset", role: .destructive, action: solver.reset)
                }
                .buttonStyle(.bordered)
            }
        }
    }

    private func solve(play: @escaping () -> Void) -> some View {
        GroupBox("Solve") {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Text("Beam width")
                    Spacer()
                    Text("\(solver.width)")
                        .monospacedDigit()
                        .bold()
                }
                Slider(
                    value: $solver.widthExponent,
                    in: Solver.minWidthExponent...solver.maxWidthExponent,
                    label: { Text("Beam width") },
                    minimumValueLabel: { Text("\(Int(pow(2, Solver.minWidthExponent)))") },
                    maximumValueLabel: { Text("\(solver.maxWidth)") },
                    onEditingChanged: { editing in if !editing { solver.widthSliderReleased() } }
                )
                .font(.footnote)
                .foregroundStyle(.secondary)
                Text("Wider beams search more cubes per step: slower, but usually shorter solutions. "
                    + "Let go at the right end to double the range.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                HStack {
                    if solver.isSolving {
                        Button(action: solver.cancel) {
                            Label("Stop", systemImage: "stop.fill")
                        }
                        .buttonStyle(.bordered)
                        ProgressView()
                    } else {
                        Button(action: solver.solve) {
                            Label("Solve", systemImage: "wand.and.stars")
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(!solver.canSolve)
                    }
                    Spacer()
                    if let solution = solver.solution, !solution.isEmpty {
                        Button(action: play) {
                            Label("Play", systemImage: "play.fill")
                        }
                        .buttonStyle(.bordered)
                        .disabled(!solver.canPlay)
                    }
                }
                if !solver.status.isEmpty {
                    Text(solver.status)
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
                if let solution = solver.solution, !solution.isEmpty {
                    solutionText(solution)
                        .font(.body.monospaced())
                        .textSelection(.enabled)
                    Text(solver.solutionStats)
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    /// The solution in notation; while it plays, the move being drawn is highlighted.
    private func solutionText(_ solution: [Move]) -> Text {
        Notation.groups(solution).reduce(Text("")) { text, group in
            guard let token = group.token else { return text }
            let current = solver.played.map(group.range.contains) ?? false
            let done = solver.played.map { group.range.upperBound <= $0 } ?? false
            return text + Text(token + " ")
                .foregroundStyle(current ? Color.accentColor : done ? Color.secondary : Color.primary)
                .bold(current)
        }
    }
}
