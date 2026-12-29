import CubeCore
import SwiftUI

/// A turn's button: its name on a tile as wide as its column, so a row holds every layer of an axis.
private struct TurnButtonStyle: ButtonStyle {
    let font: Font

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(font.monospaced().bold())
            .lineLimit(1)
            .foregroundStyle(.tint)
            .frame(maxWidth: .infinity, minHeight: 36)
            .background(Color(.tertiarySystemFill), in: RoundedRectangle(cornerRadius: 8))
            .opacity(configuration.isPressed ? 0.4 : 1)
    }
}

struct ContentView: View {
    @Bindable var solver: Solver

    var body: some View {
        ScrollViewReader { scroll in
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    HStack {
                        Text("Cube")
                        Spacer()
                        Picker("Cube", selection: Binding(get: { solver.size }, set: solver.select(size:))) {
                            ForEach(Solver.sizes, id: \.self) { Text(Solver.name($0)) }
                        }
                        .pickerStyle(.menu)
                    }
                    .id("top")
                    CubeSceneView(cube: solver.scene)
                        .frame(height: 320)
                        .frame(maxWidth: .infinity)
                    turns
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

    /// The cube's quarter turns, a row per axis: its layers from one face to the one opposite,
    /// each clockwise as seen from the face that names it, then counter-clockwise.
    private var turns: some View {
        Grid(horizontalSpacing: 6, verticalSpacing: 8) {
            ForEach(solver.turns, id: \.self) { axis in
                GridRow {
                    ForEach(axis, id: \.self) { turn in
                        Button(turn.name) { solver.turn(turn) }
                            .buttonStyle(TurnButtonStyle(font: solver.size > 3 ? .footnote : .callout))
                    }
                }
            }
        }
    }

    private var scramble: some View {
        GroupBox("Scramble") {
            VStack(alignment: .leading, spacing: 10) {
                Text(solver.scramble.isEmpty ? "Tap the turns above, or Random" : Notation.format(solver.scramble))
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
                    in: solver.widthExponents,
                    label: { Text("Beam width") },
                    minimumValueLabel: { Text("\(solver.widthRange.lowerBound)") },
                    maximumValueLabel: { Text("\(solver.widthRange.upperBound)") }
                )
                .font(.footnote)
                .foregroundStyle(.secondary)
                Text("A wider beam searches more cubes per step: fewer tries and shorter solutions, but each try takes longer.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                if solver.hasMiddleLayers {
                    Toggle("Middle turns", isOn: $solver.middleTurns)
                    Text(
                        solver.middleTurns
                            ? "The solution turns the middle layers (M, E, S). The solved cube may lie turned."
                            : "The solution turns faces only: the two beside a middle layer in its place."
                    )
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                }
                HStack {
                    if solver.isSolving {
                        Button(action: solver.cancel) {
                            Label("Stop", systemImage: "stop.fill")
                        }
                        .buttonStyle(.bordered)
                        ProgressView()
                        if let attempt = solver.attempt {
                            Text("Try \(attempt.number) of \(attempt.of)")
                                .font(.footnote)
                                .monospacedDigit()
                                .foregroundStyle(.secondary)
                        }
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
                    Text(solver.solutionSummary)
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    /// The solution in notation; while it plays, the turn being drawn is highlighted.
    private func solutionText(_ solution: [Turn]) -> Text {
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
