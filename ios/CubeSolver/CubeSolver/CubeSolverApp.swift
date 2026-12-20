import SwiftUI

@main
struct CubeSolverApp: App {
    @State private var solver = Solver()

    var body: some Scene {
        WindowGroup {
            ContentView(solver: solver)
        }
    }
}
