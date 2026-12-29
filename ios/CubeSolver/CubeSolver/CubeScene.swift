import CubeCore
@preconcurrency import SceneKit
import SwiftUI

/// The 3-D cube: its outer cubies with their stickers, scaled so every size looks as large. A turn
/// rotates the cubies of its layer about the face's axis; once done, they snap back and the
/// stickers take their new colours, so the cubies themselves never move. Any layer turns, a
/// middle one too: the cube then shows its colours on other faces, as a cube in the hand does.
@MainActor
final class CubeScene {
    /// U white, D yellow, L orange, R red, F green, B blue, as in the lab.
    static let colors: [UIColor] = [0xf8fafc, 0xfacc15, 0xfb923c, 0xef4444, 0x22c55e, 0x3b82f6].map(color)

    private static func color(_ rgb: Int) -> UIColor {
        let channel = { (shift: Int) in CGFloat((rgb >> shift) & 0xff) / 255 }
        return UIColor(red: channel(16), green: channel(8), blue: channel(0), alpha: 1)
    }

    let scene = SCNScene()
    let camera = SCNNode()
    /// Called after each turn is drawn.
    var onTurnShown: ((Turn) -> Void)?

    private let cubeNode = SCNNode()
    /// The cubies by their position in the doubled coordinates of `CubeGeometry.stickers`.
    private var cubies: [SIMD3<Int8>: SCNNode] = [:]
    private var stickers: [SCNNode] = []
    private let body = CubeScene.material(.init(white: 0.08, alpha: 1))
    private let materials = CubeScene.colors.map(CubeScene.material)
    private var shown: Cube
    private var queue: [(turn: Turn, seconds: TimeInterval)] = []
    private var turning = false
    /// A cube to show once the current turn is done.
    private var pending: Cube?
    /// Counts rebuilds, so a turn still drawn on the cubies of before ends without effect.
    private var generation = 0

    init(size: Int) {
        shown = .solved(size)
        scene.rootNode.addChildNode(cubeNode)

        camera.camera = SCNCamera()
        camera.camera!.fieldOfView = 32
        camera.position = SCNVector3(4.6, 4.4, 7.4)
        camera.look(at: SCNVector3Zero)
        scene.rootNode.addChildNode(camera)
        let ambient = SCNNode()
        ambient.light = SCNLight()
        ambient.light!.type = .ambient
        ambient.light!.intensity = 450
        scene.rootNode.addChildNode(ambient)
        rebuild(size: size)
    }

    /// Builds the solved `size`-cube, dropping the turns not yet drawn.
    func rebuild(size: Int) {
        generation += 1
        queue.removeAll()
        pending = nil
        turning = false
        cubeNode.childNodes.forEach { $0.removeFromParentNode() }
        cubies.removeAll()
        stickers.removeAll()
        let geometry = CubeGeometry.of(size)
        for (position, normal) in geometry.stickers {
            if cubies[position] == nil {
                let box = SCNBox(width: 0.96, height: 0.96, length: 0.96, chamferRadius: 0.08)
                box.firstMaterial = body
                let node = SCNNode(geometry: box)
                node.simdPosition = SIMD3(Float(position.x), Float(position.y), Float(position.z)) / 2
                cubeNode.addChildNode(node)
                cubies[position] = node
            }
            let plane = SCNPlane(width: 0.82, height: 0.82)
            plane.cornerRadius = 0.1
            let node = SCNNode(geometry: plane)
            let n = SIMD3<Float>(Float(normal.x), Float(normal.y), Float(normal.z))
            node.simdPosition = n * 0.485
            // A plane faces +z; turn it to face along the normal.
            node.eulerAngles = SCNVector3(-n.y * .pi / 2, n.x * .pi / 2 + (n.z < 0 ? .pi : 0), 0)
            cubies[position]!.addChildNode(node)
            stickers.append(node)
        }
        cubeNode.simdScale = SIMD3(repeating: 3 / Float(size))
        shown = geometry.solved
        recolor()
    }

    /// Turns the whole cube so that its face in front moves by (`dx`, `dy`) screen points.
    func rotate(dx: Float, dy: Float, radiansPerPoint: Float) {
        let length = (dx * dx + dy * dy).squareRoot()
        guard length > 0 else { return }
        // About the camera's right axis for vertical drags, its up axis for horizontal ones.
        let view = camera.simdWorldTransform
        let right = SIMD3(view.columns.0.x, view.columns.0.y, view.columns.0.z)
        let up = SIMD3(view.columns.1.x, view.columns.1.y, view.columns.1.z)
        let axis = simd_normalize(right * dy + up * dx)
        cubeNode.simdOrientation = simd_quatf(angle: length * radiansPerPoint, axis: axis) * cubeNode.simdOrientation
    }

    /// Turns the whole cube back to its starting view.
    func recenter() {
        SCNTransaction.begin()
        SCNTransaction.animationDuration = 0.3
        cubeNode.simdOrientation = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        SCNTransaction.commit()
    }

    private static func material(_ color: UIColor) -> SCNMaterial {
        let material = SCNMaterial()
        material.diffuse.contents = color
        material.lightingModel = .lambert
        return material
    }

    /// Shows `cube` without animation, dropping turns not yet drawn.
    func show(_ cube: Cube) {
        queue.removeAll()
        if turning {
            pending = cube
        } else {
            shown = cube
            recolor()
        }
    }

    /// Draws `turn` after the turns before it.
    func turn(_ turn: Turn, seconds: TimeInterval = 0.22) {
        queue.append((turn, seconds))
        next()
    }

    private func recolor() {
        for (i, node) in stickers.enumerated() {
            node.geometry!.firstMaterial = materials[Int(shown[i])]
        }
    }

    private func next() {
        guard !turning, !queue.isEmpty else { return }
        let (turn, seconds) = queue.removeFirst()
        turning = true
        let pivot = SCNNode()
        cubeNode.addChildNode(pivot)
        let layer = cubies.filter { (position, _) in (position &* turn.axis).wrappedSum() == turn.level }.map(\.value)
        layer.forEach { pivot.addChildNode($0) }
        // Clockwise as seen from outside is a negative turn about the outward normal.
        let axis = SCNVector3(Float(turn.axis.x), Float(turn.axis.y), Float(turn.axis.z))
        let rotate = SCNAction.rotate(by: turn.isPrime ? .pi / 2 : -.pi / 2, around: axis, duration: seconds)
        rotate.timingMode = .easeInEaseOut
        let generation = generation
        pivot.runAction(rotate) {
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard generation == self.generation else { return }
                    layer.forEach { self.cubeNode.addChildNode($0) }
                    pivot.removeFromParentNode()
                    self.shown = self.pending ?? self.shown.applying(turn)
                    self.pending = nil
                    self.recolor()
                    self.turning = false
                    self.onTurnShown?(turn)
                    self.next()
                }
            }
        }
    }
}

/// The cube, turned as a whole by dragging (its face follows the finger) and set straight again
/// by a double tap.
struct CubeSceneView: UIViewRepresentable {
    let cube: CubeScene

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView()
        view.scene = cube.scene
        view.pointOfView = cube.camera
        view.backgroundColor = .clear
        view.antialiasingMode = .multisampling4X
        view.autoenablesDefaultLighting = true
        let coordinator = context.coordinator
        view.addGestureRecognizer(UIPanGestureRecognizer(target: coordinator, action: #selector(Coordinator.drag)))
        let doubleTap = UITapGestureRecognizer(target: coordinator, action: #selector(Coordinator.recenter))
        doubleTap.numberOfTapsRequired = 2
        view.addGestureRecognizer(doubleTap)
        return view
    }

    func updateUIView(_ view: SCNView, context: Context) {}

    func makeCoordinator() -> Coordinator { Coordinator(cube: cube) }

    @MainActor
    final class Coordinator: NSObject {
        let cube: CubeScene

        init(cube: CubeScene) { self.cube = cube }

        @objc func drag(_ gesture: UIPanGestureRecognizer) {
            guard let view = gesture.view else { return }
            let step = gesture.translation(in: view)
            gesture.setTranslation(.zero, in: view)
            // Half the view's width turns the cube by a quarter turn.
            cube.rotate(dx: Float(step.x), dy: Float(step.y), radiansPerPoint: .pi / Float(view.bounds.width))
        }

        @objc func recenter() {
            cube.recenter()
        }
    }
}
