// Draws the app icon: a solved cube in isometric view, in the app's colours.
// Usage: swift ios/tools/make_icon.swift <out.png>
import AppKit

let size = 1024
let out = CommandLine.arguments.dropFirst().first ?? "AppIcon.png"

func color(_ rgb: Int, shade: CGFloat = 1) -> CGColor {
    let channel = { (shift: Int) in CGFloat((rgb >> shift) & 0xff) / 255 * shade }
    return CGColor(srgbRed: channel(16), green: channel(8), blue: channel(0), alpha: 1)
}

let context = CGContext(
    data: nil, width: size, height: size, bitsPerComponent: 8, bytesPerRow: 0,
    space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
)!
// Draw with y pointing down.
context.translateBy(x: 0, y: CGFloat(size))
context.scaleBy(x: 1, y: -1)

let background = CGGradient(
    colorsSpace: nil, colors: [color(0x334155), color(0x0f172a)] as CFArray, locations: [0, 1]
)!
context.drawLinearGradient(background, start: .zero, end: CGPoint(x: 0, y: size), options: [])

// The corner where the three visible faces meet, and the cube's edge in screen space.
let center = CGPoint(x: 512, y: 520)
let edge: CGFloat = 330
let upRight = CGVector(dx: edge * cos(.pi / 6), dy: -edge / 2)
let upLeft = CGVector(dx: -upRight.dx, dy: upRight.dy)
let down = CGVector(dx: 0, dy: edge)

func point(_ origin: CGPoint, _ a: CGVector, _ s: CGFloat, _ b: CGVector, _ t: CGFloat) -> CGPoint {
    CGPoint(x: origin.x + a.dx * s + b.dx * t, y: origin.y + a.dy * s + b.dy * t)
}

func quad(_ origin: CGPoint, _ a: CGVector, _ s: ClosedRange<CGFloat>, _ b: CGVector, _ t: ClosedRange<CGFloat>) -> CGPath {
    let path = CGMutablePath()
    path.addLines(between: [
        point(origin, a, s.lowerBound, b, t.lowerBound), point(origin, a, s.upperBound, b, t.lowerBound),
        point(origin, a, s.upperBound, b, t.upperBound), point(origin, a, s.lowerBound, b, t.upperBound),
    ])
    path.closeSubpath()
    return path
}

// The black body, with rounded corners.
let faces = [(upLeft, upRight, 0xf8fafc, 1.0), (upLeft, down, 0x22c55e, 0.88), (upRight, down, 0xef4444, 0.78)]
context.setLineJoin(.round)
context.setLineWidth(36)
context.setFillColor(color(0x111111))
context.setStrokeColor(color(0x111111))
for (a, b, _, _) in faces {
    context.addPath(quad(center, a, 0...1, b, 0...1))
    context.drawPath(using: .fillStroke)
}

// Stickers: inset squares with rounded corners, darker on the faces turned from the light.
let gap: CGFloat = 0.06
context.setLineWidth(22)
for (a, b, rgb, shade) in faces {
    context.setFillColor(color(rgb, shade: shade))
    context.setStrokeColor(color(rgb, shade: shade))
    for i in 0..<3 {
        for j in 0..<3 {
            let s = CGFloat(i) / 3 + gap...CGFloat(i + 1) / 3 - gap
            let t = CGFloat(j) / 3 + gap...CGFloat(j + 1) / 3 - gap
            context.addPath(quad(center, a, s, b, t))
            context.drawPath(using: .fillStroke)
        }
    }
}

let image = NSBitmapImageRep(cgImage: context.makeImage()!)
try! image.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: out))
