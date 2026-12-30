import Foundation
import CoreGraphics
import simd

/// Mirrors the `OrbGPU` struct in Shaders.metal (48 bytes, float4-aligned).
struct OrbGPU {
    var posRadius: SIMD4<Float>      // x, y: screen-normalized center (top-left origin), z: radius (fraction of height)
    var colorIntensity: SIMD4<Float> // rgb: color, w: intensity
    var params: SIMD4<Float>         // x: kind, y: phase, z: a, w: b
}

struct SimFrame {
    var orbs: [OrbGPU]
    var purpleGlow: Float
    var flash: Float
    var shake: Float
    var status: String
}

/// All gameplay logic: finger anchors, orb merge into Hollow Purple, launch + shockwaves.
/// All positions are in "height units": x in [0, aspect], y in [0, 1], screen top-left origin.
final class EffectsSimulator {
    private static let maxOrbs = 24

    private struct Anchor {
        var pos: CGPoint = .zero
        var target: CGPoint = .zero
        var strength: Float = 0
        var active: Bool = false
    }

    private struct HandSlot {
        var palm: CGPoint? = nil
    }

    private struct Ring {
        var pos: CGPoint
        var t: Float = 0
        var delay: Float = 0
        var maxR: Float = 0.5
        var thick: Float = 0.05
        var color: SIMD3<Float> = .zero
        var strength: Float = 1
    }

    private struct MappedHand {
        var palm: CGPoint
        var iTip: CGPoint
        var iPip: CGPoint
        var iMcp: CGPoint
        var mTip: CGPoint
        var mPip: CGPoint
        var mMcp: CGPoint
    }

    private var handSlots = [HandSlot](repeating: HandSlot(), count: 2)
    private var blue = [Anchor](repeating: Anchor(), count: 2)
    private var red = [Anchor](repeating: Anchor(), count: 2)

    private var purpleActive = false
    private var purplePos = CGPoint.zero
    private var purpleCharge: Float = 0
    private var purpleBlueSlot = 0
    private var purpleRedSlot = 0
    private var purpleSpin: Float = 0

    private var blastActive = false
    private var blastTime: Float = 0
    private var blastStart = CGPoint.zero
    private var blastTarget = CGPoint.zero
    private var blastHit = false
    private var blastTrail: [CGPoint] = []

    private var rings: [Ring] = []
    private var flash: Float = 0
    private var shake: Float = 0
    private var cooldown: Float = 0

    private let blueColor = SIMD3<Float>(0.10, 0.42, 1.0)
    private let redColor = SIMD3<Float>(1.0, 0.10, 0.16)
    private let purpleColor = SIMD3<Float>(0.58, 0.22, 1.0)
    private let whiteColor = SIMD3<Float>(0.95, 0.90, 1.0)

    private let mergeStart: CGFloat = 0.135
    private let mergeBreak: CGFloat = 0.30
    private let chargeDuration: Float = 2.4
    private let flyTime: Float = 0.34
    private let hitTime: Float = 0.40
    private let blastEndTime: Float = 1.15

    // MARK: - Update

    func update(hands: [HandPose], imageAspect: CGFloat, screenAspect: CGFloat, mirrored: Bool, time: Float, dt rawDt: Float) -> SimFrame {
        let dt = min(max(rawDt, 0.0001), 0.05)
        let asp = max(screenAspect, 0.2)
        let imgAsp = max(imageAspect, 0.2)
        let rel = imgAsp / asp

        func map(_ p: CGPoint) -> CGPoint {
            var u = p.x
            if mirrored { u = 1 - u }
            let v = p.y
            let sx: CGFloat
            let sy: CGFloat
            if rel > 1 {
                sx = (u - 0.5) / rel + 0.5
                sy = v
            } else {
                sx = u
                sy = (v - 0.5) * rel + 0.5
            }
            return CGPoint(x: sx * asp, y: sy)
        }

        // 1. Map detected hands into height units.
        var mapped: [MappedHand] = []
        mapped.reserveCapacity(2)
        for h in hands where h.valid {
            mapped.append(MappedHand(
                palm: map(h.palm),
                iTip: map(h.indexTip), iPip: map(h.indexPip), iMcp: map(h.indexMcp),
                mTip: map(h.middleTip), mPip: map(h.middlePip), mMcp: map(h.middleMcp)
            ))
            if mapped.count == 2 { break }
        }

        // 2. Assign detections to stable hand slots by palm proximity.
        var slotOf = [Int](repeating: -1, count: mapped.count)
        var used = [Bool](repeating: false, count: 2)
        for (i, h) in mapped.enumerated() {
            var best = -1
            var bestD: CGFloat = 0.42
            for s in 0..<2 where !used[s] {
                if let p = handSlots[s].palm {
                    let d = hypot(h.palm.x - p.x, h.palm.y - p.y)
                    if d < bestD {
                        bestD = d
                        best = s
                    }
                }
            }
            if best < 0 {
                for s in 0..<2 where !used[s] {
                    best = s
                    break
                }
            }
            if best >= 0 {
                used[best] = true
                slotOf[i] = best
                handSlots[best].palm = h.palm
            }
        }

        // 3. Finger anchors (index -> blue, middle -> red).
        var rawIndex = [CGPoint?](repeating: nil, count: 2)
        var rawMiddle = [CGPoint?](repeating: nil, count: 2)
        for (i, h) in mapped.enumerated() {
            let s = slotOf[i]
            if s < 0 { continue }
            if Self.isExtended(tip: h.iTip, pip: h.iPip, mcp: h.iMcp, was: blue[s].active) {
                rawIndex[s] = h.iTip
            }
            if Self.isExtended(tip: h.mTip, pip: h.mPip, mcp: h.mMcp, was: red[s].active) {
                rawMiddle[s] = h.mTip
            }
        }
        for s in 0..<2 {
            Self.stepAnchor(&blue[s], raw: rawIndex[s], dt: dt)
            Self.stepAnchor(&red[s], raw: rawMiddle[s], dt: dt)
        }

        // 4. Timers.
        cooldown = max(0, cooldown - dt)
        flash *= exp(-dt * 4.2)
        if flash < 0.002 { flash = 0 }
        shake *= exp(-dt * 6.5)
        if shake < 0.002 { shake = 0 }

        // 5. Merge detection.
        if !purpleActive && !blastActive && cooldown <= 0 {
            var bestD = mergeStart
            var bestB = -1
            var bestR = -1
            for b in 0..<2 where blue[b].active && blue[b].strength > 0.55 {
                for r in 0..<2 where red[r].active && red[r].strength > 0.55 {
                    let d = hypot(blue[b].target.x - red[r].target.x, blue[b].target.y - red[r].target.y)
                    if d < bestD {
                        bestD = d
                        bestB = b
                        bestR = r
                    }
                }
            }
            if bestB >= 0 && bestR >= 0 {
                purpleActive = true
                purpleBlueSlot = bestB
                purpleRedSlot = bestR
                purpleCharge = 0
                purpleSpin = 0
                purplePos = CGPoint(
                    x: (blue[bestB].target.x + red[bestR].target.x) * 0.5,
                    y: (blue[bestB].target.y + red[bestR].target.y) * 0.5
                )
            }
        }

        // 6. Purple charge.
        if purpleActive {
            let b = blue[purpleBlueSlot]
            let r = red[purpleRedSlot]
            let d = hypot(b.target.x - r.target.x, b.target.y - r.target.y)
            let lost = !b.active || !r.active || b.strength < 0.35 || r.strength < 0.35
            if lost || d > mergeBreak {
                purpleActive = false
            } else {
                let k = CGFloat(1 - exp(-dt * 12))
                let mx = (b.target.x + r.target.x) * 0.5
                let my = (b.target.y + r.target.y) * 0.5
                purplePos.x += (mx - purplePos.x) * k
                purplePos.y += (my - purplePos.y) * k
                purpleSpin += dt * (2.2 + purpleCharge * 9.0)
                purpleCharge = min(1, purpleCharge + dt / chargeDuration)
                if purpleCharge >= 1 {
                    purpleActive = false
                    purpleCharge = 0
                    startBlast(screenAspect: asp)
                }
            }
        } else if !blastActive {
            purpleCharge = max(0, purpleCharge - dt * 1.8)
        }

        // 7. Blast update.
        if blastActive {
            blastTime += dt
            let t = blastTime
            if t < flyTime {
                let p = t / flyTime
                let e = p * p
                let pos = CGPoint(
                    x: blastStart.x + (blastTarget.x - blastStart.x) * CGFloat(e),
                    y: blastStart.y + (blastTarget.y - blastStart.y) * CGFloat(e)
                )
                blastTrail.append(pos)
                if blastTrail.count > 9 { blastTrail.removeFirst() }
            }
            if t >= hitTime && !blastHit {
                blastHit = true
                flash = 1.0
                shake = 1.0
                rings.append(Ring(pos: blastTarget, t: 0, delay: 0, maxR: 0.85, thick: 0.045, color: purpleColor, strength: 1.5))
                rings.append(Ring(pos: blastTarget, t: 0, delay: 0.05, maxR: 0.55, thick: 0.05, color: whiteColor, strength: 1.3))
                rings.append(Ring(pos: blastTarget, t: 0, delay: 0.12, maxR: 1.25, thick: 0.035, color: SIMD3<Float>(0.35, 0.20, 1.0), strength: 0.9))
                rings.append(Ring(pos: blastTarget, t: 0, delay: 0.20, maxR: 1.0, thick: 0.02, color: SIMD3<Float>(0.25, 0.45, 1.0), strength: 0.55))
            }
            if t >= blastEndTime {
                blastActive = false
                blastTrail = []
            }
        }
        for i in rings.indices {
            rings[i].t += dt
        }
        rings.removeAll { ($0.t - $0.delay) > 0.78 }

        // 8. Build render list.
        var orbs: [OrbGPU] = []
        orbs.reserveCapacity(24)

        func push(_ c: CGPoint, _ radius: Float, _ col: SIMD3<Float>, _ intensity: Float, _ kind: Float, _ phase: Float, _ a: Float = 0) {
            if orbs.count >= Self.maxOrbs || intensity <= 0.001 || radius <= 0.0005 { return }
            orbs.append(OrbGPU(
                posRadius: SIMD4<Float>(Float(c.x / asp), Float(c.y), radius, 0),
                colorIntensity: SIMD4<Float>(col.x, col.y, col.z, intensity),
                params: SIMD4<Float>(kind, phase, a, 0)
            ))
        }

        for s in 0..<2 {
            if blue[s].strength > 0.01 {
                var pos = blue[s].pos
                var rad: Float = 0.028 * (0.55 + 0.45 * blue[s].strength)
                var inten = blue[s].strength * 1.1
                if purpleActive && purpleBlueSlot == s {
                    let orbit: CGFloat = CGFloat(0.092 * (1 - purpleCharge * 0.82) + 0.018)
                    let ang = Double(purpleSpin + Float.pi)
                    pos = CGPoint(
                        x: purplePos.x + orbit * CGFloat(cos(ang)),
                        y: purplePos.y + orbit * CGFloat(sin(ang)) * 0.72
                    )
                    rad *= (1 - purpleCharge * 0.4)
                    inten *= (1 - purpleCharge * 0.25)
                }
                let pulse: Float = 1 + 0.07 * sin(time * 8.0 + Float(s) * 1.3)
                push(pos, rad * pulse, blueColor, inten, 0, Float(s) * 2.1)
            }
            if red[s].strength > 0.01 {
                var pos = red[s].pos
                var rad: Float = 0.028 * (0.55 + 0.45 * red[s].strength)
                var inten = red[s].strength * 1.1
                if purpleActive && purpleRedSlot == s {
                    let orbit: CGFloat = CGFloat(0.092 * (1 - purpleCharge * 0.82) + 0.018)
                    let ang = Double(purpleSpin + 0.35)
                    pos = CGPoint(
                        x: purplePos.x + orbit * CGFloat(cos(ang)),
                        y: purplePos.y + orbit * CGFloat(sin(ang)) * 0.72
                    )
                    rad *= (1 - purpleCharge * 0.4)
                    inten *= (1 - purpleCharge * 0.25)
                }
                let pulse: Float = 1 + 0.07 * sin(time * 8.0 + 2.4 + Float(s) * 1.3)
                push(pos, rad * pulse, redColor, inten, 0, 1.4 + Float(s) * 2.1)
            }
        }

        if purpleActive {
            let rad: Float = 0.03 + 0.07 * purpleCharge
            let pulse: Float = 1 + 0.05 * sin(time * (14 + purpleCharge * 26))
            push(purplePos, rad * pulse, purpleColor, 0.4 + 1.2 * purpleCharge, 1, purpleCharge * 9.0, purpleCharge)
        }

        if blastActive {
            let t = blastTime
            if t < flyTime {
                let p = t / flyTime
                let e = p * p
                let pos = CGPoint(
                    x: blastStart.x + (blastTarget.x - blastStart.x) * CGFloat(e),
                    y: blastStart.y + (blastTarget.y - blastStart.y) * CGFloat(e)
                )
                for (i, tp) in blastTrail.enumerated() {
                    let k = Float(i + 1) / Float(blastTrail.count + 1)
                    push(tp, 0.052 * (0.3 + 0.7 * k), purpleColor, 0.55 * k, 2, Float(i) * 0.7)
                }
                push(pos, 0.06 + 0.085 * p, purpleColor, 1.35, 2, p * 4)
            } else if t < 1.05 {
                let p = (t - flyTime) / (1.05 - flyTime)
                let rad: Float = 0.13 + 0.27 * p
                let inten: Float = 1.7 * (1 - p) * (1 - p) + 0.15
                push(blastTarget, rad, purpleColor, inten, 2, p * 5)
            }
        }

        for ring in rings {
            let lt = ring.t - ring.delay
            if lt < 0 { continue }
            let p = min(1, lt / 0.75)
            let e: Float = 1 - pow(1 - p, 3)
            let radius: Float = 0.02 + (ring.maxR - 0.02) * e
            let thick = ring.thick * (1 - p * 0.6)
            let alpha = ring.strength * (1 - p) * (1 - p)
            push(ring.pos, radius, ring.color, alpha, 3, 0, thick)
        }

        // 9. Ambient glow + status hint.
        var glow: Float = 0
        if purpleActive {
            glow = max(glow, purpleCharge * 0.42)
        }
        if blastActive && blastHit {
            let p = min(1, max(0, (blastTime - flyTime) / 0.7))
            glow = max(glow, 0.9 * (1 - p))
        }

        let status = Self.statusText(
            purpleActive: purpleActive, charge: purpleCharge, blastActive: blastActive,
            blue: blue, red: red
        )

        return SimFrame(orbs: orbs, purpleGlow: glow, flash: flash, shake: shake, status: status)
    }

    // MARK: - Helpers

    private func startBlast(screenAspect: CGFloat) {
        blastActive = true
        blastTime = 0
        blastHit = false
        blastStart = purplePos
        blastTarget = CGPoint(x: screenAspect * 0.5, y: 0.44)
        blastTrail = []
        cooldown = 1.9
    }

    private static func stepAnchor(_ a: inout Anchor, raw: CGPoint?, dt: Float) {
        if let raw = raw {
            a.active = true
            a.target = raw
            let k = CGFloat(1 - exp(-dt * 26))
            if a.strength < 0.05 {
                a.pos = raw
            } else {
                a.pos.x += (raw.x - a.pos.x) * k
                a.pos.y += (raw.y - a.pos.y) * k
            }
            a.strength = min(1, a.strength + dt / 0.16)
        } else {
            a.active = false
            a.strength = max(0, a.strength - dt / 0.20)
        }
    }

    /// Decides whether a finger is raised using the tip/pip/mcp geometry of the hand pose.
    private static func isExtended(tip: CGPoint, pip: CGPoint, mcp: CGPoint, was: Bool) -> Bool {
        let ax = tip.x - mcp.x
        let ay = tip.y - mcp.y
        let bx = pip.x - mcp.x
        let by = pip.y - mcp.y
        let da = hypot(ax, ay)
        let db = max(hypot(bx, by), 0.0001)
        let ratio = da / db
        let cosA = (ax * bx + ay * by) / (max(da, 0.0001) * db)
        if cosA < 0.25 { return false }
        return was ? ratio > 1.42 : ratio > 1.72
    }

    private static func statusText(purpleActive: Bool, charge: Float, blastActive: Bool, blue: [Anchor], red: [Anchor]) -> String {
        if blastActive { return "Hollow Purple!" }
        if purpleActive {
            return charge < 0.2 ? "Сведи пальцы вместе…" : "Hollow Purple — заряд \(Int(charge * 100))%"
        }
        let hasBlue = blue.contains { $0.active && $0.strength > 0.5 }
        let hasRed = red.contains { $0.active && $0.strength > 0.5 }
        if hasBlue && hasRed { return "Сведи указательный и средний — Hollow Purple" }
        if hasBlue { return "Синяя сфера. Подними средний палец — красная" }
        if hasRed { return "Красная сфера. Подними указательный — синяя" }
        return "Покажи указательный и средний пальцы"
    }
}
