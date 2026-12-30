import Foundation
import CoreGraphics
import simd

/// Mirrors the `OrbGPU` struct in Shaders.metal (48 bytes, float4-aligned).
struct OrbGPU {
    var posRadius: SIMD4<Float>      // x, y: screen-normalized center (top-left origin), z: radius (fraction of height)
    var colorIntensity: SIMD4<Float> // rgb: color, w: intensity
    var params: SIMD4<Float>         // x: kind (0 orb, 1 purple, 2 projectile/core, 3 ring, 4 spark), y: phase, z: a, w: b
}

struct SimFrame {
    var orbs: [OrbGPU]
    var purpleGlow: Float
    var flash: Float
    var shake: Float
    var status: String
    var domain: Float = 0
    /// 0 none, 1 merge, 2 launch, 3 detonation, 4 domain expansion
    var haptic: Int = 0
}

/// All gameplay logic: fingertip anchors, blue+red merge into Hollow Purple, charging,
/// throwing the purple sphere, projectile flight, detonation, shockwaves and particle sparks.
/// All positions are in "height units": x in [0, aspect], y in [0, 1], screen top-left origin.
final class EffectsSimulator {
    static let maxOrbs = 96

    private struct Anchor {
        var pos: CGPoint = .zero
        var target: CGPoint = .zero
        var vel: CGVector = .zero
        var strength: Float = 0
        var active: Bool = false
    }

    private struct HandSlot {
        var palm: CGPoint? = nil
        var lastPalm: CGPoint = .zero
        var seenAgo: Float = 10
        var palmVel: CGVector = .zero
        var size: CGFloat = 0.18
        var openness: Float = 0
        var aim: CGVector = CGVector(dx: 0, dy: -1)
        var aimForeshorten: CGFloat = 0
        var maxRatio: [CGFloat] = [0, 0, 0, 0, 0]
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

    private struct Particle {
        var pos: CGPoint
        var vel: CGVector
        var life: Float
        var maxLife: Float
        var radius: Float
        var color: SIMD3<Float>
        var drag: Float
    }

    private struct TrailSample {
        var pos: CGPoint
        var age: Float
        var size: Float
    }

    private struct MappedHand {
        var slot: Int
        var palm: CGPoint
        var size: CGFloat
        var iTip: CGPoint
        var iPip: CGPoint
        var iMcp: CGPoint
        var mTip: CGPoint
        var mPip: CGPoint
        var mMcp: CGPoint
        var iStraight: CGFloat
        var mStraight: CGFloat
        var iValid: Bool
        var mValid: Bool
        var openness: CGFloat
        /// 5 fingertips in order thumb, index, middle, ring, little (screen space).
        var tips: [CGPoint]
        /// 5 straightness values (0 curled .. 1 straight).
        var straights: [CGFloat]
        var fingerValid: [Bool]
        var depths: [CGFloat]
    }

    private enum Phase {
        case none
        case merging
        case charged
        case flying
        case blast
    }

    private var handSlots = [HandSlot](repeating: HandSlot(), count: 2)
    private var blue = [Anchor](repeating: Anchor(), count: 2)
    private var red = [Anchor](repeating: Anchor(), count: 2)

    private var phase: Phase = .none
    private var phaseTime: Float = 0
    private var chosenBlue = [1, 1]
    private var chosenRed = [2, 2]
    private var purpleBlueSlot = 0
    private var purpleRedSlot = 0
    private var purplePos = CGPoint.zero
    private var purpleVel = CGVector.zero
    private var purpleCharge: Float = 0
    private var purpleSpin: Float = 0
    private var mergeHalfOffset = CGVector.zero
    private var mergeRadiusB: CGFloat = 0.12
    private var mergeRadiusR: CGFloat = 0.12
    private var mergeVisualBlue = CGPoint.zero
    private var mergeVisualRed = CGPoint.zero

    private var projectilePos = CGPoint.zero
    private var projectileVel = CGVector.zero
    private var projectileCharge: Float = 0
    private var projectileDir = CGVector(dx: 0, dy: -1)
    private var projectileAway: CGFloat = 0
    private var flightStart = CGPoint.zero
    private var flightMaxDist: CGFloat = .greatestFiniteMagnitude
    private var trail: [TrailSample] = []
    private var blastPos = CGPoint.zero

    private var rings: [Ring] = []
    private var particles: [Particle] = []
    private var flash: Float = 0
    private var shake: Float = 0
    private var cooldown: Float = 0
    private var lastTime: Float = 0
    private var hapticOut: Int = 0

    // Unlimited Void (domain expansion) state.
    private var domainActive = false
    private var domainTime: Float = 0
    private var domainHold: Float = 0
    private var domainCooldown: Float = 0
    private var domainAmount: Float = 0
    private let domainDuration: Float = 5.2

    private let blueColor = SIMD3<Float>(0.10, 0.44, 1.0)
    private let redColor = SIMD3<Float>(1.0, 0.10, 0.15)
    private let purpleColor = SIMD3<Float>(0.60, 0.22, 1.0)
    private let violetColor = SIMD3<Float>(0.40, 0.22, 1.0)
    private let magentaColor = SIMD3<Float>(0.95, 0.25, 0.85)
    private let whiteColor = SIMD3<Float>(0.96, 0.92, 1.0)

    // Tuning constants (height units / seconds).
    private let mergeDistance: CGFloat = 0.052
    private let mergeBreakDistance: CGFloat = 0.105
    private let mergeDuration: Float = 1.15
    private let chargeDuration: Float = 1.9
    private let throwSpeedThreshold: CGFloat = 0.85
    private let flightMaxTime: Float = 0.52
    private let blastDuration: Float = 1.05

    // MARK: - Update

    func update(hands: [HandPose], imageAspect: CGFloat, screenAspect: CGFloat, mirrored: Bool, time: Float, dt rawDt: Float) -> SimFrame {
        let dt = min(max(rawDt, 0.0001), 0.05)
        if lastTime == 0 { lastTime = time }
        lastTime = time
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

        // 1. Map detections into screen space and assign stable hand slots by palm proximity.
        let mapped: [MappedHand] = {
            var result: [MappedHand] = []
            var used = [Bool](repeating: false, count: 2)
            for h in hands where h.valid {
                let allFingers = [h.thumb, h.index, h.middle, h.ring, h.little]
                guard allFingers.contains(where: { $0.valid }) else { continue }
                let palm = map(h.palm)
                var best = -1
                var bestD: CGFloat = 0.55
                for s in 0..<2 where !used[s] {
                    if handSlots[s].palm != nil {
                        let pred = CGPoint(
                            x: handSlots[s].lastPalm.x + handSlots[s].palmVel.dx * 0.04,
                            y: handSlots[s].lastPalm.y + handSlots[s].palmVel.dy * 0.04
                        )
                        let d = hypot(palm.x - pred.x, palm.y - pred.y)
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
                if best < 0 { continue }
                used[best] = true

                func straight(_ tip: CGPoint, _ pip: CGPoint, _ mcp: CGPoint) -> CGFloat {
                    let chain = hypot(pip.x - mcp.x, pip.y - mcp.y) + hypot(tip.x - pip.x, tip.y - pip.y)
                    return hypot(tip.x - mcp.x, tip.y - mcp.y) / max(chain, 0.0001)
                }

                var tips: [CGPoint] = []
                var straights: [CGFloat] = []
                var valids: [Bool] = []
                var depths: [CGFloat] = []
                for (fi, f) in allFingers.enumerated() {
                    if f.valid {
                        let t = map(f.tip), p = map(f.pip), m = map(f.mcp)
                        let st = straight(t, p, m)
                        let dx = t.x - m.x, dy = t.y - m.y
                        let flen = hypot(dx, dy)
                        tips.append(t)
                        straights.append(st)
                        valids.append(true)
                        // Adaptive foreshortening (Vision) or true neural 3D depth.
                        let ratio = flen / max(0.06, h.size)
                        var ref = handSlots[best].maxRatio[fi]
                        if ref < 0.05 { ref = max(0.80, ratio) }
                        ref = max(ratio, ref - CGFloat(dt) * 0.06)
                        handSlots[best].maxRatio[fi] = ref
                        let ratioFore = max(0, min(1, (1 - ratio / max(ref, 0.05)) / 0.55))
                        let straightK = max(0, min(1, (st - 0.72) / 0.24))
                        let neural = f.depth > 0.02 ? f.depth * straightK : ratioFore * straightK
                        depths.append(max(0, min(1, neural)))
                    } else {
                        tips.append(palm)
                        straights.append(0)
                        valids.append(false)
                        depths.append(0)
                    }
                }
                let iTip = tips[1], iPip = map(h.index.pip), iMcp = map(h.index.mcp)
                let mTip = tips[2], mPip = map(h.middle.pip), mMcp = map(h.middle.mcp)
                let iStraight = straights[1]
                let mStraight = straights[2]

                // Palm displacement -> palm velocity (used as a fallback throw signal).
                let prev = handSlots[best].lastPalm
                if handSlots[best].palm != nil {
                    let rawV = CGVector(dx: (palm.x - prev.x) / CGFloat(dt), dy: (palm.y - prev.y) / CGFloat(dt))
                    let k: CGFloat = CGFloat(1 - exp(-dt * 14))
                    handSlots[best].palmVel.dx += (rawV.dx - handSlots[best].palmVel.dx) * k
                    handSlots[best].palmVel.dy += (rawV.dy - handSlots[best].palmVel.dy) * k
                }
                handSlots[best].lastPalm = palm
                handSlots[best].palm = palm
                handSlots[best].seenAgo = 0
                handSlots[best].size = h.size
                // Aim from the currently used finger (index/middle/ring), not always index.
                let af = chosenBlue[best]
                let aTip = af == 1 ? iTip : (af == 2 ? mTip : tips[3])
                let aBase: CGPoint = af == 1 ? iMcp : (af == 2 ? mMcp : map(h.ring.mcp))
                let rawAim = CGVector(dx: aTip.x - aBase.x, dy: aTip.y - aBase.y)
                let aimLen = hypot(rawAim.dx, rawAim.dy)
                if aimLen > 0.006 {
                    let kA: CGFloat = 0.55
                    let nd = CGVector(dx: rawAim.dx / aimLen, dy: rawAim.dy / aimLen)
                    handSlots[best].aim = CGVector(dx: handSlots[best].aim.dx + (nd.dx - handSlots[best].aim.dx) * kA,
                                                   dy: handSlots[best].aim.dy + (nd.dy - handSlots[best].aim.dy) * kA)
                }
                // Depth of the aiming finger (neural 3D or adaptive foreshortening).
                handSlots[best].aimForeshorten = depths[af]
                let ok = CGFloat(1 - exp(-dt * 12))
                handSlots[best].openness += Float(h.openness - CGFloat(handSlots[best].openness)) * Float(ok)

                result.append(MappedHand(
                    slot: best, palm: palm, size: h.size,
                    iTip: iTip, iPip: iPip, iMcp: iMcp,
                    mTip: mTip, mPip: mPip, mMcp: mMcp,
                    iStraight: iStraight,
                    mStraight: mStraight,
                    iValid: valids[1],
                    mValid: valids[2],
                    openness: h.openness,
                    tips: tips,
                    straights: straights,
                    fingerValid: valids,
                    depths: depths
                ))
                if result.count == 2 { break }
            }
            return result
        }()

        for s in 0..<2 where !mapped.contains(where: { $0.slot == s }) {
            handSlots[s].seenAgo = min(10, handSlots[s].seenAgo + dt)
            let decay = CGFloat(exp(-dt * 6))
            handSlots[s].palmVel.dx *= decay
            handSlots[s].palmVel.dy *= decay
        }

        // 2. Finger anchors. Gojo/Avatar: ANY two of index/middle/ring (thumb and little are never used).
        // Blue takes the lower finger id, red the higher one; hysteresis keeps colors stable.
        var rawIndex = [CGPoint?](repeating: nil, count: 2)
        var rawMiddle = [CGPoint?](repeating: nil, count: 2)
        for h in mapped {
            let onT: CGFloat = 0.80
            let offT: CGFloat = 0.68
            var extended: [Int] = []
            for f in 1...3 { // index, middle, ring
                guard h.fingerValid[f] else { continue }
                let active = (f == chosenBlue[h.slot] && blue[h.slot].active) || (f == chosenRed[h.slot] && red[h.slot].active)
                if h.straights[f] > (active ? offT : onT) { extended.append(f) }
            }
            if extended.isEmpty { continue }
            let bf = extended.first(where: { $0 == chosenBlue[h.slot] }) ?? extended[0]
            var rf: Int? = extended.first(where: { $0 != bf })
            if rf == nil, chosenRed[h.slot] != bf, extended.contains(chosenRed[h.slot]) { rf = chosenRed[h.slot] }
            chosenBlue[h.slot] = bf
            rawIndex[h.slot] = h.tips[bf]
            if let r = rf {
                chosenRed[h.slot] = r
                rawMiddle[h.slot] = h.tips[r]
            }
        }
        for s in 0..<2 {
            Self.stepAnchor(&blue[s], raw: rawIndex[s], dt: dt)
            Self.stepAnchor(&red[s], raw: rawMiddle[s], dt: dt)
        }

        // 3. Timers.
        hapticOut = 0
        cooldown = max(0, cooldown - dt)
        domainCooldown = max(0, domainCooldown - dt)
        flash *= exp(-dt * 4.0)
        if flash < 0.002 { flash = 0 }
        shake *= exp(-dt * 5.5)
        if shake < 0.002 { shake = 0 }
        purpleSpin += dt

        // 4. State machine.
        switch phase {
        case .none:
            purpleCharge = max(0, purpleCharge - dt * 1.6)
            tryStartMerge(asp: asp)

        case .merging:
            updateMerging(dt: dt, asp: asp)

        case .charged:
            updateCharged(dt: dt, asp: asp)

        case .flying:
            updateFlying(dt: dt, asp: asp)

        case .blast:
            updateBlast(dt: dt)
        }

        // 4b. Unlimited Void easter egg: both palms open and still facing the camera.
        if domainActive {
            domainTime += dt
            domainAmount += (1 - domainAmount) * Float(1 - exp(-dt * 6))
            if domainTime >= domainDuration {
                domainActive = false
                domainCooldown = 0.8
            }
        } else {
            domainAmount *= Float(exp(-dt * 4.5))
            if domainAmount < 0.003 { domainAmount = 0 }
            let bothOpen = mapped.count == 2
                && handSlots[0].seenAgo < 0.15 && handSlots[1].seenAgo < 0.15
                && handSlots[0].openness > 0.7 && handSlots[1].openness > 0.7
            if phase == .none && domainCooldown <= 0 && bothOpen {
                let d = hypot(handSlots[0].lastPalm.x - handSlots[1].lastPalm.x,
                              handSlots[0].lastPalm.y - handSlots[1].lastPalm.y)
                let v0 = hypot(handSlots[0].palmVel.dx, handSlots[0].palmVel.dy)
                let v1 = hypot(handSlots[1].palmVel.dx, handSlots[1].palmVel.dy)
                if d > 0.12 && d < 0.85 && v0 < 0.55 && v1 < 0.55 {
                    domainHold += dt
                    if domainHold > 0.7 {
                        domainActive = true
                        domainTime = 0
                        domainHold = 0
                        hapticOut = 4
                        flash = max(flash, 0.75)
                        shake = max(shake, 0.65)
                        let c = CGPoint(x: asp * 0.5, y: 0.5)
                        rings.append(Ring(pos: c, t: 0, delay: 0, maxR: 1.35, thick: 0.030, color: whiteColor, strength: 1.6))
                        rings.append(Ring(pos: c, t: 0, delay: 0.08, maxR: 1.0, thick: 0.040, color: purpleColor, strength: 1.3))
                        rings.append(Ring(pos: c, t: 0, delay: 0.18, maxR: 0.7, thick: 0.050, color: violetColor, strength: 1.0))
                    }
                } else {
                    domainHold = max(0, domainHold - dt * 2)
                }
            } else {
                domainHold = max(0, domainHold - dt * 3)
            }
        }

        // 5. Ambient pre-merge electric sparks between close blue/red orbs.
        if phase == .none {
            for b in 0..<2 where blue[b].strength > 0.6 {
                for r in 0..<2 where red[r].strength > 0.6 {
                    let d = hypot(blue[b].pos.x - red[r].pos.x, blue[b].pos.y - red[r].pos.y)
                    if d < 0.42 && d > 0.12 && particles.count < 90 {
                        if Float.random(in: 0...1) < dt * 90 {
                            let t = CGFloat.random(in: 0.15...0.85)
                            var pos = CGPoint(
                                x: blue[b].pos.x + (red[r].pos.x - blue[b].pos.x) * t,
                                y: blue[b].pos.y + (red[r].pos.y - blue[b].pos.y) * t
                            )
                            let jitter: CGFloat = 0.02
                            pos.x += CGFloat.random(in: -jitter...jitter)
                            pos.y += CGFloat.random(in: -jitter...jitter)
                            let col = t < 0.5 ? blueColor : redColor
                            particles.append(Particle(
                                pos: pos,
                                vel: CGVector(dx: CGFloat.random(in: -0.25...0.25), dy: CGFloat.random(in: -0.25...0.05)),
                                life: 0.18, maxLife: 0.18, radius: 0.010,
                                color: mix(col, whiteColor, 0.35), drag: 2.0
                            ))
                        }
                    }
                }
            }
        }

        // 5b. Cursed-energy aura: rising embers around every active fingertip orb.
        if phase == .none || phase == .flying || phase == .blast {
            for s in 0..<2 {
                func emitAura(_ a: Anchor, _ col: SIMD3<Float>) {
                    guard a.strength > 0.5, particles.count < 120 else { return }
                    if Float.random(in: 0...1) < dt * 34 {
                        let ang = CGFloat.random(in: 0...(2 * .pi))
                        let dist = CGFloat.random(in: 0.030...0.060)
                        let p = CGPoint(x: a.pos.x + cos(ang) * dist, y: a.pos.y + sin(ang) * dist)
                        let tangential = CGVector(dx: -sin(ang), dy: cos(ang))
                        let sp = CGFloat.random(in: 0.10...0.28)
                        particles.append(Particle(
                            pos: p,
                            vel: CGVector(dx: tangential.dx * sp + CGFloat.random(in: -0.06...0.06),
                                          dy: tangential.dy * sp - CGFloat.random(in: 0.08...0.30)),
                            life: 0.50, maxLife: 0.50,
                            radius: Float.random(in: 0.005...0.008),
                            color: Float.random(in: 0...1) < 0.35 ? mix(col, whiteColor, 0.6) : col,
                            drag: 1.4
                        ))
                    }
                }
                emitAura(blue[s], blueColor)
                emitAura(red[s], redColor)
            }
        }

        // 6. Update particles / rings / trail.
        updateParticles(dt: dt)
        for i in rings.indices { rings[i].t += dt }
        rings.removeAll { ($0.t - $0.delay) > 0.95 }
        for i in trail.indices { trail[i].age += dt }
        trail.removeAll { $0.age > 0.38 }

        // 7. Build render list.
        var orbs: [OrbGPU] = []
        orbs.reserveCapacity(Self.maxOrbs)

        func push(_ c: CGPoint, _ radius: Float, _ col: SIMD3<Float>, _ intensity: Float, _ kind: Float, _ phase: Float, _ a: Float = 0, _ b: Float = 0) {
            if orbs.count >= Self.maxOrbs || intensity <= 0.001 || radius <= 0.0004 { return }
            orbs.append(OrbGPU(
                posRadius: SIMD4<Float>(Float(c.x / asp), Float(c.y), radius, 0),
                colorIntensity: SIMD4<Float>(col.x, col.y, col.z, intensity),
                params: SIMD4<Float>(kind, phase, a, b)
            ))
        }

        // Blue / red fingertip orbs.
        for s in 0..<2 {
            let bHidden = (phase == .merging || phase == .charged) && purpleBlueSlot == s
            let rHidden = (phase == .merging || phase == .charged) && purpleRedSlot == s

            if blue[s].strength > 0.01 && !bHidden {
                let rad: Float = 0.030 * (0.55 + 0.45 * blue[s].strength)
                let inten = blue[s].strength * 1.15
                let pulse: Float = 1 + 0.06 * sin(time * 8.0 + Float(s) * 1.3)
                push(blue[s].pos, rad * pulse, blueColor, inten, 0, Float(s) * 2.1)
                // Faint blue echo behind the orb for depth.
                push(blue[s].pos, rad * 1.45, blueColor, inten * 0.30, 4, Float(s) * 2.1 + 0.5)
            }
            if red[s].strength > 0.01 && !rHidden {
                let rad: Float = 0.030 * (0.55 + 0.45 * red[s].strength)
                let inten = red[s].strength * 1.15
                let pulse: Float = 1 + 0.06 * sin(time * 8.0 + 2.4 + Float(s) * 1.3)
                push(red[s].pos, rad * pulse, redColor, inten, 0, 1.4 + Float(s) * 2.1)
                push(red[s].pos, rad * 1.45, redColor, inten * 0.30, 4, 1.4 + Float(s) * 2.1 + 0.5)
            }
            // Orbiting energy wisps around each live fingertip orb.
            if phase == .none {
                for s in 0..<2 {
                    if blue[s].strength > 0.5 {
                        for k in 0..<2 {
                            let ang = Double(time) * (2.6 + Double(k) * 0.9) + Double(s) * 2.3 + Double(k) * 2.9
                            let rr = CGFloat(0.045 + 0.012 * CGFloat(k)) * (0.8 + 0.2 * CGFloat(blue[s].strength))
                            let p = CGPoint(x: blue[s].pos.x + CGFloat(cos(ang)) * rr,
                                            y: blue[s].pos.y + CGFloat(sin(ang)) * rr * 0.75)
                            push(p, 0.011, mix(blueColor, whiteColor, 0.35), 0.85 * blue[s].strength, 4, Float(ang))
                        }
                    }
                    if red[s].strength > 0.5 {
                        for k in 0..<2 {
                            let ang = -Double(time) * (2.9 + Double(k) * 0.8) + Double(s) * 1.7 + Double(k) * 3.4
                            let rr = CGFloat(0.045 + 0.012 * CGFloat(k)) * (0.8 + 0.2 * CGFloat(red[s].strength))
                            let p = CGPoint(x: red[s].pos.x + CGFloat(cos(ang)) * rr,
                                            y: red[s].pos.y + CGFloat(sin(ang)) * rr * 0.75)
                            push(p, 0.011, mix(redColor, whiteColor, 0.35), 0.85 * red[s].strength, 4, Float(ang))
                        }
                    }
                }
                // Arc lightning chain between blue and red when they are close to merging.
                for b in 0..<2 where blue[b].strength > 0.55 {
                    for r in 0..<2 where red[r].strength > 0.55 {
                        let dx = red[r].pos.x - blue[b].pos.x
                        let dy = red[r].pos.y - blue[b].pos.y
                        let d = hypot(dx, dy)
                        if d > 0.11 && d < 0.58 {
                            let nx = -dy / d
                            let ny = dx / d
                            let fin = Float(d / 0.58) // fades as they separate
                            let segs = 13
                            let flick = sin(time * 47.0 + Float(b + r) * 2.1) > -0.2 ? Float(1.0) : Float(0.35)
                            for i in 1..<segs {
                                let t = CGFloat(i) / CGFloat(segs)
                                let env = sin(t * .pi)
                                let wob = sin(Double(t) * 9.0 + Double(time) * 31.0) * 0.55
                                    + sin(Double(t) * 21.0 - Double(time) * 47.0) * 0.45
                                let off = CGFloat(wob) * 0.028 * env * CGFloat(fin)
                                let p = CGPoint(x: blue[b].pos.x + dx * t + nx * off,
                                                y: blue[b].pos.y + dy * t + ny * off)
                                let col = mix(blueColor, magentaColor, Float(t))
                                push(p, 0.011, mix(col, whiteColor, 0.55), 1.15 * flick * (0.55 + 0.45 * Float(env)), 4, time * 30.0 + Float(i))
                            }
                        }
                    }
                }
            }
        }

        // Merge choreography: blue and red spiral into each other and fuse.
        if phase == .merging {
            let t = min(1, phaseTime / mergeDuration)
            let e = t * t * (3 - 2 * t)
            let shrink = 1 - e
            let colB = mix(blueColor, purpleColor, e * 0.8)
            let colR = mix(redColor, purpleColor, e * 0.8)
            let rad = Float(0.030 + 0.030 * e)
            push(mergeVisualBlue, rad, colB, 1.25, 0, 2.1)
            push(mergeVisualRed, rad, colR, 1.25, 0, 3.5)
            let coreInten = sin(e * Float.pi * 0.5) * 1.5
            push(purplePos, Float(0.020 + 0.045 * e), purpleColor, coreInten, 1, e, e)
            _ = shrink
        }

        // Charged purple sphere anchored between the touching fingers.
        if phase == .charged {
            let unstable = max(0, purpleCharge - 0.72) / 0.28
            let jitterAmp = 0.0035 + 0.0075 * unstable
            let jxAmp = CGFloat(jitterAmp)
            let rawX = sin(time * 43.0) * 0.6 + sin(time * 71.0) * 0.4
            let rawY = cos(time * 37.0) * 0.6 + sin(time * 59.0) * 0.4
            let jx = CGFloat(rawX) * jxAmp
            let jy = CGFloat(rawY) * jxAmp
            let center = CGPoint(x: purplePos.x + jx, y: purplePos.y + jy)
            let rad: Float = 0.034 + 0.066 * purpleCharge
            let pulse: Float = 1 + 0.05 * sin(time * (15 + purpleCharge * 30))
            push(center, rad * pulse, purpleColor, 0.85 + 0.95 * purpleCharge, 1, purpleCharge * 6.0, purpleCharge)

            // Two small energy cores (blue & red) still orbiting inside the fusion.
            let orbit = CGFloat(0.050 * (1 - purpleCharge * 0.55))
            let a1 = Double(purpleSpin * (5.0 + purpleCharge * 7.0))
            let a2 = a1 + Double.pi * 0.9
            let pB = CGPoint(x: center.x + orbit * CGFloat(cos(a1)), y: center.y + orbit * CGFloat(sin(a1)) * 0.8)
            let pR = CGPoint(x: center.x + orbit * CGFloat(cos(a2)), y: center.y + orbit * CGFloat(sin(a2)) * 0.8)
            push(pB, 0.020 * (1 - purpleCharge * 0.35), blueColor, 0.75, 0, 0.4)
            push(pR, 0.020 * (1 - purpleCharge * 0.35), redColor, 0.75, 0, 1.7)

            // Inward-sucked sparks.
            if particles.count < 70 && Float.random(in: 0...1) < dt * (26 + purpleCharge * 46) {
                let ang = CGFloat.random(in: 0...(2 * .pi))
                let dist = CGFloat.random(in: 0.14...0.30)
                let p = CGPoint(x: center.x + cos(ang) * dist, y: center.y + sin(ang) * dist)
                let toCenter = CGVector(dx: center.x - p.x, dy: center.y - p.y)
                let len = max(hypot(toCenter.dx, toCenter.dy), 0.001)
                let speed: CGFloat = CGFloat(0.55 + purpleCharge * 0.7)
                let col = Float.random(in: 0...1) < 0.5 ? mix(blueColor, purpleColor, 0.6) : mix(redColor, magentaColor, 0.6)
                particles.append(Particle(
                    pos: p,
                    vel: CGVector(dx: toCenter.dx / len * speed, dy: toCenter.dy / len * speed),
                    life: Float(dist / CGFloat(speed)),
                    maxLife: Float(dist / CGFloat(speed)),
                    radius: 0.0085, color: col, drag: 0.0
                ))
            }
        }

        // Flying projectile + its trail.
        if phase == .flying || phase == .blast {
            for (i, sample) in trail.enumerated() {
                let k = Float(i + 1) / Float(max(trail.count, 1))
                let fade = max(0, 1 - sample.age / 0.38)
                let size = 0.070 * sample.size * (0.25 + 0.75 * k) * (0.5 + 0.5 * fade)
                push(sample.pos, size, mix(violetColor, purpleColor, 0.5), 0.80 * k * fade, 2, Float(i) * 0.6, 0.2)
            }
        }
        if phase == .flying {
            let pulse: Float = 1 + 0.06 * sin(time * 26)
            let tFlight: Float = min(1, phaseTime / flightMaxTime)
            let shrink: Float = max(0.30, 1 - Float(projectileAway) * tFlight * 0.72)
            push(projectilePos, 0.085 * pulse * shrink, purpleColor, 1.7, 2, projectileCharge * 8.0, 0.75)
            push(projectilePos, 0.055 * shrink, whiteColor, 0.9, 2, projectileCharge * 8.0 + 1.0, 0.4)
        }
        if phase == .blast {
            let p = min(1, phaseTime / blastDuration)
            let e: Float = 1 - pow(1 - p, 2.2)
            let rad: Float = 0.20 + 0.34 * e
            let inten: Float = 2.2 * (1 - p) * (1 - p) + 0.18 * (1 - p)
            if inten > 0.02 {
                push(blastPos, rad, purpleColor, inten, 2, p * 6.0, 0.9 - 0.5 * p)
                push(blastPos, rad * 0.55, whiteColor, inten * 0.6, 2, p * 9.0 + 2.0, 0.3)
            }
        }

        // Trails / sparks / rings (GPU kinds 3 and 4).
        for ring in rings {
            let lt = ring.t - ring.delay
            if lt < 0 { continue }
            let p = min(1, lt / 0.90)
            let e: Float = 1 - pow(1 - p, 3)
            let radius: Float = 0.025 + (ring.maxR - 0.025) * e
            let thick = ring.thick * (1 - p * 0.55)
            let alpha = ring.strength * (1 - p) * (1 - p)
            push(ring.pos, radius, ring.color, alpha, 3, 0, thick)
        }
        for pt in particles {
            let t = max(0, pt.life / max(pt.maxLife, 0.0001))
            let size = pt.radius * (0.45 + 0.55 * t)
            push(pt.pos, size, pt.color, 1.4 * t + 0.15, 4, Float(pt.pos.x) * 3.0 + Float(pt.pos.y) * 7.0)
        }

        // 8. Ambient glow + status hint.
        var glow: Float = 0
        if phase == .merging {
            glow = max(glow, 0.25 * (phaseTime / mergeDuration))
        }
        if phase == .charged {
            glow = max(glow, 0.30 + purpleCharge * 0.35)
        }
        if phase == .flying {
            glow = max(glow, 0.30 + 0.25 * sin(time * 20))
        }
        if phase == .blast {
            let p = min(1, phaseTime / 0.80)
            glow = max(glow, 1.15 * (1 - p) * (1 - p))
        }

        let status = Self.statusText(phase: phase, charge: purpleCharge, blue: blue, red: red,
                                     domainActive: domainActive, domainHold: domainHold)

        return SimFrame(orbs: orbs, purpleGlow: glow, flash: flash, shake: shake, status: status,
                        domain: domainAmount, haptic: hapticOut)
    }

    // MARK: - Phases

    private func tryStartMerge(asp: CGFloat) {
        guard phase == .none, cooldown <= 0 else { return }
        var bestD = mergeDistance
        var bestB = -1
        var bestR = -1
        for b in 0..<2 where blue[b].strength > 0.45 {
            for r in 0..<2 where red[r].strength > 0.45 {
                let d = hypot(blue[b].pos.x - red[r].pos.x, blue[b].pos.y - red[r].pos.y)
                if d < bestD {
                    bestD = d
                    bestB = b
                    bestR = r
                }
            }
        }
        guard bestB >= 0, bestR >= 0 else { return }

        phase = .merging
        phaseTime = 0
        purpleBlueSlot = bestB
        purpleRedSlot = bestR
        purpleCharge = 0
        purpleVel = .zero
        purplePos = CGPoint(
            x: (blue[bestB].pos.x + red[bestR].pos.x) * 0.5,
            y: (blue[bestB].pos.y + red[bestR].pos.y) * 0.5
        )
        mergeHalfOffset = CGVector(
            dx: (blue[bestB].pos.x - red[bestR].pos.x) * 0.5,
            dy: (blue[bestB].pos.y - red[bestR].pos.y) * 0.5
        )
        mergeVisualBlue = blue[bestB].pos
        mergeVisualRed = red[bestR].pos
        mergeRadiusB = CGFloat(hypot(mergeHalfOffset.dx, mergeHalfOffset.dy))
        mergeRadiusR = mergeRadiusB
    }

    private func updateMerging(dt: Float, asp: CGFloat) {
        phaseTime += dt
        let b = blue[purpleBlueSlot]
        let r = red[purpleRedSlot]
        let bAlive = handSlots[purpleBlueSlot].seenAgo < 0.35 || b.strength > 0.25
        let rAlive = handSlots[purpleRedSlot].seenAgo < 0.35 || r.strength > 0.25

        if b.strength > 0.2 && r.strength > 0.2 {
            let mid = CGPoint(x: (b.pos.x + r.pos.x) * 0.5, y: (b.pos.y + r.pos.y) * 0.5)
            let k = CGFloat(1 - exp(-dt * 22))
            purplePos.x += (mid.x - purplePos.x) * k
            purplePos.y += (mid.y - purplePos.y) * k
            mergeHalfOffset = CGVector(dx: (b.pos.x - r.pos.x) * 0.5, dy: (b.pos.y - r.pos.y) * 0.5)
        }

        let t = min(1, phaseTime / mergeDuration)
        let e = t * t * (3 - 2 * t)
        let spin = purpleSpin * (7.0 + 15.0 * e)
        let rad = max(0.012, mergeRadiusB * CGFloat(1 - e) * CGFloat(1 - e) + 0.012)

        mergeVisualBlue = CGPoint(
            x: purplePos.x + CGFloat(cos(Double(spin))) * rad,
            y: purplePos.y + CGFloat(sin(Double(spin))) * rad * 0.85
        )
        mergeVisualRed = CGPoint(
            x: purplePos.x + CGFloat(cos(Double(spin) + Double.pi * 0.92)) * rad,
            y: purplePos.y + CGFloat(sin(Double(spin) + Double.pi * 0.92)) * rad * 0.85
        )

        if (!bAlive && !rAlive) || bAlive == false && b.strength <= 0.01 && rAlive == false && r.strength <= 0.01 {
            cancelPurple()
            return
        }

        // Fingers must actually touch: abort if they drift apart during the convergence.
        if phaseTime < mergeDuration * 0.7, b.strength > 0.3, r.strength > 0.3 {
            let dNow = hypot(b.pos.x - r.pos.x, b.pos.y - r.pos.y)
            if dNow > mergeBreakDistance { cancelPurple(); return }
        }

        if phaseTime >= mergeDuration {
            // Fusion! Small internal burst.
            phase = .charged
            phaseTime = 0
            purpleCharge = 0
            hapticOut = 1
            flash = max(flash, 0.22)
            shake = max(shake, 0.25)
            rings.append(Ring(pos: purplePos, t: 0, delay: 0, maxR: 0.24, thick: 0.07, color: purpleColor, strength: 1.0))
            rings.append(Ring(pos: purplePos, t: 0, delay: 0.03, maxR: 0.16, thick: 0.09, color: whiteColor, strength: 0.8))
            spawnBurst(at: purplePos, count: 18, speedRange: 0.35...0.95, lifeRange: 0.25...0.5,
                       colors: [purpleColor, blueColor, redColor, whiteColor], radius: 0.009)
        }
    }

    private func updateCharged(dt: Float, asp: CGFloat) {
        phaseTime += dt
        let b = blue[purpleBlueSlot]
        let r = red[purpleRedSlot]
        let bAlive = handSlots[purpleBlueSlot].seenAgo < 0.35 || b.strength > 0.25
        let rAlive = handSlots[purpleRedSlot].seenAgo < 0.35 || r.strength > 0.25

        // If the hand(s) disappear entirely — the sphere fizzles out.
        if !bAlive || !rAlive {
            cancelPurple()
            return
        }
        // Fingers pulled far apart — fusion breaks.
        if b.strength > 0.25 && r.strength > 0.25 {
            let d = hypot(b.pos.x - r.pos.x, b.pos.y - r.pos.y)
            if d > mergeBreakDistance {
                cancelPurple()
                return
            }
        }

        // Anchor target: midpoint of both fingers if visible, otherwise keep relative offset to the visible one.
        let target: CGPoint
        if b.strength > 0.15 && r.strength > 0.15 {
            target = CGPoint(x: (b.pos.x + r.pos.x) * 0.5, y: (b.pos.y + r.pos.y) * 0.5)
            mergeHalfOffset = CGVector(dx: (b.pos.x - r.pos.x) * 0.5, dy: (b.pos.y - r.pos.y) * 0.5)
        } else if b.strength > 0.15 {
            target = CGPoint(x: b.pos.x - mergeHalfOffset.dx, y: b.pos.y - mergeHalfOffset.dy)
        } else if r.strength > 0.15 {
            target = CGPoint(x: r.pos.x + mergeHalfOffset.dx, y: r.pos.y + mergeHalfOffset.dy)
        } else {
            target = purplePos
        }

        let prev = purplePos
        let k = CGFloat(1 - exp(-dt * 26))
        purplePos.x += (target.x - prev.x) * k
        purplePos.y += (target.y - prev.y) * k

        let rawVel = CGVector(dx: (purplePos.x - prev.x) / CGFloat(dt), dy: (purplePos.y - prev.y) / CGFloat(dt))
        let vk = CGFloat(1 - exp(-dt * 20))
        purpleVel.dx += (rawVel.dx - purpleVel.dx) * vk
        purpleVel.dy += (rawVel.dy - purpleVel.dy) * vk

        purpleCharge = min(1, purpleCharge + dt / chargeDuration)

        // Throw detection: a sharp hand flick while the purple sphere is charged.
        let speed = hypot(purpleVel.dx, purpleVel.dy)
        let palmSpeed = max(hypot(handSlots[purpleBlueSlot].palmVel.dx, handSlots[purpleBlueSlot].palmVel.dy),
                            hypot(handSlots[purpleRedSlot].palmVel.dx, handSlots[purpleRedSlot].palmVel.dy))
        let effectiveSpeed = max(speed, palmSpeed * 0.85)
        // Flick: sharp hand flick OR sudden straightening of the charged fingers.
        let extSpeed = max(abs(blue[purpleBlueSlot].vel.dx) + abs(blue[purpleBlueSlot].vel.dy),
                           abs(red[purpleRedSlot].vel.dx) + abs(red[purpleRedSlot].vel.dy))
        if phaseTime > 0.14 && purpleCharge > 0.05 && (effectiveSpeed > throwSpeedThreshold || extSpeed > 2.2) {
            // Direction comes from the straightened finger itself.
            let aimHand = blue[purpleBlueSlot].strength >= red[purpleRedSlot].strength ? purpleBlueSlot : purpleRedSlot
            let hs = handSlots[aimHand]
            var dir = hs.aim
            let dl = hypot(dir.dx, dir.dy)
            if dl < 0.01 { dir = CGVector(dx: 0, dy: -1) } else { dir = CGVector(dx: dir.dx / dl, dy: dir.dy / dl) }
            // Finger pointing into the screen (toward the wall) => fly toward the vanishing point and shrink.
            let away = hs.aimForeshorten
            if away > 0.22 {
                let vp = CGPoint(x: asp * 0.5, y: 0.5)
                let tx = vp.x - purplePos.x, ty = vp.y - purplePos.y
                let tl = max(0.001, hypot(tx, ty))
                let blend = away * 0.72
                dir = CGVector(dx: dir.dx * (1 - blend) + tx / tl * blend,
                               dy: dir.dy * (1 - blend) + ty / tl * blend)
                let nl = max(0.01, hypot(dir.dx, dir.dy))
                dir = CGVector(dx: dir.dx / nl, dy: dir.dy / nl)
            }
            launchProjectile(direction: dir, speed: max(effectiveSpeed, 1.7), asp: asp, away: away)
        }
    }

    private func launchProjectile(direction: CGVector, speed: CGFloat, asp: CGFloat, away: CGFloat = 0) {
        phase = .flying
        phaseTime = 0
        hapticOut = 2
        projectilePos = purplePos
        let launchSpeed = min(max(Float(speed) * 1.12, 1.85), 3.6)
        projectileVel = CGVector(dx: direction.dx * CGFloat(launchSpeed), dy: direction.dy * CGFloat(launchSpeed))
        projectileCharge = purpleCharge
        projectileDir = direction
        projectileAway = away
        flightStart = purplePos
        flightMaxDist = away > 0.22 ? CGFloat(0.085 + 0.10 * (1 - away)) : .greatestFiniteMagnitude
        trail.removeAll()
        flash = max(flash, 0.18)
        shake = max(shake, 0.45)
        rings.append(Ring(pos: purplePos, t: 0, delay: 0, maxR: 0.22, thick: 0.08, color: purpleColor, strength: 0.9))
        rings.append(Ring(pos: purplePos, t: 0, delay: 0.02, maxR: 0.14, thick: 0.1, color: whiteColor, strength: 0.6))
        spawnBurst(at: purplePos, count: 14, speedRange: 0.35...1.0, lifeRange: 0.2...0.42,
                   colors: [purpleColor, magentaColor, whiteColor], radius: 0.0085)
    }

    private func updateFlying(dt: Float, asp: CGFloat) {
        phaseTime += dt
        projectilePos.x += projectileVel.dx * CGFloat(dt)
        projectilePos.y += projectileVel.dy * CGFloat(dt)
        let drag = CGFloat(exp(-dt * 0.55))
        projectileVel.dx *= drag
        projectileVel.dy *= drag

        trail.append(TrailSample(pos: projectilePos, age: 0, size: max(0.35, projectileCharge)))
        if trail.count > 14 { trail.removeFirst() }

        // Sparks shed along the path (biased backwards).
        if particles.count < 70 && Float.random(in: 0...1) < dt * 150 {
            let back = 0.4 + Float.random(in: 0...1) * 0.6
            var vx = projectileVel.dx * CGFloat(back) * 0.35 + CGFloat.random(in: -0.35...0.35)
            var vy = projectileVel.dy * CGFloat(back) * 0.35 + CGFloat.random(in: -0.35...0.35)
            let p = CGPoint(x: projectilePos.x + CGFloat.random(in: -0.03...0.03), y: projectilePos.y + CGFloat.random(in: -0.03...0.03))
            vx *= -1; vy *= -1
            let col: SIMD3<Float> = Float.random(in: 0...1) < 0.4 ? whiteColor : (Float.random(in: 0...1) < 0.5 ? purpleColor : magentaColor)
            particles.append(Particle(
                pos: p, vel: CGVector(dx: vx, dy: vy),
                life: 0.28, maxLife: 0.28, radius: 0.011, color: col, drag: 1.8
            ))
        }

        let margin: CGFloat = -0.02
        let outOfBounds = projectilePos.x < margin || projectilePos.x > asp - margin || projectilePos.y < margin || projectilePos.y > 1 - margin
        let reachedWall = hypot(projectilePos.x - flightStart.x, projectilePos.y - flightStart.y) >= flightMaxDist
        if phaseTime >= flightMaxTime || outOfBounds || reachedWall {
            detonate(asp: asp)
        }
    }

    private func detonate(asp: CGFloat) {
        // Keep the explosion visible even if the projectile flew off-screen.
        let cx = min(max(projectilePos.x, 0.08), max(0.09, asp - 0.08))
        let cy = min(max(projectilePos.y, 0.10), 0.90)
        blastPos = CGPoint(x: cx, y: cy)

        phase = .blast
        phaseTime = 0
        hapticOut = 3
        flash = 1.0
        shake = 1.0

        rings.append(Ring(pos: blastPos, t: 0, delay: 0, maxR: 0.80, thick: 0.050, color: purpleColor, strength: 1.6))
        rings.append(Ring(pos: blastPos, t: 0, delay: 0.04, maxR: 0.50, thick: 0.065, color: whiteColor, strength: 1.3))
        rings.append(Ring(pos: blastPos, t: 0, delay: 0.10, maxR: 1.25, thick: 0.032, color: violetColor, strength: 1.0))
        rings.append(Ring(pos: blastPos, t: 0, delay: 0.18, maxR: 1.05, thick: 0.022, color: blueColor, strength: 0.55))
        rings.append(Ring(pos: blastPos, t: 0, delay: 0.24, maxR: 0.70, thick: 0.030, color: magentaColor, strength: 0.7))

        spawnBurst(at: blastPos, count: 56, speedRange: 0.45...2.3, lifeRange: 0.35...0.85,
                   colors: [purpleColor, violetColor, magentaColor, whiteColor, blueColor], radius: 0.013)
    }

    private func updateBlast(dt: Float) {
        phaseTime += dt
        // Lingering embers.
        if particles.count < 75 && phaseTime < 0.5 && Float.random(in: 0...1) < dt * 90 {
            let ang = CGFloat.random(in: 0...(2 * .pi))
            let dist = CGFloat.random(in: 0.05...0.22)
            let p = CGPoint(x: blastPos.x + cos(ang) * dist, y: blastPos.y + sin(ang) * dist)
            particles.append(Particle(
                pos: p,
                vel: CGVector(dx: cos(ang) * 0.25, dy: sin(ang) * 0.25 - 0.1),
                life: 0.55, maxLife: 0.55, radius: 0.012,
                color: Float.random(in: 0...1) < 0.5 ? violetColor : magentaColor, drag: 1.2
            ))
        }
        if phaseTime >= blastDuration {
            phase = .none
            phaseTime = 0
            purpleCharge = 0
            cooldown = 0.30
        }
    }

    private func cancelPurple() {
        let p = purplePos
        let had = purpleCharge
        phase = .none
        phaseTime = 0
        purpleCharge = 0
        purpleVel = .zero
        cooldown = 0.15
        if had > 0.15 {
            spawnBurst(at: p, count: 12, speedRange: 0.2...0.6, lifeRange: 0.2...0.4,
                       colors: [purpleColor, magentaColor], radius: 0.008)
            rings.append(Ring(pos: p, t: 0, delay: 0, maxR: 0.18, thick: 0.09, color: purpleColor, strength: 0.5))
        }
    }

    // MARK: - Particles & helpers

    private func spawnBurst(at c: CGPoint, count: Int, speedRange: ClosedRange<CGFloat>, lifeRange: ClosedRange<Float>, colors: [SIMD3<Float>], radius: Float) {
        for _ in 0..<count {
            if particles.count >= 140 { break }
            let ang = CGFloat.random(in: 0...(2 * .pi))
            let speed = CGFloat.random(in: speedRange)
            let life = Float.random(in: lifeRange)
            let col = colors[Int.random(in: 0..<colors.count)]
            particles.append(Particle(
                pos: CGPoint(x: c.x + cos(ang) * 0.02, y: c.y + sin(ang) * 0.02),
                vel: CGVector(dx: cos(ang) * speed, dy: sin(ang) * speed),
                life: life, maxLife: life,
                radius: radius * Float.random(in: 0.6...1.3),
                color: col,
                drag: 1.9
            ))
        }
    }

    private func updateParticles(dt: Float) {
        var i = 0
        while i < particles.count {
            particles[i].pos.x += particles[i].vel.dx * CGFloat(dt)
            particles[i].pos.y += particles[i].vel.dy * CGFloat(dt)
            let d = CGFloat(exp(-Double(particles[i].drag) * Double(dt)))
            particles[i].vel.dx *= d
            particles[i].vel.dy *= d
            particles[i].life -= dt
            if particles[i].life <= 0 {
                particles.remove(at: i)
            } else {
                i += 1
            }
        }
    }

    private func mix(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ t: Float) -> SIMD3<Float> {
        a + (b - a) * t
    }

    private static func stepAnchor(_ a: inout Anchor, raw: CGPoint?, dt: Float) {
        if let raw = raw {
            a.active = true
            let prev = a.pos
            a.target = raw
            let dist = hypot(raw.x - a.pos.x, raw.y - a.pos.y)
            let speed = Float(dist) / max(dt, 0.001)
            // Adaptive low-pass: steady when the hand is still, responsive on fast motion.
            let cutoff = min(34, 10 + speed * 16)
            let k = CGFloat(1 - exp(-dt * cutoff))
            if a.strength < 0.03 {
                a.pos = raw
            } else {
                a.pos.x += (raw.x - a.pos.x) * k
                a.pos.y += (raw.y - a.pos.y) * k
            }
            let v = CGVector(dx: (a.pos.x - prev.x) / CGFloat(max(dt, 0.001)), dy: (a.pos.y - prev.y) / CGFloat(max(dt, 0.001)))
            a.vel.dx = a.vel.dx * 0.55 + v.dx * 0.45
            a.vel.dy = a.vel.dy * 0.55 + v.dy * 0.45
            a.strength = min(1, a.strength + dt / 0.09)
        } else {
            a.active = false
            a.strength = max(0, a.strength - dt / 0.26)
            // Coast a little along the last velocity so the orb doesn't jump on a dropped frame.
            let coast = CGFloat(dt) * 0.45
            a.pos.x += a.vel.dx * coast
            a.pos.y += a.vel.dy * coast
            let damp = CGFloat(exp(-Double(dt) * 10))
            a.vel.dx *= damp
            a.vel.dy *= damp
        }
    }

    private static func statusText(phase: Phase, charge: Float, blue: [Anchor], red: [Anchor],
                                   domainActive: Bool, domainHold: Float) -> String {
        if domainActive { return "領域展開 · 無量空処 — Unlimited Void" }
        switch phase {
        case .flying, .blast:
            return "Hollow Purple!"
        case .merging:
            return "Соединение…"
        case .charged:
            if charge < 0.15 { return "Сфера собрана — резко махни рукой, чтобы бросить" }
            return "Заряд \(Int(charge * 100))% — резко махни рукой вперёд!"
        case .none:
            break
        }
        let hasBlue = blue.contains { $0.active && $0.strength > 0.5 }
        let hasRed = red.contains { $0.active && $0.strength > 0.5 }
        if hasBlue && hasRed { return "Сведи указательный и средний пальцы вместе" }
        if hasBlue { return "Синяя сфера. Подними средний палец — красная" }
        if hasRed { return "Красная сфера. Подними указательный — синяя" }
        if domainHold > 0.1 { return "Домен раскрывается…" }
        return "Покажи указательный и средний пальцы · две открытые ладони — домен"
    }
}
