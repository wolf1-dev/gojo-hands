import Foundation
import CoreGraphics
import simd

// MARK: - Shared helpers for the alternate effect modes

private func mapImagePoint(_ p: CGPoint, imageAspect: CGFloat, screenAspect: CGFloat, mirrored: Bool) -> CGPoint {
    let asp = max(screenAspect, 0.2)
    let imgAsp = max(imageAspect, 0.2)
    let rel = imgAsp / asp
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

private struct HandSlotMap {
    var slot: Int
    var palm: CGPoint
    var size: CGFloat
    var openness: CGFloat
    var aim: CGVector = CGVector(dx: 0, dy: -1)
    var tips: [CGPoint]
    var straights: [CGFloat]
    var valid: [Bool]

    var fingerIndices: [Int] { Array(tips.indices) }
}

private struct HandSlotTracker {
    var lastPalm: CGPoint = .zero
    var hasPalm: Bool = false
    var palmVel: CGVector = .zero
    var seenAgo: Float = 10
    var size: CGFloat = 0.18
    var openness: Float = 0
}

/// Maps up to two HandPose detections to stable slots and screen space for the alternate modes.
private final class HandMapper {
    var slots = [HandSlotTracker](repeating: HandSlotTracker(), count: 2)

    func map(hands: [HandPose], imageAspect: CGFloat, screenAspect: CGFloat, mirrored: Bool, dt: Float) -> [HandSlotMap] {
        var result: [HandSlotMap] = []
        var used = [Bool](repeating: false, count: 2)

        for h in hands where h.valid {
            let all = [h.thumb, h.index, h.middle, h.ring, h.little]
            guard all.contains(where: { $0.valid }) else { continue }
            let palm = mapImagePoint(h.palm, imageAspect: imageAspect, screenAspect: screenAspect, mirrored: mirrored)

            var best = -1
            var bestD: CGFloat = 0.55
            for s in 0..<2 where !used[s] {
                if slots[s].hasPalm {
                    let pred = CGPoint(x: slots[s].lastPalm.x + slots[s].palmVel.dx * 0.04,
                                       y: slots[s].lastPalm.y + slots[s].palmVel.dy * 0.04)
                    let d = hypot(palm.x - pred.x, palm.y - pred.y)
                    if d < bestD { bestD = d; best = s }
                }
            }
            if best < 0 {
                for s in 0..<2 where !used[s] { best = s; break }
            }
            if best < 0 { continue }
            used[best] = true

            if slots[best].hasPalm {
                let rawV = CGVector(dx: (palm.x - slots[best].lastPalm.x) / CGFloat(dt),
                                    dy: (palm.y - slots[best].lastPalm.y) / CGFloat(dt))
                let k = CGFloat(1 - exp(-dt * 14))
                slots[best].palmVel.dx += (rawV.dx - slots[best].palmVel.dx) * k
                slots[best].palmVel.dy += (rawV.dy - slots[best].palmVel.dy) * k
            }
            slots[best].lastPalm = palm
            slots[best].hasPalm = true
            slots[best].seenAgo = 0
            slots[best].size = h.size
            let ok = Float(1 - exp(-dt * 12))
            slots[best].openness += (Float(h.openness) - slots[best].openness) * ok

            var tips: [CGPoint] = []
            var straights: [CGFloat] = []
            var valid: [Bool] = []
            for f in all {
                if f.valid {
                    let t = mapImagePoint(f.tip, imageAspect: imageAspect, screenAspect: screenAspect, mirrored: mirrored)
                    let p = mapImagePoint(f.pip, imageAspect: imageAspect, screenAspect: screenAspect, mirrored: mirrored)
                    let m = mapImagePoint(f.mcp, imageAspect: imageAspect, screenAspect: screenAspect, mirrored: mirrored)
                    let chain = hypot(p.x - m.x, p.y - m.y) + hypot(t.x - p.x, t.y - p.y)
                    let straight = hypot(t.x - m.x, t.y - m.y) / max(chain, 0.0001)
                    tips.append(t)
                    straights.append(straight)
                    valid.append(true)
                } else {
                    tips.append(palm)
                    straights.append(0)
                    valid.append(false)
                }
            }
            // Palm aim: from wrist/palm toward the middle fingertip (follows the pointing direction).
            var aim = CGVector(dx: 0, dy: -1)
            if valid.count > 2 && valid[2] && valid[1] {
                let dx = tips[2].x - palm.x
                let dy = tips[2].y - palm.y
                let l = hypot(dx, dy)
                if l > 0.004 { aim = CGVector(dx: dx / l, dy: dy / l) }
            }
            result.append(HandSlotMap(slot: best, palm: palm, size: max(0.08, h.size), openness: h.openness,
                                      aim: aim, tips: tips, straights: straights, valid: valid))
            if result.count == 2 { break }
        }

        for s in 0..<2 where !used[s] {
            slots[s].seenAgo = min(10, slots[s].seenAgo + dt)
            let decay = CGFloat(exp(-dt * 6))
            slots[s].palmVel.dx *= decay
            slots[s].palmVel.dy *= decay
        }
        return result
    }
}

// MARK: - Avatar: elements on every finger + combinations

/// Each extended finger carries one of the four elements (plus lightning on the thumb).
/// Two or more fingers brought together fuse into a combination sphere that charges and launches
/// an element-specific projectile.
final class AvatarSimulator {
    // Finger indices: 0 thumb, 1 index, 2 middle, 3 ring, 4 little.
    static let elementNames = ["Молния", "Огонь", "Вода", "Воздух", "Земля"]
    static let elementKinds: [Float] = [9, 5, 6, 7, 8]
    static let elementColors: [SIMD3<Float>] = [
        SIMD3<Float>(0.98, 0.86, 0.25), // thumb: lightning
        SIMD3<Float>(1.00, 0.34, 0.05), // index: fire
        SIMD3<Float>(0.10, 0.56, 1.00), // middle: water
        SIMD3<Float>(0.62, 0.98, 0.90), // ring: air
        SIMD3<Float>(0.52, 0.92, 0.24)  // little: earth
    ]

    private struct ElemAnchor {
        var pos: CGPoint = .zero
        var vel: CGVector = .zero
        var strength: Float = 0
        var active: Bool = false
    }

    private struct ComboState {
        var active: Bool = false
        var mask: Int = 0
        var pos: CGPoint = .zero
        var charge: Float = 0
        var cooldown: Float = 0
    }

    private struct ComboDef {
        var name: String
        var colors: [SIMD3<Float>]
        var radius: Float
        var speed: Float
        var sparks: Float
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

    private struct Ring {
        var pos: CGPoint
        var t: Float = 0
        var delay: Float = 0
        var maxR: Float = 0.5
        var thick: Float = 0.05
        var color: SIMD3<Float> = .zero
        var strength: Float = 1
    }

    private struct Projectile {
        var pos: CGPoint
        var vel: CGVector
        var age: Float = 0
        var life: Float
        var color: SIMD3<Float>
        var colors: [SIMD3<Float>]
        var radius: Float
        var speedFactor: Float
        var name: String
        var sparkAcc: Float = 0
        var seed: Float
    }

    private let mapper = HandMapper()
    private var anchors = [[ElemAnchor]](repeating: [ElemAnchor](repeating: ElemAnchor(), count: 5), count: 2)
    private var combos = [ComboState](repeating: ComboState(), count: 2)
    private var projectiles: [Projectile] = []
    private var particles: [Particle] = []
    private var rings: [Ring] = []
    private var flash: Float = 0
    private var shake: Float = 0
    private var hapticOut: Int = 0
    private var timeAcc: Float = 0
    private let splash = SIMD3<Float>(0.96, 0.97, 1.0)

    private func popcount(_ x: Int) -> Int {
        var v = x, c = 0
        while v != 0 { c += v & 1; v >>= 1 }
        return c
    }

    private func comboDef(mask: Int) -> ComboDef {
        let fire = Self.elementColors[1], water = Self.elementColors[2], air = Self.elementColors[3], earth = Self.elementColors[4]
        let lightning = Self.elementColors[0]
        let core = mask & 30
        let coreCount = popcount(core)
        if core == 30 {
            return ComboDef(name: "Состояние Аватара", colors: [SIMD3(1.0, 0.82, 0.3), water, fire, SIMD3(1, 1, 1)], radius: 0.115, speed: 2.35, sparks: 190)
        }
        if coreCount >= 3 {
            return ComboDef(name: "Буря стихий", colors: [fire, water, earth, splash], radius: 0.095, speed: 2.15, sparks: 170)
        }
        if (mask & 1) != 0 {
            if (mask & 2) != 0 { return ComboDef(name: "Плазма", colors: [SIMD3(0.82, 0.45, 1.0), splash, SIMD3(1.0, 0.35, 0.8)], radius: 0.072, speed: 2.3, sparks: 150) }
            if (mask & 4) != 0 { return ComboDef(name: "Грозовая вода", colors: [water, lightning, SIMD3(0.75, 0.55, 1.0)], radius: 0.076, speed: 2.0, sparks: 150) }
            if (mask & 8) != 0 { return ComboDef(name: "Гром", colors: [lightning, SIMD3(0.7, 0.5, 1.0), splash], radius: 0.070, speed: 2.55, sparks: 210) }
            if (mask & 16) != 0 { return ComboDef(name: "Магнитный удар", colors: [earth, lightning, SIMD3(1.0, 0.8, 0.5)], radius: 0.080, speed: 1.95, sparks: 130) }
        }
        if core == 6 { return ComboDef(name: "Пар и молнии", colors: [splash, SIMD3(0.45, 0.85, 1.0), SIMD3(0.8, 0.7, 1.0)], radius: 0.082, speed: 2.2, sparks: 170) }
        if core == 10 { return ComboDef(name: "Огненный шторм", colors: [fire, SIMD3(1.0, 0.6, 0.1), SIMD3(1.0, 0.15, 0.05)], radius: 0.085, speed: 2.25, sparks: 190) }
        if core == 18 { return ComboDef(name: "Лава", colors: [SIMD3(1.0, 0.5, 0.08), fire, SIMD3(1.0, 0.85, 0.25)], radius: 0.090, speed: 1.85, sparks: 170) }
        if core == 12 { return ComboDef(name: "Лёд", colors: [splash, SIMD3(0.55, 0.9, 1.0), water], radius: 0.070, speed: 2.5, sparks: 140) }
        if core == 20 { return ComboDef(name: "Природа", colors: [earth, SIMD3(0.3, 0.9, 0.35), SIMD3(0.9, 1.0, 0.5)], radius: 0.078, speed: 1.95, sparks: 150) }
        if core == 24 { return ComboDef(name: "Песчаная буря", colors: [SIMD3(0.9, 0.74, 0.42), SIMD3(1.0, 0.88, 0.6), earth], radius: 0.095, speed: 1.8, sparks: 160) }
        // Fallback: mix the colours of all extended fingers.
        var cols: [SIMD3<Float>] = []
        for i in 0..<5 where (mask & (1 << i)) != 0 { cols.append(Self.elementColors[i]) }
        if cols.isEmpty { cols = [splash] }
        return ComboDef(name: "Слияние стихий", colors: cols + [splash], radius: 0.078, speed: 2.1, sparks: 150)
    }

    private static func stepAnchor(_ a: inout ElemAnchor, raw: CGPoint?, dt: Float) {
        if let raw = raw {
            a.active = true
            let prev = a.pos
            let dist = hypot(raw.x - a.pos.x, raw.y - a.pos.y)
            let speed = Float(dist) / max(dt, 0.001)
            let cutoff = min(38, 12 + speed * 18)
            let k = CGFloat(1 - exp(-dt * cutoff))
            if a.strength < 0.03 { a.pos = raw } else {
                a.pos.x += (raw.x - a.pos.x) * k
                a.pos.y += (raw.y - a.pos.y) * k
            }
            a.vel.dx = (a.pos.x - prev.x) / CGFloat(max(dt, 0.001))
            a.vel.dy = (a.pos.y - prev.y) / CGFloat(max(dt, 0.001))
            a.strength = min(1, a.strength + dt / 0.09)
        } else {
            a.active = false
            a.strength = max(0, a.strength - dt / 0.24)
            let damp = CGFloat(exp(-Double(dt) * 9))
            a.vel.dx *= damp
            a.vel.dy *= damp
        }
    }

    func update(hands: [HandPose], imageAspect: CGFloat, screenAspect: CGFloat, mirrored: Bool, time: Float, dt rawDt: Float) -> SimFrame {
        let dt = min(max(rawDt, 0.0001), 0.05)
        let asp = max(screenAspect, 0.2)
        timeAcc += dt
        let mapped = mapper.map(hands: hands, imageAspect: imageAspect, screenAspect: asp, mirrored: mirrored, dt: dt)

        hapticOut = 0
        flash *= exp(-dt * 4.5); if flash < 0.002 { flash = 0 }
        shake *= exp(-dt * 6.0); if shake < 0.002 { shake = 0 }

        // 1. Finger anchors with hysteresis.
        var rawTips = [[CGPoint?]](repeating: [CGPoint?](repeating: nil, count: 5), count: 2)
        for h in mapped {
            for f in 0..<5 {
                guard h.valid[f] else { continue }
                let onT: CGFloat = 0.72, offT: CGFloat = 0.60
                let threshold = anchors[h.slot][f].active ? offT : onT
                if h.straights[f] > threshold { rawTips[h.slot][f] = h.tips[f] }
            }
        }
        for s in 0..<2 {
            for f in 0..<5 { Self.stepAnchor(&anchors[s][f], raw: rawTips[s][f], dt: dt) }
        }

        // 2. Combination detection per hand slot.
        for s in 0..<2 {
            combos[s].cooldown = max(0, combos[s].cooldown - dt)
            var mask = 0
            var sumPos = CGPoint.zero
            var n: CGFloat = 0
            var minP = CGPoint(x: CGFloat.greatestFiniteMagnitude, y: CGFloat.greatestFiniteMagnitude)
            var maxP = CGPoint(x: -CGFloat.greatestFiniteMagnitude, y: -CGFloat.greatestFiniteMagnitude)
            for f in 0..<5 where anchors[s][f].strength > 0.4 {
                mask |= (1 << f)
                let p = anchors[s][f].pos
                sumPos.x += p.x; sumPos.y += p.y; n += 1
                minP.x = min(minP.x, p.x); minP.y = min(minP.y, p.y)
                maxP.x = max(maxP.x, p.x); maxP.y = max(maxP.y, p.y)
            }

            if popcount(mask) >= 2 && n > 0 {
                let centroid = CGPoint(x: sumPos.x / n, y: sumPos.y / n)
                let spread = hypot(maxP.x - minP.x, maxP.y - minP.y)
                let palm = mapper.slots[s].lastPalm
                let ps = hypot(mapper.slots[s].palmVel.dx, mapper.slots[s].palmVel.dy)
                if combos[s].active && combos[s].mask == mask {
                    let k = CGFloat(1 - exp(-dt * 24))
                    combos[s].pos.x += (centroid.x - combos[s].pos.x) * k
                    combos[s].pos.y += (centroid.y - combos[s].pos.y) * k
                    if spread > 0.62 {
                        combos[s].active = false
                        combos[s].charge = 0
                    } else {
                        combos[s].charge = min(1, combos[s].charge + dt / 0.72)
                        // Direction: palm flick, otherwise outward from palm through the fingers.
                        var dir = CGVector(dx: 0, dy: -1)
                        if ps > 1.15 {
                            dir = CGVector(dx: mapper.slots[s].palmVel.dx / ps, dy: mapper.slots[s].palmVel.dy / ps)
                        } else {
                            let dx = combos[s].pos.x - palm.x
                            let dy = combos[s].pos.y - palm.y
                            let d = hypot(dx, dy)
                            if d > 0.03 { dir = CGVector(dx: dx / d, dy: dy / d) }
                        }
                        if combos[s].charge >= 1 || (primed(s) && ps > 1.25) {
                            launchCombo(slot: s, def: comboDef(mask: mask), dir: dir, asp: asp)
                        }
                    }
                } else if combos[s].cooldown <= 0 && spread < 0.55 && popcount(mask) >= 2 {
                    combos[s].active = true
                    combos[s].mask = mask
                    combos[s].pos = centroid
                    combos[s].charge = 0
                } else {
                    combos[s].active = false
                    combos[s].charge = 0
                }
            } else {
                combos[s].active = false
                combos[s].mask = 0
                combos[s].charge = 0
            }
        }

        // 3. Update projectiles.
        var pi = 0
        while pi < projectiles.count {
            projectiles[pi].age += dt
            projectiles[pi].pos.x += projectiles[pi].vel.dx * CGFloat(dt)
            projectiles[pi].pos.y += projectiles[pi].vel.dy * CGFloat(dt)
            let drag = CGFloat(exp(-dt * 0.35))
            projectiles[pi].vel.dx *= drag
            projectiles[pi].vel.dy *= drag
            let p = projectiles[pi]
            // Sparks shed along the path.
            projectiles[pi].sparkAcc += dt * p.speedFactor * 70
            while projectiles[pi].sparkAcc >= 1 && particles.count < 130 {
                projectiles[pi].sparkAcc -= 1
                let ang = CGFloat.random(in: 0...(2 * .pi))
                let sp = CGFloat.random(in: 0.08...0.5)
                let col = p.colors[Int.random(in: 0..<p.colors.count)]
                particles.append(Particle(
                    pos: CGPoint(x: p.pos.x + CGFloat.random(in: -0.025...0.025), y: p.pos.y + CGFloat.random(in: -0.025...0.025)),
                    vel: CGVector(dx: cos(ang) * sp + p.vel.dx * 0.12, dy: sin(ang) * sp + p.vel.dy * 0.12),
                    life: 0.34, maxLife: 0.34,
                    radius: p.radius * Float.random(in: 0.11...0.22), color: col, drag: 1.7
                ))
            }
            let margin: CGFloat = -0.03
            let out = p.pos.x < margin || p.pos.x > asp - margin || p.pos.y < margin || p.pos.y > 1 - margin
            if p.age >= p.life || out {
                detonate(p, asp: asp)
                projectiles.remove(at: pi)
            } else {
                pi += 1
            }
        }

        // 4. Ambient element sparks + particle simulation.
        if particles.count < 110 {
            for s in 0..<2 {
                for f in 0..<5 where anchors[s][f].strength > 0.35 {
                    if Float.random(in: 0...1) < dt * 26 {
                        let a = anchors[s][f]
                        let ang = CGFloat.random(in: 0...(2 * .pi))
                        let dist = CGFloat.random(in: 0.018...0.04)
                        let col = Self.elementColors[f]
                        particles.append(Particle(
                            pos: CGPoint(x: a.pos.x + cos(ang) * dist, y: a.pos.y + sin(ang) * dist),
                            vel: CGVector(dx: cos(ang) * 0.22 + a.vel.dx * 0.15, dy: sin(ang) * 0.22 + a.vel.dy * 0.15 - 0.12),
                            life: 0.36, maxLife: 0.36,
                            radius: Float.random(in: 0.004...0.008),
                            color: Float.random(in: 0...1) < 0.3 ? splash : col, drag: 1.5
                        ))
                    }
                }
            }
        }
        var idx = 0
        while idx < particles.count {
            particles[idx].pos.x += particles[idx].vel.dx * CGFloat(dt)
            particles[idx].pos.y += particles[idx].vel.dy * CGFloat(dt)
            let d = CGFloat(exp(-Double(particles[idx].drag) * Double(dt)))
            particles[idx].vel.dx *= d
            particles[idx].vel.dy *= d
            particles[idx].life -= dt
            if particles[idx].life <= 0 { particles.remove(at: idx) } else { idx += 1 }
        }
        for i in rings.indices { rings[i].t += dt }
        rings.removeAll { ($0.t - $0.delay) > 0.9 }

        // 5. Build render list.
        var orbs: [OrbGPU] = []
        orbs.reserveCapacity(EffectsSimulator.maxOrbs)
        func push(_ c: CGPoint, _ radius: Float, _ col: SIMD3<Float>, _ intensity: Float, _ kind: Float, _ phase: Float, _ a: Float = 0, _ b: Float = 0) {
            if orbs.count >= EffectsSimulator.maxOrbs || intensity <= 0.001 || radius <= 0.0004 { return }
            orbs.append(OrbGPU(
                posRadius: SIMD4<Float>(Float(c.x / asp), Float(c.y), radius, 0),
                colorIntensity: SIMD4<Float>(col.x, col.y, col.z, intensity),
                params: SIMD4<Float>(kind, phase, a, b)
            ))
        }

        // Individual element orbs on fingertips.
        for s in 0..<2 {
            for f in 0..<5 {
                let a = anchors[s][f]
                guard a.strength > 0.01 else { continue }
                let inCombo = combos[s].active && ((combos[s].mask & (1 << f)) != 0)
                let rad: Float = 0.027 * (0.55 + 0.45 * a.strength) * (inCombo ? 0.72 : 1.0)
                let pulse: Float = 1 + 0.06 * sin(time * 9.0 + Float(f) * 1.7 + Float(s) * 2.0)
                let col = Self.elementColors[f]
                push(a.pos, rad * pulse, col, 1.1 * a.strength, Self.elementKinds[f], Float(f) * 1.3 + Float(s) * 2.4)
                if f == 0 || f == 1 {
                    // Extra flickering halo for lightning and fire.
                    push(a.pos, rad * 1.55, col, 0.28 * a.strength, 4, time * 22.0 + Float(f))
                }
            }
        }

        // Combination cores + arcs between the fingers feeding them.
        for s in 0..<2 where combos[s].active {
            let def = comboDef(mask: combos[s].mask)
            let c = combos[s].pos
            let ch = combos[s].charge
            let main = def.colors[0]
            let pulse: Float = 1 + 0.05 * sin(time * (16 + ch * 20))
            let rad = def.radius * (0.55 + 0.45 * ch) * pulse
            push(c, rad, main, 0.9 + 1.0 * ch, 1, ch * 6.0 + time * 0.5, ch, 0.3)
            // Inward-streaming motes between fingers and the core.
            for f in 0..<5 where (combos[s].mask & (1 << f)) != 0 {
                let p = anchors[s][f].pos
                let dx = c.x - p.x, dy = c.y - p.y
                let segs = 7
                for k in 1..<segs {
                    let t = CGFloat(k) / CGFloat(segs)
                    let wob = CGFloat(sin(Double(t) * 10.0 - Double(time) * 14.0 + Double(f))) * 0.012
                    let nx = -dy, ny = dx
                    let len = max(hypot(nx, ny), 0.001)
                    let pos = CGPoint(x: p.x + dx * t + nx / len * wob, y: p.y + dy * t + ny / len * wob)
                    let flick = 0.55 + 0.45 * Float(sin(Double(time) * 33.0 + Double(k + f)))
                    push(pos, 0.009, Self.elementColors[f], 0.95 * flick * (0.4 + 0.6 * ch), 4, time * 18.0 + Float(k + f))
                }
            }
            if ch > 0.25 {
                rings.append(Ring(pos: c, t: 0, delay: 0, maxR: Float(Float(def.radius) * 2.4), thick: 0.10, color: main, strength: 0.28 * ch))
            }
        }

        // Projectiles.
        for p in projectiles {
            let prog = min(1, p.age / max(p.life, 0.001))
            let main = p.color
            let pulse: Float = 1 + 0.07 * sin(time * 28 + p.seed)
            push(p.pos, p.radius * pulse, main, 1.65, 2, p.seed * 6.0 + time * 2.0, 0.55 + 0.35 * (1 - prog), 0.75)
            push(p.pos, p.radius * 0.55, splash, 0.9, 2, p.seed * 6.0 + 1.0, 0.4, 0.35)
            // Short glowing tail samples.
            for k in 1...5 {
                let back = CGFloat(k) * 0.028
                let spd = max(hypot(p.vel.dx, p.vel.dy), 0.001)
                let tp = CGPoint(x: p.pos.x - p.vel.dx / spd * back, y: p.pos.y - p.vel.dy / spd * back)
                let f = Float(k) / 5.0
                let col = p.colors[Int((p.seed * 7 + Float(k)).truncatingRemainder(dividingBy: Float(p.colors.count)))]
                push(tp, p.radius * (0.72 - 0.5 * f), col, 0.95 * (1 - f), 4, p.seed + Float(k) * 0.6)
            }
        }

        for r in rings {
            let lt = r.t - r.delay
            if lt < 0 { continue }
            let prog = min(1, lt / 0.85)
            let e: Float = 1 - pow(1 - prog, 3)
            let radius = Float(0.025) + (Float(r.maxR) - 0.025) * e
            let thick = Float(r.thick) * (1 - prog * 0.5)
            push(r.pos, radius, r.color, r.strength * (1 - prog) * (1 - prog), 3, 0, thick)
        }
        for pt in particles {
            let k = max(0, pt.life / max(pt.maxLife, 0.0001))
            push(pt.pos, pt.radius * (0.45 + 0.55 * k), pt.color, 1.35 * k + 0.12, 4, Float(pt.pos.x) * 3.1 + Float(pt.pos.y) * 7.3)
        }

        // 6. Status hint.
        var status = "Avatar: каждый палец — стихия. Сведи два пальца — комбо"
        if combos[0].active || combos[1].active {
            let def = comboDef(mask: combos[0].active ? combos[0].mask : combos[1].mask)
            let ch = combos[0].active ? combos[0].charge : combos[1].charge
            status = "\(def.name) — заряд \(Int(ch * 100))% · махни рукой, чтобы запустить"
        } else if let p = projectiles.last {
            status = "\(p.name)!"
        }

        return SimFrame(orbs: orbs, purpleGlow: 0, flash: flash, shake: shake, status: status, domain: 0, haptic: hapticOut)
    }

    private func primed(_ s: Int) -> Bool {
        combos[s].charge > 0.18
    }

    private func launchCombo(slot s: Int, def: ComboDef, dir: CGVector, asp: CGFloat) {
        let c = combos[s].pos
        combos[s].active = false
        combos[s].cooldown = 0.55
        combos[s].charge = 0
        let speed = CGFloat(def.speed)
        projectiles.append(Projectile(
            pos: c, vel: CGVector(dx: dir.dx * speed, dy: dir.dy * speed),
            age: 0, life: 0.85, color: def.colors[0], colors: def.colors,
            radius: def.radius, speedFactor: def.sparks / 150.0, name: def.name,
            sparkAcc: 0, seed: Float.random(in: 0...100)
        ))
        hapticOut = def.name == "Состояние Аватара" ? 3 : 2
        flash = max(flash, def.name == "Состояние Аватара" ? 0.45 : 0.22)
        shake = max(shake, 0.45)
        rings.append(Ring(pos: c, t: 0, delay: 0, maxR: Float(def.radius) * 4.0, thick: 0.09, color: def.colors[0], strength: 1.1))
        rings.append(Ring(pos: c, t: 0, delay: 0.03, maxR: Float(def.radius) * 2.6, thick: 0.12, color: splash, strength: 0.8))
        spawnBurst(at: c, count: 22, speedRange: 0.3...1.0, lifeRange: 0.25...0.55, colors: def.colors, radius: 0.009 * def.radius / 0.08)
    }

    private func detonate(_ p: Projectile, asp: CGFloat) {
        let c = CGPoint(x: min(max(p.pos.x, 0.06), max(0.07, asp - 0.06)),
                        y: min(max(p.pos.y, 0.08), 0.92))
        let main = p.color
        rings.append(Ring(pos: c, t: 0, delay: 0, maxR: Float(p.radius) * 8.5, thick: 0.07, color: main, strength: 1.5))
        rings.append(Ring(pos: c, t: 0, delay: 0.04, maxR: Float(p.radius) * 5.5, thick: 0.10, color: splash, strength: 1.1))
        rings.append(Ring(pos: c, t: 0, delay: 0.10, maxR: Float(p.radius) * 11.0, thick: 0.045, color: p.colors.last ?? main, strength: 0.7))
        spawnBurst(at: c, count: 46, speedRange: 0.4...2.2, lifeRange: 0.3...0.8, colors: p.colors, radius: 0.010)
        flash = max(flash, 0.68)
        shake = max(shake, 0.75)
    }

    private func spawnBurst(at c: CGPoint, count: Int, speedRange: ClosedRange<CGFloat>, lifeRange: ClosedRange<Float>, colors: [SIMD3<Float>], radius: Float) {
        for _ in 0..<count {
            if particles.count >= 140 { break }
            let ang = CGFloat.random(in: 0...(2 * .pi))
            let speed = CGFloat.random(in: speedRange)
            let life = Float.random(in: lifeRange)
            let col = colors[Int.random(in: 0..<colors.count)]
            particles.append(Particle(
                pos: CGPoint(x: c.x + cos(ang) * 0.015, y: c.y + sin(ang) * 0.015),
                vel: CGVector(dx: cos(ang) * speed, dy: sin(ang) * speed),
                life: life, maxLife: life,
                radius: radius * Float.random(in: 0.6...1.3), color: col, drag: 1.8
            ))
        }
    }
}

// MARK: - Iron Man: palm repulsors, chest unibeam (helmet is drawn in the shader)

final class IronManSimulator {
    private struct PalmAnchor {
        var pos: CGPoint = .zero
        var vel: CGVector = .zero
        var strength: Float = 0
        var active: Bool = false
        var openHold: Float = 0
        var cooldown: Float = 0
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

    private struct Ring {
        var pos: CGPoint
        var t: Float = 0
        var delay: Float = 0
        var maxR: Float = 0.5
        var thick: Float = 0.05
        var color: SIMD3<Float> = .zero
        var strength: Float = 1
    }

    private struct Projectile {
        var pos: CGPoint
        var vel: CGVector
        var age: Float = 0
        var life: Float = 0.6
        var radius: Float = 0.065
        var sparkAcc: Float = 0
        var heavy: Bool = false
    }

    private let mapper = HandMapper()
    private var palms = [PalmAnchor](repeating: PalmAnchor(), count: 2)
    private var projectiles: [Projectile] = []
    private var particles: [Particle] = []
    private var rings: [Ring] = []
    private var flash: Float = 0
    private var shake: Float = 0
    private var hapticOut: Int = 0

    private var unibeamCharge: Float = 0
    private var unibeamPos = CGPoint.zero
    private var palmAim = [CGVector](repeating: CGVector(dx: 0, dy: -1), count: 2)
    private var unibeamCooldown: Float = 0
    private var beamTime: Float = 0
    private var beamOrigin = CGPoint.zero
    private var beamDir = CGVector(dx: 0, dy: -1)
    private let beamDuration: Float = 0.62

    private let cyan = SIMD3<Float>(0.42, 0.88, 1.0)
    private let hotCore = SIMD3<Float>(0.96, 0.98, 1.0)
    private let gold = SIMD3<Float>(1.0, 0.68, 0.22)

    private static func stepPalm(_ a: inout PalmAnchor, raw: CGPoint?, open: Bool, dt: Float) {
        if let raw = raw {
            let prev = a.pos
            if a.strength < 0.03 { a.pos = raw }
            let k = CGFloat(1 - exp(-dt * 24))
            a.pos.x += (raw.x - a.pos.x) * k
            a.pos.y += (raw.y - a.pos.y) * k
            let rawV = CGVector(dx: (a.pos.x - prev.x) / CGFloat(max(dt, 0.001)), dy: (a.pos.y - prev.y) / CGFloat(max(dt, 0.001)))
            let vk = CGFloat(1 - exp(-dt * 19))
            a.vel.dx += (rawV.dx - a.vel.dx) * vk
            a.vel.dy += (rawV.dy - a.vel.dy) * vk
            a.active = true
            a.strength = min(1, a.strength + dt / 0.12)
            if open { a.openHold = min(1, a.openHold + dt / 0.14) } else { a.openHold = max(0, a.openHold - dt / 0.10) }
        } else {
            a.active = false
            a.strength = max(0, a.strength - dt / 0.22)
            a.openHold = max(0, a.openHold - dt / 0.12)
            let damp = CGFloat(exp(-Double(dt) * 7))
            a.vel.dx *= damp
            a.vel.dy *= damp
        }
    }

    func update(hands: [HandPose], imageAspect: CGFloat, screenAspect: CGFloat, mirrored: Bool, time: Float, dt rawDt: Float) -> SimFrame {
        let dt = min(max(rawDt, 0.0001), 0.05)
        let asp = max(screenAspect, 0.2)
        let mapped = mapper.map(hands: hands, imageAspect: imageAspect, screenAspect: asp, mirrored: mirrored, dt: dt)

        hapticOut = 0
        flash *= exp(-dt * 4.5); if flash < 0.002 { flash = 0 }
        shake *= exp(-dt * 6.0); if shake < 0.002 { shake = 0 }
        unibeamCooldown = max(0, unibeamCooldown - dt)
        for s in 0..<2 { palms[s].cooldown = max(0, palms[s].cooldown - dt) }

        var rawPalm = [CGPoint?](repeating: nil, count: 2)
        var rawOpen = [Bool](repeating: false, count: 2)
        var rawAim = [CGVector](repeating: CGVector(dx: 0, dy: -1), count: 2)
        for h in mapped {
            rawPalm[h.slot] = h.palm
            rawOpen[h.slot] = h.openness > 0.30
            rawAim[h.slot] = h.aim
        }
        for s in 0..<2 {
            Self.stepPalm(&palms[s], raw: rawPalm[s], open: rawOpen[s], dt: dt)
            let kAim = CGFloat(1 - exp(-dt * 12))
            palmAim[s].dx += (rawAim[s].dx - palmAim[s].dx) * kAim
            palmAim[s].dy += (rawAim[s].dy - palmAim[s].dy) * kAim
        }

        // Palm repulsors: an open palm with a strong forward thrust fires.
        for s in 0..<2 {
            let p = palms[s]
            guard p.active && p.openHold > 0.35 && p.strength > 0.4 else { continue }
            let speed = hypot(p.vel.dx, p.vel.dy)
            if speed > 1.20 && p.cooldown <= 0 && beamTime <= 0 {
                palms[s].cooldown = 0.38
                // Direction follows where the palm/fingers point, swipe only pulls the trigger.
                let ax = palmAim[s].dx, ay = palmAim[s].dy
                let al = hypot(ax, ay)
                let dir = al > 0.05 ? CGVector(dx: ax / al, dy: ay / al) : CGVector(dx: p.vel.dx / speed, dy: p.vel.dy / speed)
                projectiles.append(Projectile(
                    pos: p.pos, vel: CGVector(dx: dir.dx * 2.9, dy: dir.dy * 2.9),
                    age: 0, life: 0.72, radius: 0.062, sparkAcc: 0, heavy: false
                ))
                hapticOut = 2
                flash = max(flash, 0.16)
                shake = max(shake, 0.22)
                rings.append(Ring(pos: p.pos, t: 0, delay: 0, maxR: 0.18, thick: 0.10, color: cyan, strength: 0.9))
                spawnBurst(at: p.pos, count: 12, speedRange: 0.25...0.8, lifeRange: 0.18...0.38)
            }
        }

        // Unibeam: both open palms held close together.
        let bothOpen = palms[0].active && palms[1].active && palms[0].openHold > 0.55 && palms[1].openHold > 0.55
        if beamTime <= 0 && unibeamCooldown <= 0 && bothOpen {
            let d = hypot(palms[0].pos.x - palms[1].pos.x, palms[0].pos.y - palms[1].pos.y)
            if d < 0.42 {
                let mid = CGPoint(x: (palms[0].pos.x + palms[1].pos.x) * 0.5, y: (palms[0].pos.y + palms[1].pos.y) * 0.5)
                if unibeamCharge <= 0 { unibeamPos = mid }
                let k = CGFloat(1 - exp(-dt * 18))
                unibeamPos.x += (mid.x - unibeamPos.x) * k
                unibeamPos.y += (mid.y - unibeamPos.y) * k
                unibeamCharge = min(1, unibeamCharge + dt / 1.15)
                if unibeamCharge >= 1 {
                    // Fire! Beam aimed toward the centre of the screen (visually "at the viewer").
                    let tx = asp * 0.5 - unibeamPos.x
                    let ty = 0.5 - unibeamPos.y
                    let len = hypot(tx, ty)
                    if len > 0.02 {
                        beamDir = CGVector(dx: tx / len, dy: ty / len)
                    } else {
                        beamDir = CGVector(dx: 0, dy: -1)
                    }
                    beamOrigin = unibeamPos
                    beamTime = beamDuration
                    unibeamCharge = 0
                    hapticOut = 3
                    flash = 1.0
                    shake = 1.0
                    rings.append(Ring(pos: beamOrigin, t: 0, delay: 0, maxR: 0.85, thick: 0.055, color: cyan, strength: 1.7))
                    rings.append(Ring(pos: beamOrigin, t: 0, delay: 0.05, maxR: 0.55, thick: 0.08, color: hotCore, strength: 1.3))
                    spawnBurst(at: beamOrigin, count: 34, speedRange: 0.4...1.6, lifeRange: 0.25...0.6)
                }
            } else {
                unibeamCharge = max(0, unibeamCharge - dt * 1.4)
            }
        } else if beamTime <= 0 {
            unibeamCharge = max(0, unibeamCharge - dt * 1.4)
        }

        // Beam lifetime.
        if beamTime > 0 {
            beamTime -= dt
            let prog = 1 - beamTime / beamDuration
            if particles.count < 120 {
                for _ in 0..<3 {
                    let along = CGFloat.random(in: 0.1...1.35)
                    let spread: CGFloat = 0.06
                    let p = CGPoint(x: beamOrigin.x + beamDir.dx * along + CGFloat.random(in: -spread...spread),
                                    y: beamOrigin.y + beamDir.dy * along + CGFloat.random(in: -spread...spread))
                    particles.append(Particle(
                        pos: p,
                        vel: CGVector(dx: CGFloat.random(in: -0.5...0.5) + beamDir.dx * 0.5,
                                      dy: CGFloat.random(in: -0.5...0.5) + beamDir.dy * 0.5),
                        life: 0.32, maxLife: 0.32, radius: Float.random(in: 0.005...0.012),
                        color: Float.random(in: 0...1) < 0.5 ? cyan : hotCore, drag: 2.2
                    ))
                }
            }
            _ = prog
            if beamTime <= 0 { unibeamCooldown = 1.1 }
        }

        // Projectiles.
        var pi = 0
        while pi < projectiles.count {
            projectiles[pi].age += dt
            projectiles[pi].pos.x += projectiles[pi].vel.dx * CGFloat(dt)
            projectiles[pi].pos.y += projectiles[pi].vel.dy * CGFloat(dt)
            let p = projectiles[pi]
            projectiles[pi].sparkAcc += dt * 80
            while projectiles[pi].sparkAcc >= 1 && particles.count < 120 {
                projectiles[pi].sparkAcc -= 1
                let ang = CGFloat.random(in: 0...(2 * .pi))
                let sp = CGFloat.random(in: 0.1...0.5)
                particles.append(Particle(
                    pos: CGPoint(x: p.pos.x + CGFloat.random(in: -0.02...0.02), y: p.pos.y + CGFloat.random(in: -0.02...0.02)),
                    vel: CGVector(dx: cos(ang) * sp - p.vel.dx * 0.1, dy: sin(ang) * sp - p.vel.dy * 0.1),
                    life: 0.3, maxLife: 0.3, radius: Float.random(in: 0.006...0.012),
                    color: Float.random(in: 0...1) < 0.4 ? hotCore : cyan, drag: 1.9
                ))
            }
            let margin: CGFloat = -0.03
            let out = p.pos.x < margin || p.pos.x > asp - margin || p.pos.y < margin || p.pos.y > 1 - margin
            if p.age >= p.life || out {
                detonate(p, asp: asp)
                projectiles.remove(at: pi)
            } else { pi += 1 }
        }

        // Particles / rings.
        var idx = 0
        while idx < particles.count {
            particles[idx].pos.x += particles[idx].vel.dx * CGFloat(dt)
            particles[idx].pos.y += particles[idx].vel.dy * CGFloat(dt)
            let d = CGFloat(exp(-Double(particles[idx].drag) * Double(dt)))
            particles[idx].vel.dx *= d; particles[idx].vel.dy *= d
            particles[idx].life -= dt
            if particles[idx].life <= 0 { particles.remove(at: idx) } else { idx += 1 }
        }
        for i in rings.indices { rings[i].t += dt }
        rings.removeAll { ($0.t - $0.delay) > 0.9 }

        // Build render list.
        var orbs: [OrbGPU] = []
        orbs.reserveCapacity(EffectsSimulator.maxOrbs)
        func push(_ c: CGPoint, _ radius: Float, _ col: SIMD3<Float>, _ intensity: Float, _ kind: Float, _ phase: Float, _ a: Float = 0, _ b: Float = 0) {
            if orbs.count >= EffectsSimulator.maxOrbs || intensity <= 0.001 || radius <= 0.0004 { return }
            orbs.append(OrbGPU(
                posRadius: SIMD4<Float>(Float(c.x / asp), Float(c.y), radius, 0),
                colorIntensity: SIMD4<Float>(col.x, col.y, col.z, intensity),
                params: SIMD4<Float>(kind, phase, a, b)
            ))
        }

        // Repulsors on open palms.
        for s in 0..<2 {
            let p = palms[s]
            guard p.strength > 0.01 else { continue }
            let on = p.active && p.openHold > 0.2
            let level = on ? p.openHold : 0
            let rad: Float = 0.050 * (0.7 + 0.3 * p.strength) * (0.6 + 0.4 * level)
            push(p.pos, rad, cyan, (0.55 + 0.75 * level) * p.strength, 10, time * 1.6, 0.25 + 0.4 * level, 0.4)
            if on {
                push(p.pos, rad * 2.0, cyan, 0.22 * level, 3, 0, 0.055)
            }
        }

        // Unibeam charge / beam.
        if unibeamCharge > 0.01 {
            let c = unibeamPos
            let ch = unibeamCharge
            push(c, 0.045 + 0.095 * ch, cyan, 0.9 + 1.1 * ch, 10, time * 2.2, 0.5 + 0.5 * ch, 0.8)
            push(c, 0.030 + 0.030 * ch, hotCore, 1.1 * ch, 4, time * 16.0)
            if ch > 0.2 && (Int(time * 20) % 3 == 0) {
                rings.append(Ring(pos: c, t: 0, delay: 0, maxR: Float(0.10 + 0.16 * ch), thick: 0.09, color: cyan, strength: 0.35 * ch))
            }
        }
        if beamTime > 0 {
            let prog = 1 - beamTime / beamDuration
            let grow = min(1, prog * 6)
            let dir = beamDir
            let origin = beamOrigin
            push(origin, 0.11 + 0.05 * sin(time * 30), hotCore, 2.4 * grow, 10, time * 3, 1.0, 1.0)
            push(origin, 0.24 * grow, cyan, 1.2 * grow, 2, time * 5, 0.9, 0.8)
            // Chain of overlapping orbs forms the beam.
            let count = 8
            for k in 0..<count {
                let t = CGFloat(k) / CGFloat(count - 1)
                let along = 0.02 + t * 1.35
                let p = CGPoint(x: origin.x + dir.dx * along, y: origin.y + dir.dy * along)
                let taper: Float = 1.0 - 0.55 * Float(t)
                let wob: Float = 1 + 0.08 * sin(time * 38 + Float(k))
                push(p, 0.105 * taper * grow * wob, cyan, 1.55 * grow * taper, 2, time * 4 + Float(k), 0.8, 0.9)
                push(p, 0.050 * taper * grow, hotCore, 1.4 * grow * taper, 2, time * 4 + Float(k) + 0.5, 0.5, 0.5)
            }
        }

        // Projectiles.
        for p in projectiles {
            let prog = min(1, p.age / max(p.life, 0.001))
            let pulse: Float = 1 + 0.06 * sin(time * 30)
            push(p.pos, p.radius * pulse * (1 + 0.15 * prog), cyan, 1.6, 2, time * 4, 0.6, 0.65)
            push(p.pos, p.radius * 0.52, hotCore, 1.0, 2, time * 4 + 1.0, 0.35, 0.3)
        }

        for r in rings {
            let lt = r.t - r.delay
            if lt < 0 { continue }
            let prog = min(1, lt / 0.8)
            let e: Float = 1 - pow(1 - prog, 3)
            let radius = Float(0.025) + (Float(r.maxR) - 0.025) * e
            let thick = Float(r.thick) * (1 - prog * 0.5)
            push(r.pos, radius, r.color, r.strength * (1 - prog) * (1 - prog), 3, 0, thick)
        }
        for pt in particles {
            let k = max(0, pt.life / max(pt.maxLife, 0.0001))
            push(pt.pos, pt.radius * (0.45 + 0.55 * k), pt.color, 1.3 * k + 0.12, 4, Float(pt.pos.x) * 3.1 + Float(pt.pos.y) * 7.3)
        }

        // Status.
        var status = "Iron Man: раскрой ладонь — репульсор · резко толкни ладонью — выстрел"
        if beamTime > 0 {
            status = "ЮНИБИМ!"
        } else if unibeamCharge > 0.02 {
            status = "Заряжаю ЮНИБИМ… \(Int(unibeamCharge * 100))%"
        } else if bothOpen {
            status = "Сведи две открытые ладони вместе — ЮНИБИМ"
        } else if rawOpen.contains(true) {
            status = "Репульсор заряжен — резко толкни ладонь вперёд"
        }

        return SimFrame(orbs: orbs, purpleGlow: 0, flash: flash, shake: shake, status: status, domain: 0, haptic: hapticOut)
    }

    private func detonate(_ p: Projectile, asp: CGFloat) {
        let c = CGPoint(x: min(max(p.pos.x, 0.06), max(0.07, asp - 0.06)),
                        y: min(max(p.pos.y, 0.08), 0.92))
        rings.append(Ring(pos: c, t: 0, delay: 0, maxR: 0.50, thick: 0.07, color: cyan, strength: 1.4))
        rings.append(Ring(pos: c, t: 0, delay: 0.03, maxR: 0.30, thick: 0.10, color: hotCore, strength: 1.1))
        rings.append(Ring(pos: c, t: 0, delay: 0.08, maxR: 0.72, thick: 0.04, color: gold, strength: 0.5))
        spawnBurst(at: c, count: 34, speedRange: 0.35...1.6, lifeRange: 0.25...0.65)
        flash = max(flash, 0.55)
        shake = max(shake, 0.6)
    }

    private func spawnBurst(at c: CGPoint, count: Int, speedRange: ClosedRange<CGFloat>, lifeRange: ClosedRange<Float>) {
        let colors = [cyan, hotCore, gold]
        for _ in 0..<count {
            if particles.count >= 130 { break }
            let ang = CGFloat.random(in: 0...(2 * .pi))
            let speed = CGFloat.random(in: speedRange)
            let life = Float.random(in: lifeRange)
            particles.append(Particle(
                pos: CGPoint(x: c.x + cos(ang) * 0.015, y: c.y + sin(ang) * 0.015),
                vel: CGVector(dx: cos(ang) * speed, dy: sin(ang) * speed),
                life: life, maxLife: life, radius: Float.random(in: 0.006...0.013),
                color: colors[Int.random(in: 0..<colors.count)], drag: 1.8
            ))
        }
    }
}
