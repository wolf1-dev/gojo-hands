import Foundation
import MetalKit
import AVFoundation
import CoreVideo
import QuartzCore
import simd
import UIKit

/// Must match `Uniforms` in Shaders.metal.
struct Uniforms {
    var resTime: SIMD4<Float> // x: drawable width, y: drawable height, z: time, w: camera texture aspect
    var misc: SIMD4<Float>    // x: mirrored (0/1), y: camera valid (0/1), z: orb count, w: purple glow
    var flash: SIMD4<Float>   // x: flash, y: shake, z: mode (0 Gojo, 1 Avatar, 2 Iron Man), w: domain expansion amount
    var face: SIMD4<Float>    // x, y: face centre (top-left UV), z, w: face size; w == 0 when invalid
}

final class Renderer: NSObject, MTKViewDelegate {
    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let pipeline: MTLRenderPipelineState
    private let sampler: MTLSamplerState
    private var textureCache: CVMetalTextureCache?
    private let store: FrameStore
    private let sim = EffectsSimulator()
    private let avatarSim = AvatarSimulator()
    private let ironManSim = IronManSimulator()
    private let statusSink: (String) -> Void

    private var lastTime: CFTimeInterval = 0
    private var lastStatusTime: CFTimeInterval = 0
    private var lastStatus: String = ""
    private let impactLight = UIImpactFeedbackGenerator(style: .light)
    private let impactMedium = UIImpactFeedbackGenerator(style: .medium)
    private let impactHeavy = UIImpactFeedbackGenerator(style: .heavy)
    private let impactRigid = UIImpactFeedbackGenerator(style: .rigid)
    private let notify = UINotificationFeedbackGenerator()

    private func playHaptic(_ kind: Int) {
        let work = { [weak self] in
            guard let self = self else { return }
            switch kind {
            case 1: self.impactMedium.impactOccurred()
            case 2: self.impactRigid.impactOccurred()
            case 3: self.impactHeavy.impactOccurred(intensity: 1.0)
            case 4: self.notify.notificationOccurred(.success)
            default: break
            }
        }
        if Thread.isMainThread { work() } else { DispatchQueue.main.async(execute: work) }
    }

    init(device: MTLDevice, store: FrameStore, statusSink: @escaping (String) -> Void) {
        self.device = device
        self.store = store
        self.statusSink = statusSink
        self.commandQueue = device.makeCommandQueue()!

        let library = device.makeDefaultLibrary()!
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "fullscreenVertex")
        descriptor.fragmentFunction = library.makeFunction(name: "compositeFragment")
        descriptor.colorAttachments[0].pixelFormat = .bgra8Unorm
        self.pipeline = try! device.makeRenderPipelineState(descriptor: descriptor)

        let samplerDescriptor = MTLSamplerDescriptor()
        samplerDescriptor.minFilter = .linear
        samplerDescriptor.magFilter = .linear
        samplerDescriptor.sAddressMode = .clampToEdge
        samplerDescriptor.tAddressMode = .clampToEdge
        self.sampler = device.makeSamplerState(descriptor: samplerDescriptor)!

        super.init()

        var cache: CVMetalTextureCache?
        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &cache)
        self.textureCache = cache
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        guard let drawable = view.currentDrawable else { return }
        guard let passDescriptor = view.currentRenderPassDescriptor else { return }

        let now = CACurrentMediaTime()
        var dt = lastTime == 0 ? (1.0 / 60.0) : (now - lastTime)
        if dt > 0.1 { dt = 0.1 }
        if dt <= 0 { dt = 1.0 / 60.0 }
        lastTime = now
        let time = Float(now.truncatingRemainder(dividingBy: 3600.0))

        let drawableW = Float(view.drawableSize.width)
        let drawableH = Float(view.drawableSize.height)
        guard drawableW > 1, drawableH > 1 else { return }
        let screenAspect = drawableW / drawableH

        // Camera frame + hands.
        let snap = store.snapshot()
        defer { store.release(snap.buffer) }

        var camTexture: MTLTexture?
        var camAspect: Float = screenAspect
        var camValid: Float = 0
        if let buffer = snap.buffer, let cache = textureCache {
            let w = CVPixelBufferGetWidth(buffer)
            let h = CVPixelBufferGetHeight(buffer)
            var cvTexture: CVMetalTexture?
            let status = CVMetalTextureCacheCreateTextureFromImage(
                kCFAllocatorDefault, cache, buffer, nil, .bgra8Unorm, w, h, 0, &cvTexture
            )
            if status == kCVReturnSuccess, let cvTexture = cvTexture, let tex = CVMetalTextureGetTexture(cvTexture) {
                camTexture = tex
                camValid = 1
                camAspect = Float(w) / Float(max(h, 1))
            }
        }

        // Simulate (mode is chosen in the UI and stored in FrameStore).
        let frame: SimFrame
        switch snap.mode {
        case EffectMode.avatar.rawValue:
            frame = avatarSim.update(
                hands: snap.hands, imageAspect: snap.imageAspect, screenAspect: CGFloat(screenAspect),
                mirrored: snap.mirrored, time: time, dt: Float(dt)
            )
        case EffectMode.ironMan.rawValue:
            frame = ironManSim.update(
                hands: snap.hands, imageAspect: snap.imageAspect, screenAspect: CGFloat(screenAspect),
                mirrored: snap.mirrored, time: time, dt: Float(dt)
            )
        default:
            frame = sim.update(
                hands: snap.hands,
                imageAspect: snap.imageAspect,
                screenAspect: CGFloat(screenAspect),
                mirrored: snap.mirrored,
                time: time,
                dt: Float(dt)
            )
        }

        // Hint text (throttled).
        if frame.status != lastStatus && now - lastStatusTime > 0.09 {
            lastStatus = frame.status
            lastStatusTime = now
            let text = frame.status
            let sink = statusSink
            DispatchQueue.main.async {
                sink(text)
            }
        }

        // Tactile feedback.
        if frame.haptic != 0 {
            playHaptic(frame.haptic)
        }

        // Uniforms.
        let f = snap.face
        let faceVec: SIMD4<Float>
        if f.valid && f.size.width > 0.02 && f.size.height > 0.02 {
            let faceX = snap.mirrored ? 1 - f.center.x : f.center.x
            faceVec = SIMD4<Float>(Float(faceX), Float(f.center.y), Float(f.size.width), Float(f.size.height))
        } else {
            faceVec = SIMD4<Float>(0, 0, 0, 0)
        }
        var uniforms = Uniforms(
            resTime: SIMD4<Float>(drawableW, drawableH, time, camAspect),
            misc: SIMD4<Float>(snap.mirrored ? 1 : 0, camValid, Float(frame.orbs.count), frame.purpleGlow),
            flash: SIMD4<Float>(frame.flash, frame.shake, Float(snap.mode), frame.domain),
            face: faceVec
        )

        var orbs = frame.orbs
        if orbs.count > EffectsSimulator.maxOrbs {
            orbs = Array(orbs.prefix(EffectsSimulator.maxOrbs))
        }
        if orbs.isEmpty {
            orbs = [OrbGPU(posRadius: SIMD4<Float>(-10, -10, 0, 0), colorIntensity: SIMD4<Float>(0, 0, 0, 0), params: SIMD4<Float>(0, 0, 0, 0))]
        }

        guard let commandBuffer = commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: passDescriptor) else { return }

        encoder.setRenderPipelineState(pipeline)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 0)
        // Orb array is up to 96 * 48 = 4608 bytes, above Metal's 4 KB setFragmentBytes limit.
        let orbBytes = orbs.count * MemoryLayout<OrbGPU>.stride
        orbs.withUnsafeBytes { raw in
            if let base = raw.baseAddress, let orbBuf = device.makeBuffer(bytes: base, length: orbBytes, options: .storageModeShared) {
                encoder.setFragmentBuffer(orbBuf, offset: 0, index: 1)
            }
        }
        encoder.setFragmentTexture(camTexture, index: 0)
        encoder.setFragmentSamplerState(sampler, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
        commandBuffer.present(drawable)
        commandBuffer.commit()
    }
}
