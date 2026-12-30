import Foundation
import Vision
import CoreImage
import CoreML
import Accelerate

/// Нейро-детектор кисти на CoreML (HaMeR / fasthamer `hamer_params.mlmodelc`).
///
/// Модель получает кроп руки 192x144 (RGB, ImageNet-нормализация) и выдаёт
/// `cam`, `global_orient`, `hand_pose`, `betas`. Ниже — кинематический разбор
/// MANO-суставов в 3D, проекция в кадр и привязка к точке запястья Vision,
/// чтобы координаты совпадали с текущей системой рендера.
final class NeuralHandRefiner {
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private let lock = NSLock()
    private var model: MLModel?
    private var loadStarted = false
    private let inputW = 192, inputH = 144

    // Канонические смещения MANO (метры), порядок суставов 1...15:
    // thumb 1-3, index 4-6, middle 7-9, ring 10-12, pinky 13-15.
    private let bases: [(Float, Float, Float)] = [
        (0.030, 0.020, 0.010), (0.022, 0.045, 0.0), (0.010, 0.050, 0.0),
        (-0.010, 0.048, 0.0), (-0.026, 0.040, 0.0)
    ]
    private let lengths: [[Float]] = [
        [0.036, 0.030, 0.024], [0.040, 0.026, 0.022], [0.044, 0.028, 0.023],
        [0.041, 0.027, 0.022], [0.032, 0.020, 0.019]
    ]

    init() {
        // Load the ~500 MB CoreML model off the main thread so app launch never
        // blocks (a synchronous load showed a black screen / watchdog kill).
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            self?.loadModelIfNeeded()
        }
    }

    private func modelURL() -> URL? {
        for name in ["hamer_params", "hamer_params_fp16"] {
            if let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc") { return url }
            if let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc", subdirectory: "Models") { return url }
            if let url = Bundle.main.url(forResource: name, withExtension: "mlmodel") { return url }
        }
        // Fallback: search the bundle for any compiled hand model.
        if let root = Bundle.main.resourceURL,
           let en = FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil) {
            for case let url as URL in en where url.pathExtension == "mlmodelc" || url.pathExtension == "mlmodel" {
                if url.lastPathComponent.contains("hamer") { return url }
            }
        }
        return nil
    }

    private func loadModelIfNeeded() {
        lock.lock()
        if loadStarted { lock.unlock(); return }
        loadStarted = true
        lock.unlock()

        guard let url = modelURL() else { return }
        let config = MLModelConfiguration()
        config.computeUnits = .all
        let loaded = try? MLModel(contentsOf: url, configuration: config)
        lock.lock()
        model = loaded
        lock.unlock()
    }

    private func currentModel() -> MLModel? {
        lock.lock()
        let m = model
        let started = loadStarted
        lock.unlock()
        if m == nil && !started { loadModelIfNeeded() }
        return m
    }

    var isAvailable: Bool { currentModel() != nil }

    func refine(pixelBuffer: CVPixelBuffer, pose: HandPose) -> HandPose? {
        guard let model = currentModel(), pose.valid else { return nil }
        guard let input = makeCrop(pixelBuffer: pixelBuffer, pose: pose) else { return nil }
        guard let out = try? model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(multiArray: input)])),
              let camArr = out.featureValue(for: "cam")?.multiArrayValue,
              let globArr = out.featureValue(for: "global_orient")?.multiArrayValue,
              let handArr = out.featureValue(for: "hand_pose")?.multiArrayValue else { return nil }

        let cam = floats(camArr)
        let global = floats(globArr)
        let hand = floats(handArr)
        guard cam.count >= 3, global.count >= 9, hand.count >= 15 * 9 else { return nil }

        // FK: 15 локальных вращений (3x3) поверх глобального поворота запястья.
        var joints3D: [(Float, Float, Float)] = [(0, 0, 0)]
        var palmMid: (Float, Float, Float) = (0, 0.02, 0)
        for f in 0..<5 {
            let b = bases[f]
            var p = mul(global, b)
            joints3D.append(p)
            // Базовые суставы: thumb CMC, index/middle/ring/pinky MCP.
            for j in 0..<3 {
                let rOff = (f * 3 + j) * 9
                let R = compose(global, Array(hand[rOff..<(rOff + 9)]))
                let len = lengths[f][j]
                let v = mul(R, (0, len, 0))
                p = add(p, v)
                joints3D.append(p)
            }
            if f == 2 { palmMid = add(b, (0, 0.025, 0)) }
        }

        // Слабоперспективная проекция камеры модели.
        let s = max(abs(cam[0]), 1e-3)
        let proj: [(CGFloat, CGFloat)] = joints3D.map { p in
            (CGFloat(cam[1] + s * p.0), CGFloat(cam[2] + s * p.1))
        }

        // Привязываем нейро-скелет к кадру ТОЛЬКО по запястью и масштабу кисти.
        // Раньше жёстко совмещались ещё и углы запястье→MCP среднего с Vision —
        // из-за этого результат был просто копией Vision (та же форма пальцев).
        // Теперь ориентация и форма пальцев полностью от модели.
        let mWrist = proj[0]
        let mMid = proj[10] // middle MCP
        let vWrist = pose.wrist
        let vMid = pose.middle.mcp
        let mlen = max(hypot(mMid.0 - mWrist.0, mMid.1 - mWrist.1), 1e-5)
        let vlen = max(hypot(vMid.x - vWrist.x, vMid.y - vWrist.y), 1e-5)
        let scale = max(0.25, min(4.0, vlen / mlen))
        func mapPt(_ p: (CGFloat, CGFloat)) -> CGPoint {
            CGPoint(x: vWrist.x + (p.0 - mWrist.0) * scale,
                    y: vWrist.y + (p.1 - mWrist.1) * scale)
        }

        // Реальная глубина пальца из 3D-скелета: насколько кончик уходит вглубь
        // относительно плоскости экрана. Даёт честный полёт снаряда «в стену».
        var fingerDepth = [CGFloat](repeating: 0, count: 5)
        for idx in 0..<5 {
            let mcp = joints3D[1 + idx * 4]
            let tip = joints3D[4 + idx * 4]
            let dx = tip.0 - mcp.0, dy = tip.1 - mcp.1, dz = tip.2 - mcp.2
            let len = max(1e-4, (dx * dx + dy * dy + dz * dz).squareRoot())
            fingerDepth[idx] = CGFloat(min(1, max(0, abs(dz) / len)))
        }

        // Проверка адекватности: суставы должны быть конечными и не разлетаться
        // на десятки экранов (иначе модель не загрузилась/кроп пустой — оставляем Vision).
        var minX = CGFloat.greatestFiniteMagnitude, maxX = -CGFloat.greatestFiniteMagnitude
        var minY = CGFloat.greatestFiniteMagnitude, maxY = -CGFloat.greatestFiniteMagnitude
        for p in proj {
            let q = mapPt(p)
            guard q.x.isFinite, q.y.isFinite else { return nil }
            minX = min(minX, q.x); maxX = max(maxX, q.x)
            minY = min(minY, q.y); maxY = max(maxY, q.y)
        }
        let diag = hypot(maxX - minX, maxY - minY)
        guard diag > 1e-4, diag < 2.2 else { return nil }

        func finger(_ idx: Int) -> FingerPose {
            // idx 0..4 -> суставы: 1+4*idx ... 4+4*idx (21-точечная схема)
            let off = 1 + idx * 4
            let mcp = mapPt(proj[off]), pip = mapPt(proj[off + 1])
            let dip = mapPt(proj[off + 2]), tip = mapPt(proj[off + 3])
            var f = FingerPose(tip: tip, dip: dip, pip: pip, mcp: mcp, tipConfidence: 0.95, valid: true)
            f.depth = fingerDepth[idx]
            return f
        }

        var result = pose
        result.thumb = finger(0)
        result.index = finger(1)
        result.middle = finger(2)
        result.ring = finger(3)
        result.little = finger(4)
        result.wrist = mapPt(proj[0])
        result.palm = mapPt((CGFloat(palmMid.0 * s + cam[1]), CGFloat(palmMid.1 * s + cam[2])))
        result.valid = true
        return result
    }

    // MARK: - Crop

    private func makeCrop(pixelBuffer: CVPixelBuffer, pose: HandPose) -> MLMultiArray? {
        let W = CVPixelBufferGetWidth(pixelBuffer), H = CVPixelBufferGetHeight(pixelBuffer)
        // Квадрат вокруг кисти из точек Vision.
        var minX = pose.wrist.x, maxX = pose.wrist.x, minY = pose.wrist.y, maxY = pose.wrist.y
        for f in [pose.thumb, pose.index, pose.middle, pose.ring, pose.little] where f.valid {
            minX = min(minX, f.tip.x); maxX = max(maxX, f.tip.x)
            minY = min(minY, f.tip.y); maxY = max(maxY, f.tip.y)
        }
        let cx = (minX + maxX) / 2, cy = (minY + maxY) / 2
        let side = max(maxX - minX, maxY - minY) * 1.35 + 0.08
        let px = cx * CGFloat(W), py = cy * CGFloat(H)
        // Кроп 4:3 под вход модели (192x144), не растягиваем квадрат в прямоугольник.
        let regionW = side * CGFloat(W)
        let regionH = regionW * CGFloat(inputH) / CGFloat(inputW)

        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
        let bpr = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let fmt = CVPixelBufferGetPixelFormatType(pixelBuffer)
        let bpp = fmt == kCVPixelFormatType_32BGRA ? 4 : 4
        let ptr = base.assumingMemoryBound(to: UInt8.self)

        guard let arr = try? MLMultiArray(shape: [1, 3, NSNumber(value: inputH), NSNumber(value: inputW)], dataType: .float32) else { return nil }
        let out = arr.dataPointer.assumingMemoryBound(to: Float.self)
        let plane = inputH * inputW
        let mean: [Float] = [0.485, 0.456, 0.406]
        let std: [Float] = [0.229, 0.224, 0.225]

        for y in 0..<inputH {
            for x in 0..<inputW {
                // координата пикселя в кадре (учёт ориентации камеры — по центру кропа)
                let u = px + (CGFloat(x) / CGFloat(inputW) - 0.5) * regionW
                let v = py + (CGFloat(y) / CGFloat(inputH) - 0.5) * regionH
                let sx = max(0, min(W - 1, Int(u)))
                let sy = max(0, min(H - 1, Int(v)))
                let p = ptr + sy * bpr + sx * bpp
                // BGRA -> RGB (если буфер в BGRA), порядок каналов: b=0,g=1,r=2
                let r = Float(p[2]) / 255, g = Float(p[1]) / 255, b = Float(p[0]) / 255
                let idx = y * inputW + x
                out[idx] = (r - mean[0]) / std[0]
                out[plane + idx] = (g - mean[1]) / std[1]
                out[2 * plane + idx] = (b - mean[2]) / std[2]
            }
        }
        return arr
    }

    // MARK: - Math

    private func floats(_ a: MLMultiArray) -> [Float] {
        let n = a.count
        var out = [Float](repeating: 0, count: n)
        if a.dataType == .float32 {
            let p = a.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<n { out[i] = p[i] }
        } else if a.dataType == .float16 {
            let p = a.dataPointer.assumingMemoryBound(to: Float16.self)
            for i in 0..<n { out[i] = Float(p[i]) }
        } else if a.dataType == .double {
            let p = a.dataPointer.assumingMemoryBound(to: Double.self)
            for i in 0..<n { out[i] = Float(p[i]) }
        }
        return out
    }

    private func mul(_ R: [Float], _ v: (Float, Float, Float)) -> (Float, Float, Float) {
        (R[0] * v.0 + R[1] * v.1 + R[2] * v.2,
         R[3] * v.0 + R[4] * v.1 + R[5] * v.2,
         R[6] * v.0 + R[7] * v.1 + R[8] * v.2)
    }

    private func add(_ a: (Float, Float, Float), _ b: (Float, Float, Float)) -> (Float, Float, Float) {
        (a.0 + b.0, a.1 + b.1, a.2 + b.2)
    }

    private func compose(_ A: [Float], _ B: [Float]) -> [Float] {
        var C = [Float](repeating: 0, count: 9)
        for i in 0..<3 { for j in 0..<3 { for k in 0..<3 { C[i * 3 + j] += A[i * 3 + k] * B[k * 3 + j] } } }
        return C
    }
}
