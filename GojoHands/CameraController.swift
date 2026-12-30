import AVFoundation
import Combine
import Vision
import UIKit
import os

/// One finger chain in image-normalized coordinates (top-left origin).
struct FingerPose {
    var tip: CGPoint = .zero
    var dip: CGPoint = .zero
    var pip: CGPoint = .zero
    var mcp: CGPoint = .zero
    var tipConfidence: Float = 0
    var valid: Bool = false
    /// How much the finger points into the scene (0 = sideways along the screen, 1 = straight into a wall in front).
    var depth: CGFloat = 0
}

/// Hand landmarks in image-normalized coordinates (top-left origin, not mirrored).
struct HandPose {
    var thumb = FingerPose()
    var index = FingerPose()
    var middle = FingerPose()
    var ring = FingerPose()
    var little = FingerPose()
    var wrist: CGPoint = .zero
    var palm: CGPoint = .zero
    /// Approximate hand size (wrist -> middle MCP distance) in normalized units.
    var size: CGFloat = 0.18
    /// 0 = fist, 1 = fully open palm (all four fingers straight).
    var openness: CGFloat = 0
    var valid: Bool = false
}

/// Detected face bounding box in image-normalized coordinates (top-left origin).
struct FacePose {
    var center: CGPoint = CGPoint(x: 0.5, y: 0.5)
    var size: CGSize = .zero
    var valid: Bool = false
}

enum CameraLens: Int {
    case wide = 0
    case ultraWide = 1
}

enum EffectMode: Int {
    case gojo = 0
    case avatar = 1
    case ironMan = 2
}

/// Thread-safe storage for the newest camera frame + detected hands.
final class FrameStore {
    private let lock = OSAllocatedUnfairLock()
    private var buffer: CVPixelBuffer?
    private var imageAspect: CGFloat = 9.0 / 16.0
    private var hands: [HandPose] = []
    private var face = FacePose()
    private var mirrored: Bool = false
    private var modeRaw: Int = 0

    struct Snapshot {
        var buffer: CVPixelBuffer?
        var imageAspect: CGFloat
        var hands: [HandPose]
        var face: FacePose
        var mirrored: Bool
        var mode: Int
    }

    func update(buffer newBuffer: CVPixelBuffer?, imageAspect newAspect: CGFloat, hands newHands: [HandPose], face newFace: FacePose) {
        lock.lock()
        buffer = newBuffer
        imageAspect = newAspect
        hands = newHands
        face = newFace
        lock.unlock()
    }

    func setMirrored(_ value: Bool) {
        lock.lock()
        mirrored = value
        lock.unlock()
    }

    func setMode(_ raw: Int) {
        lock.lock()
        modeRaw = raw
        lock.unlock()
    }

    func snapshot() -> Snapshot {
        lock.lock()
        let snap = Snapshot(buffer: buffer, imageAspect: imageAspect, hands: hands, face: face, mirrored: mirrored, mode: modeRaw)
        lock.unlock()
        return snap
    }

    /// Kept for API compatibility — ARC manages Core Foundation buffer lifetimes in Swift.
    func release(_ buffer: CVPixelBuffer?) {
    }
}

final class CameraController: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()
    let store = FrameStore()

    @Published var position: AVCaptureDevice.Position = .back
    @Published var lens: CameraLens = .wide
    @Published var permissionDenied: Bool = false

    private let sessionQueue = DispatchQueue(label: "gojo.session")
    private let videoQueue = DispatchQueue(label: "gojo.video", qos: .userInteractive)
    private let output = AVCaptureVideoDataOutput()
    private var input: AVCaptureDeviceInput?
    private var started = false
    private var configured = false
    private var bag = Set<AnyCancellable>()

    private let handRequest: VNDetectHumanHandPoseRequest = {
        let request = VNDetectHumanHandPoseRequest()
        request.maximumHandCount = 2
        return request
    }()

    private let refiner = NeuralHandRefiner()

    private let faceRequest: VNDetectFaceRectanglesRequest = {
        let request = VNDetectFaceRectanglesRequest()
        return request
    }()

    func bindSettings() {
        AppSettings.shared.objectWillChange
            .receive(on: RunLoop.main)
            .sink { [weak self] _ in
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) { self?.applySettings() }
            }
            .store(in: &bag)
    }

    private func applySettings() {
        let wantPreset = AppSettings.shared.resolution.preset
        let wantFPS = Double(AppSettings.shared.fps.rawValue)
        sessionQueue.async { [weak self] in
            guard let self = self, self.configured else { return }
            self.session.beginConfiguration()
            if self.session.canSetSessionPreset(wantPreset) {
                self.session.sessionPreset = wantPreset
            }
            if let dev = self.input?.device {
                do {
                    try dev.lockForConfiguration()
                    if let range = dev.activeFormat.videoSupportedFrameRateRanges.first(where: { $0.maxFrameRate >= wantFPS - 0.5 }) {
                        let d = CMTime(value: 1, timescale: CMTimeScale(wantFPS))
                        dev.activeVideoMinFrameDuration = d
                        dev.activeVideoMaxFrameDuration = d
                        _ = range
                    }
                    dev.unlockForConfiguration()
                } catch {}
            }
            self.session.commitConfiguration()
        }
    }

    func start() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            if !started {
                started = true
                bindSettings()
                configureAndRun()
            }
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                DispatchQueue.main.async {
                    guard let self = self else { return }
                    if granted {
                        self.permissionDenied = false
                        if !self.started {
                            self.started = true
                            self.bindSettings()
                            self.configureAndRun()
                        }
                    } else {
                        self.permissionDenied = true
                    }
                }
            }
        default:
            permissionDenied = true
        }
    }

    private func configureAndRun() {
        let pos = position
        sessionQueue.async { [weak self] in
            guard let self = self else { return }
            self.session.beginConfiguration()
            self.session.sessionPreset = AppSettings.shared.resolution.preset

            let device = Self.device(for: pos, lens: self.lens)
                ?? AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
            if let device = device, let newInput = try? AVCaptureDeviceInput(device: device), self.session.canAddInput(newInput) {
                self.session.addInput(newInput)
                self.input = newInput
                self.configureFrameRate(device)
            }

            if self.session.canAddOutput(self.output) {
                self.output.alwaysDiscardsLateVideoFrames = true
                self.output.videoSettings = [
                    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
                ]
                self.output.setSampleBufferDelegate(self, queue: self.videoQueue)
                self.session.addOutput(self.output)
            }
            self.applyRotation()
            self.session.commitConfiguration()
            self.configured = true
            self.store.setMirrored(pos == .front)
            if !self.session.isRunning {
                self.session.startRunning()
            }
        }
    }

    /// Try to run the camera at 60 fps for smoother hand tracking (when the format supports it).
    private func configureFrameRate(_ device: AVCaptureDevice) {
        let target = Double(AppSettings.shared.fps.rawValue)
        do {
            try device.lockForConfiguration()
            let supports = device.activeFormat.videoSupportedFrameRateRanges.contains { $0.maxFrameRate >= target - 0.5 }
            if supports {
                let duration = CMTime(value: 1, timescale: CMTimeScale(target))
                device.activeVideoMinFrameDuration = duration
                device.activeVideoMaxFrameDuration = duration
            }
            device.unlockForConfiguration()
        } catch {
            // keep default frame rate
        }
    }

    private func applyRotation() {
        guard let connection = output.connection(with: .video) else { return }
        if #available(iOS 17.0, *) {
            if connection.isVideoRotationAngleSupported(90) {
                connection.videoRotationAngle = 90
            }
        } else if connection.isVideoOrientationSupported {
            connection.videoOrientation = .portrait
        }
    }

    private static func device(for position: AVCaptureDevice.Position, lens: CameraLens) -> AVCaptureDevice? {
        if lens == .ultraWide && position == .back {
            if let d = AVCaptureDevice.default(.builtInUltraWideCamera, for: .video, position: .back) {
                return d
            }
        }
        return AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: position)
    }

    func switchCamera() {
        let newPos: AVCaptureDevice.Position = (position == .back) ? .front : .back
        sessionQueue.async { [weak self] in
            guard let self = self else { return }
            guard self.configured else {
                DispatchQueue.main.async { self.position = newPos }
                return
            }
            let newLens: CameraLens = (newPos == .back) ? self.lens : .wide
            guard let device = Self.device(for: newPos, lens: newLens),
                  let newInput = try? AVCaptureDeviceInput(device: device) else { return }

            self.session.beginConfiguration()
            if let current = self.input {
                self.session.removeInput(current)
            }
            if self.session.canAddInput(newInput) {
                self.session.addInput(newInput)
                self.input = newInput
                self.configureFrameRate(device)
                self.store.setMirrored(newPos == .front)
                DispatchQueue.main.async {
                    self.position = newPos
                    self.lens = newLens
                }
            } else if let current = self.input {
                self.session.addInput(current)
            }
            self.applyRotation()
            self.session.commitConfiguration()
        }
    }

    /// Toggles between the 1x wide and 0.5x ultra-wide rear lenses.
    func switchLens() {
        guard position == .back else { return }
        let newLens: CameraLens = (lens == .wide) ? .ultraWide : .wide
        sessionQueue.async { [weak self] in
            guard let self = self else { return }
            guard self.configured,
                  let device = Self.device(for: .back, lens: newLens),
                  let newInput = try? AVCaptureDeviceInput(device: device) else { return }
            self.session.beginConfiguration()
            if let current = self.input {
                self.session.removeInput(current)
            }
            if self.session.canAddInput(newInput) {
                self.session.addInput(newInput)
                self.input = newInput
                self.configureFrameRate(device)
                self.store.setMirrored(false)
                DispatchQueue.main.async { self.lens = newLens }
            } else if let current = self.input {
                self.session.addInput(current)
            }
            self.applyRotation()
            self.session.commitConfiguration()
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)

        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
        do {
            try handler.perform([handRequest, faceRequest])
        } catch {
            // ignore failed frames
        }

        var hands: [HandPose] = []
        if let results = handRequest.results {
            for observation in results {
                var pose = HandPose()

                func extract(_ tip: VNHumanHandPoseObservation.JointName,
                             _ dip: VNHumanHandPoseObservation.JointName,
                             _ pip: VNHumanHandPoseObservation.JointName,
                             _ mcp: VNHumanHandPoseObservation.JointName) -> FingerPose {
                    var f = FingerPose()
                    guard let t = Self.point(observation, tip, minConfidence: 0.02),
                          let p = Self.point(observation, pip, minConfidence: 0.02),
                          let m = Self.point(observation, mcp, minConfidence: 0.02) else { return f }
                    f.tip = t
                    f.pip = p
                    f.mcp = m
                    if let d = Self.point(observation, dip, minConfidence: 0.02) {
                        f.dip = d
                    } else {
                        f.dip = CGPoint(x: (p.x + t.x) * 0.5, y: (p.y + t.y) * 0.5)
                    }
                    if let raw = try? observation.recognizedPoint(tip), raw.confidence > 0 {
                        f.tipConfidence = raw.confidence
                    }
                    f.valid = true
                    return f
                }

                pose.thumb = extract(.thumbTip, .thumbIP, .thumbMP, .thumbCMC)
                pose.index = extract(.indexTip, .indexDIP, .indexPIP, .indexMCP)
                pose.middle = extract(.middleTip, .middleDIP, .middlePIP, .middleMCP)
                pose.ring = extract(.ringTip, .ringDIP, .ringPIP, .ringMCP)
                pose.little = extract(.littleTip, .littleDIP, .littlePIP, .littleMCP)

                let all: [FingerPose] = [pose.thumb, pose.index, pose.middle, pose.ring, pose.little]
                let validFingers = all.filter { $0.valid }
                guard !validFingers.isEmpty else { continue }

                let wrist = Self.point(observation, .wrist, minConfidence: 0.03)
                let mcpPoints = validFingers.map { $0.mcp }
                let mcpAvg = CGPoint(
                    x: mcpPoints.reduce(CGFloat(0)) { $0 + $1.x } / CGFloat(mcpPoints.count),
                    y: mcpPoints.reduce(CGFloat(0)) { $0 + $1.y } / CGFloat(mcpPoints.count)
                )
                if let wrist = wrist {
                    pose.wrist = wrist
                    pose.palm = CGPoint(
                        x: wrist.x * 0.42 + mcpAvg.x * 0.58,
                        y: wrist.y * 0.42 + mcpAvg.y * 0.58
                    )
                    let size = hypot(mcpAvg.x - wrist.x, mcpAvg.y - wrist.y)
                    pose.size = max(0.05, min(0.45, size * 1.25))
                } else {
                    pose.palm = mcpAvg
                    pose.size = 0.16
                }
                pose.valid = true
                pose.openness = Self.openness(observation)
                if AppSettings.shared.detector == .neural, let refined = self.refiner.refine(pixelBuffer: pixelBuffer, pose: pose) {
                    pose = refined
                }
                hands.append(pose)
            }
        }

        var face = FacePose()
        if let bbox = faceRequest.results?.first?.boundingBox {
            face.center = CGPoint(x: bbox.midX, y: 1.0 - bbox.midY)
            face.size = CGSize(width: bbox.width, height: bbox.height)
            face.valid = true
        }

        store.update(
            buffer: pixelBuffer,
            imageAspect: CGFloat(width) / CGFloat(max(height, 1)),
            hands: hands,
            face: face
        )
    }

    /// How open the palm is: average straightness of the four long fingers (0 curled .. 1 straight).
    private static func openness(_ observation: VNHumanHandPoseObservation) -> CGFloat {
        let chains: [(VNHumanHandPoseObservation.JointName, VNHumanHandPoseObservation.JointName, VNHumanHandPoseObservation.JointName)] = [
            (.indexTip, .indexPIP, .indexMCP),
            (.middleTip, .middlePIP, .middleMCP),
            (.ringTip, .ringPIP, .ringMCP),
            (.littleTip, .littlePIP, .littleMCP),
        ]
        var sum: CGFloat = 0
        var n: CGFloat = 0
        for (t, p, m) in chains {
            guard let tp = point(observation, t, minConfidence: 0.03),
                  let pp = point(observation, p, minConfidence: 0.03),
                  let mp = point(observation, m, minConfidence: 0.03) else { continue }
            let chain = hypot(pp.x - mp.x, pp.y - mp.y) + hypot(tp.x - pp.x, tp.y - pp.y)
            let ratio = hypot(tp.x - mp.x, tp.y - mp.y) / max(chain, 0.0001)
            sum += ratio
            n += 1
        }
        guard n > 0 else { return 0 }
        // Map ~0.72..0.97 -> 0..1.
        return max(0, min(1, (sum / n - 0.72) / 0.25))
    }

    /// Returns the joint location converted to top-left normalized image coordinates.
    private static func point(_ observation: VNHumanHandPoseObservation,
                              _ name: VNHumanHandPoseObservation.JointName,
                              minConfidence: Float) -> CGPoint? {
        guard let p = try? observation.recognizedPoint(name), p.confidence > minConfidence else { return nil }
        return CGPoint(x: p.location.x, y: 1.0 - p.location.y)
    }
}
