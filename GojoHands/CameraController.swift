import AVFoundation
import Vision
import UIKit
import Combine
import os

/// One finger chain in image-normalized coordinates (top-left origin).
struct FingerPose {
    var tip: CGPoint = .zero
    var dip: CGPoint = .zero
    var pip: CGPoint = .zero
    var mcp: CGPoint = .zero
    var tipConfidence: Float = 0
    var valid: Bool = false
}

/// Hand landmarks in image-normalized coordinates (top-left origin, not mirrored).
struct HandPose {
    var index = FingerPose()
    var middle = FingerPose()
    var wrist: CGPoint = .zero
    var palm: CGPoint = .zero
    /// Approximate hand size (wrist -> middle MCP distance) in normalized units.
    var size: CGFloat = 0.18
    /// 0 = fist, 1 = fully open palm (all four fingers straight).
    var openness: CGFloat = 0
    var valid: Bool = false
}

/// Thread-safe storage for the newest camera frame + detected hands.
final class FrameStore {
    private let lock = OSAllocatedUnfairLock()
    private var buffer: CVPixelBuffer?
    private var imageAspect: CGFloat = 9.0 / 16.0
    private var hands: [HandPose] = []
    private var mirrored: Bool = false

    struct Snapshot {
        var buffer: CVPixelBuffer?
        var imageAspect: CGFloat
        var hands: [HandPose]
        var mirrored: Bool
    }

    func update(buffer newBuffer: CVPixelBuffer?, imageAspect newAspect: CGFloat, hands newHands: [HandPose]) {
        lock.lock()
        buffer = newBuffer
        imageAspect = newAspect
        hands = newHands
        lock.unlock()
    }

    func setMirrored(_ value: Bool) {
        lock.lock()
        mirrored = value
        lock.unlock()
    }

    func snapshot() -> Snapshot {
        lock.lock()
        let snap = Snapshot(buffer: buffer, imageAspect: imageAspect, hands: hands, mirrored: mirrored)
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
    @Published var permissionDenied: Bool = false

    private let sessionQueue = DispatchQueue(label: "gojo.session")
    private let videoQueue = DispatchQueue(label: "gojo.video", qos: .userInteractive)
    private let output = AVCaptureVideoDataOutput()
    private var input: AVCaptureDeviceInput?
    private var started = false
    private var configured = false

    private let handRequest: VNDetectHumanHandPoseRequest = {
        let request = VNDetectHumanHandPoseRequest()
        request.maximumHandCount = 2
        if #available(iOS 17.0, *) {
            request.prefersBackgroundProcessing = false
        }
        return request
    }()

    func start() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            if !started {
                started = true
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
            self.session.sessionPreset = .hd1280x720

            let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: pos)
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
        let supports60 = device.activeFormat.videoSupportedFrameRateRanges.contains { $0.maxFrameRate >= 55 }
        guard supports60 else { return }
        do {
            try device.lockForConfiguration()
            let duration = CMTime(value: 1, timescale: 60)
            device.activeVideoMinFrameDuration = duration
            device.activeVideoMaxFrameDuration = duration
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

    func switchCamera() {
        let newPos: AVCaptureDevice.Position = (position == .back) ? .front : .back
        sessionQueue.async { [weak self] in
            guard let self = self else { return }
            guard self.configured else {
                DispatchQueue.main.async { self.position = newPos }
                return
            }
            guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: newPos),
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
                DispatchQueue.main.async { self.position = newPos }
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
            try handler.perform([handRequest])
        } catch {
            // ignore failed frames
        }

        var hands: [HandPose] = []
        if let results = handRequest.results {
            for observation in results {
                var pose = HandPose()
                guard let index = Self.finger(observation, tip: .indexTip, dip: .indexDIP, pip: .indexPIP, mcp: .indexMCP),
                      let middle = Self.finger(observation, tip: .middleTip, dip: .middleDIP, pip: .middlePIP, mcp: .middleMCP) else {
                    continue
                }
                pose.index = index
                pose.middle = middle

                let wrist = Self.point(observation, .wrist, minConfidence: 0.05)
                let indexMcpPt = Self.point(observation, .indexMCP, minConfidence: 0.05)
                let middleMcpPt = Self.point(observation, .middleMCP, minConfidence: 0.05)

                if let wrist = wrist {
                    pose.wrist = wrist
                    let mcpMid: CGPoint
                    if let i = indexMcpPt, let m = middleMcpPt {
                        mcpMid = CGPoint(x: (i.x + m.x) * 0.5, y: (i.y + m.y) * 0.5)
                    } else {
                        mcpMid = CGPoint(x: (index.mcp.x + middle.mcp.x) * 0.5, y: (index.mcp.y + middle.mcp.y) * 0.5)
                    }
                    pose.palm = CGPoint(
                        x: wrist.x * 0.45 + index.mcp.x * 0.2 + middle.mcp.x * 0.2 + mcpMid.x * 0.15,
                        y: wrist.y * 0.45 + index.mcp.y * 0.2 + middle.mcp.y * 0.2 + mcpMid.y * 0.15
                    )
                    let size = hypot(mcpMid.x - wrist.x, mcpMid.y - wrist.y)
                    pose.size = max(0.06, min(0.45, size))
                } else {
                    pose.palm = CGPoint(
                        x: (index.mcp.x + middle.mcp.x) * 0.5,
                        y: (index.mcp.y + middle.mcp.y) * 0.5
                    )
                    pose.size = 0.16
                }
                pose.valid = true
                pose.openness = Self.openness(observation)
                hands.append(pose)
            }
        }

        store.update(
            buffer: pixelBuffer,
            imageAspect: CGFloat(width) / CGFloat(max(height, 1)),
            hands: hands
        )
    }

    /// Extracts a full 4-joint finger chain. Very tolerant confidence threshold: when two fingers are
    /// pressed together Vision's confidence sometimes dips, and dropping a joint is what made the orb
    /// "fall off" the finger.
    private static func finger(_ observation: VNHumanHandPoseObservation,
                               tip: VNHumanHandPoseObservation.JointName,
                               dip: VNHumanHandPoseObservation.JointName,
                               pip: VNHumanHandPoseObservation.JointName,
                               mcp: VNHumanHandPoseObservation.JointName) -> FingerPose? {
        guard let tipPt = point(observation, tip, minConfidence: 0.02),
              let pipPt = point(observation, pip, minConfidence: 0.02),
              let mcpPt = point(observation, mcp, minConfidence: 0.02) else {
            return nil
        }
        var f = FingerPose()
        f.tip = tipPt
        f.pip = pipPt
        f.mcp = mcpPt
        if let dipPt = point(observation, dip, minConfidence: 0.02) {
            f.dip = dipPt
        } else {
            f.dip = CGPoint(x: (pipPt.x + tipPt.x) * 0.5, y: (pipPt.y + tipPt.y) * 0.5)
        }
        if let raw = try? observation.recognizedPoint(tip), raw.confidence > 0 {
            f.tipConfidence = raw.confidence
        }
        f.valid = true
        return f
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
