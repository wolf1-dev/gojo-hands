import AVFoundation
import Vision
import UIKit
import Combine
import os

/// Hand landmarks in image-normalized coordinates (top-left origin, not mirrored).
struct HandPose {
    var indexTip: CGPoint = .zero
    var indexPip: CGPoint = .zero
    var indexMcp: CGPoint = .zero
    var middleTip: CGPoint = .zero
    var middlePip: CGPoint = .zero
    var middleMcp: CGPoint = .zero
    var palm: CGPoint = .zero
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
        var old: CVPixelBuffer?
        lock.lock()
        old = buffer
        if let nb = newBuffer {
            CFRetain(nb)
        }
        buffer = newBuffer
        imageAspect = newAspect
        hands = newHands
        lock.unlock()
        if let old = old {
            CFRelease(old)
        }
    }

    func setMirrored(_ value: Bool) {
        lock.lock()
        mirrored = value
        lock.unlock()
    }

    func snapshot() -> Snapshot {
        lock.lock()
        let b = buffer
        if let b = b {
            CFRetain(b)
        }
        let snap = Snapshot(buffer: b, imageAspect: imageAspect, hands: hands, mirrored: mirrored)
        lock.unlock()
        return snap
    }

    func release(_ buffer: CVPixelBuffer?) {
        if let buffer = buffer {
            CFRelease(buffer)
        }
    }
}

final class CameraController: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()
    let store = FrameStore()

    @Published var position: AVCaptureDevice.Position = .back
    @Published var permissionDenied: Bool = false

    private let sessionQueue = DispatchQueue(label: "gojo.session")
    private let videoQueue = DispatchQueue(label: "gojo.video", qos: .userInitiated)
    private let output = AVCaptureVideoDataOutput()
    private var input: AVCaptureDeviceInput?
    private var started = false
    private var configured = false

    private let handRequest: VNDetectHumanHandPoseRequest = {
        let request = VNDetectHumanHandPoseRequest()
        request.maximumHandCount = 2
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
            if !self.session.isRunning {
                self.session.startRunning()
            }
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
                guard let indexTip = point(observation, .indexTip),
                      let indexPip = point(observation, .indexPIP),
                      let indexMcp = point(observation, .indexMCP),
                      let middleTip = point(observation, .middleTip),
                      let middlePip = point(observation, .middlePIP),
                      let middleMcp = point(observation, .middleMCP) else {
                    continue
                }
                pose.indexTip = indexTip
                pose.indexPip = indexPip
                pose.indexMcp = indexMcp
                pose.middleTip = middleTip
                pose.middlePip = middlePip
                pose.middleMcp = middleMcp
                if let wrist = point(observation, .wrist) {
                    pose.palm = CGPoint(
                        x: (wrist.x + indexMcp.x + middleMcp.x) / 3.0,
                        y: (wrist.y + indexMcp.y + middleMcp.y) / 3.0
                    )
                } else {
                    pose.palm = CGPoint(
                        x: (indexMcp.x + middleMcp.x) / 2.0,
                        y: (indexMcp.y + middleMcp.y) / 2.0
                    )
                }
                pose.valid = true
                hands.append(pose)
            }
        }

        store.update(
            buffer: pixelBuffer,
            imageAspect: CGFloat(width) / CGFloat(max(height, 1)),
            hands: hands
        )
    }

    /// Returns the joint location converted to top-left normalized image coordinates.
    private func point(_ observation: VNHumanHandPoseObservation, _ name: VNHumanHandPoseObservation.JointName) -> CGPoint? {
        guard let p = try? observation.recognizedPoint(name), p.confidence > 0.2 else { return nil }
        return CGPoint(x: p.location.x, y: 1.0 - p.location.y)
    }
}
