import Foundation
import AVFoundation

enum HandDetectorKind: String, CaseIterable, Identifiable {
    case vision
    case neural
    var id: String { rawValue }
}

enum CameraFPS: Int, CaseIterable, Identifiable {
    case fps30 = 30
    case fps60 = 60
    case fps90 = 90
    case fps120 = 120
    var id: Int { rawValue }
}

enum CameraResolution: String, CaseIterable, Identifiable {
    case hd720, hd1280, uhd3840

    var id: String { rawValue }

    var title: String {
        switch self {
        case .hd720: return "720p"
        case .hd1280: return "1080p"
        case .fhd1920: return "1080p HQ"
        case .uhd3840: return "4K"
        }
    }

    var preset: AVCaptureSession.Preset {
        switch self {
        case .hd720: return .hd1280x720
        case .hd1280: return .hd1920x1080
        case .fhd1920: return .hd4K3840x2160
        case .uhd3840: return .hd4K3840x2160
        }
    }
}

final class AppSettings: ObservableObject {
    static let shared = AppSettings()

    @Published var detector: HandDetectorKind {
        didSet { UserDefaults.standard.set(detector.rawValue, forKey: "detector") }
    }
    @Published var fps: CameraFPS {
        didSet { UserDefaults.standard.set(fps.rawValue, forKey: "fps") }
    }
    @Published var resolution: CameraResolution {
        didSet { UserDefaults.standard.set(resolution.rawValue, forKey: "resolution") }
    }

    private init() {
        let d = UserDefaults.standard.string(forKey: "detector").flatMap(HandDetectorKind.init(rawValue:)) ?? .vision
        detector = d
        let f = UserDefaults.standard.integer(forKey: "fps")
        fps = CameraFPS(rawValue: f) ?? .fps60
        let r = UserDefaults.standard.string(forKey: "resolution").flatMap(CameraResolution.init(rawValue:)) ?? .hd1280
        resolution = r
    }
}
