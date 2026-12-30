import SwiftUI
import AVFoundation
import Combine
import CoreML
import Vision

enum FrameRateOption: Int, CaseIterable, Identifiable {
    case fps30 = 30, fps60 = 60, fps90 = 90, fps120 = 120
    var id: Int { rawValue }
    var title: String { "\(rawValue)" }
}

enum ResolutionOption: Int, CaseIterable, Identifiable {
    case hd720 = 0, hd1080 = 1, uhd4k = 2
    var id: Int { rawValue }
    var title: String {
        switch self {
        case .hd720: return "720p"
        case .hd1080: return "1080p"
        case .uhd4k: return "4K"
        }
    }
    var preset: AVCaptureSession.Preset {
        switch self {
        case .hd720: return .hd1280x720
        case .hd1080: return .hd1920x1080
        case .uhd4k: return .hd4K3840x2160
        }
    }
}

enum DetectorOption: Int, CaseIterable, Identifiable {
    case vision = 0
    case neural = 1
    var id: Int { rawValue }
    var title: String {
        switch self {
        case .vision: return "Vision (старый)"
        case .neural: return "Нейро CoreML"
        }
    }
    var subtitle: String {
        switch self {
        case .vision: return "Текущий детектор Apple Vision"
        case .neural: return "Vision + CoreML-модель кисти (21 точка + глубина)"
        }
    }
}

final class AppSettings: ObservableObject {
    static let shared = AppSettings()

    @Published var fps: FrameRateOption {
        didSet { UserDefaults.standard.set(fps.rawValue, forKey: "fps") }
    }
    @Published var resolution: ResolutionOption {
        didSet { UserDefaults.standard.set(resolution.rawValue, forKey: "res") }
    }
    @Published var detector: DetectorOption {
        didSet { UserDefaults.standard.set(detector.rawValue, forKey: "detector") }
    }

    private init() {
        fps = FrameRateOption(rawValue: UserDefaults.standard.integer(forKey: "fps")) ?? .fps60
        resolution = ResolutionOption(rawValue: UserDefaults.standard.integer(forKey: "res")) ?? .hd1080
        let det = UserDefaults.standard.object(forKey: "detector") as? Int ?? 0
        detector = DetectorOption(rawValue: det) ?? .vision
    }
}
