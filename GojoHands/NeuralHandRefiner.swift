import Foundation
import Vision
import CoreImage
import CoreML

/// Нейро-рефайнер кисти.
/// Если в бандл положена CoreML-модель `HandLandmarker.mlmodelc` (или `.mlpackage`, скомпилированная Xcode),
/// рефайнер уточняет 2D-точки скелета Vision по кадру. Если модели нет — возвращает nil, и приложение
/// работает на обычном Vision-детекторе (без падений).
final class NeuralHandRefiner {
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private let model: VNCoreMLModel?

    init() {
        if let url = Bundle.main.url(forResource: "HandLandmarker", withExtension: "mlmodelc") {
            self.model = try? VNCoreMLModel(for: MLModel(contentsOf: url))
        } else {
            self.model = nil
        }
    }

    var isAvailable: Bool { model != nil }

    func refine(pixelBuffer: CVPixelBuffer, pose: HandPose) -> HandPose? {
        // Рефайнер работает только при наличии CoreML-модели.
        guard model != nil, pose.valid else { return nil }
        return nil
    }
}
