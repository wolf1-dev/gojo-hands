import SwiftUI
import UIKit
import MetalKit

struct ContentView: View {
    @StateObject private var camera = CameraController()
    @State private var hint: String = "Покажи указательный и средний пальцы"

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            MetalCameraView(controller: camera) { text in
                if hint != text {
                    hint = text
                }
            }
            .ignoresSafeArea()

            if camera.permissionDenied {
                permissionView
            } else {
                controls
            }
        }
        .onAppear {
            camera.start()
        }
    }

    private var controls: some View {
        VStack {
            HStack {
                Spacer()
                Button {
                    camera.switchCamera()
                } label: {
                    Image(systemName: "arrow.triangle.2.circlepath.camera")
                        .font(.system(size: 20, weight: .semibold))
                        .foregroundColor(.white)
                        .frame(width: 48, height: 48)
                        .background(.ultraThinMaterial, in: Circle())
                        .overlay(Circle().stroke(Color.white.opacity(0.18), lineWidth: 1))
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Переключить камеру")
            }
            .padding(.horizontal, 18)
            .padding(.top, 6)

            Spacer()

            Text(hint)
                .font(.system(size: 15, weight: .semibold, design: .rounded))
                .foregroundColor(.white)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 18)
                .padding(.vertical, 11)
                .background(.ultraThinMaterial, in: Capsule())
                .overlay(Capsule().stroke(Color.white.opacity(0.15), lineWidth: 1))
                .padding(.horizontal, 28)
                .padding(.bottom, 26)
                .animation(.easeInOut(duration: 0.2), value: hint)
        }
    }

    private var permissionView: some View {
        VStack(spacing: 16) {
            Image(systemName: "camera.metering.unknown")
                .font(.system(size: 44, weight: .semibold))
                .foregroundColor(.white)
            Text("Нужен доступ к камере")
                .font(.system(size: 22, weight: .bold, design: .rounded))
                .foregroundColor(.white)
            Text("Разреши камеру в настройках, чтобы эффект работал.")
                .font(.system(size: 15, weight: .medium, design: .rounded))
                .foregroundColor(.white.opacity(0.75))
                .multilineTextAlignment(.center)
            Button {
                if let url = URL(string: UIApplication.openSettingsURLString) {
                    UIApplication.shared.open(url)
                }
            } label: {
                Text("Открыть настройки")
                    .font(.system(size: 16, weight: .semibold, design: .rounded))
                    .foregroundColor(.black)
                    .padding(.horizontal, 22)
                    .padding(.vertical, 12)
                    .background(Color.white, in: Capsule())
            }
            .buttonStyle(.plain)
            .padding(.top, 6)
        }
        .padding(32)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 28, style: .continuous))
        .padding(24)
    }
}

struct MetalCameraView: UIViewRepresentable {
    let controller: CameraController
    let statusSink: (String) -> Void

    func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero, device: MTLCreateSystemDefaultDevice())
        view.colorPixelFormat = .bgra8Unorm
        view.framebufferOnly = true
        view.preferredFramesPerSecond = 120
        view.preferredFrameRateRange = CAFrameRateRange(minimum: 60, maximum: 120, preferred: 120)
        view.isOpaque = true
        view.backgroundColor = .black
        view.isMultipleTouchEnabled = false
        view.isUserInteractionEnabled = false
        guard let device = view.device else { return view }
        let renderer = Renderer(device: device, store: controller.store, statusSink: statusSink)
        context.coordinator.renderer = renderer
        view.delegate = renderer
        return view
    }

    func updateUIView(_ uiView: MTKView, context: Context) {}

    final class Coordinator {
        var renderer: Renderer?
    }
}
