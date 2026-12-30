import SwiftUI
import UIKit
import MetalKit

struct ContentView: View {
    @StateObject private var camera = CameraController()
    @State private var hint: String = "Покажи указательный и средний пальцы"
    @State private var mode: EffectMode = .gojo
    @ObservedObject private var settings = AppSettings.shared
    @State private var showSettings = false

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
            camera.store.setMode(mode.rawValue)
            camera.start()
        }
        .onChange(of: mode) { newValue in
            camera.store.setMode(newValue.rawValue)
        }
        .sheet(isPresented: $showSettings) {
            SettingsPanel(settings: settings)
                .presentationDetents([.medium])
                .presentationDragIndicator(.visible)
        }
    }

    private var controls: some View {
        VStack(spacing: 10) {
            HStack(spacing: 10) {
                if camera.position == .back {
                    Button {
                        camera.switchLens()
                    } label: {
                        Text(camera.lens == .ultraWide ? "0.5×" : "1×")
                            .font(.system(size: 16, weight: .bold, design: .rounded))
                            .foregroundColor(camera.lens == .ultraWide ? .yellow : .white)
                            .frame(width: 48, height: 48)
                            .background(.ultraThinMaterial, in: Circle())
                            .overlay(Circle().stroke(Color.white.opacity(0.18), lineWidth: 1))
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Широкий угол")
                }
                Spacer()
                Button {
                    showSettings = true
                } label: {
                    Image(systemName: "slider.horizontal.3")
                        .font(.system(size: 20, weight: .semibold))
                        .foregroundColor(.white)
                        .frame(width: 48, height: 48)
                        .background(.ultraThinMaterial, in: Circle())
                        .overlay(Circle().stroke(Color.white.opacity(0.18), lineWidth: 1))
                }
                .buttonStyle(.plain)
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

            HStack(spacing: 8) {
                modeButton(.gojo, title: "Годжо")
                modeButton(.avatar, title: "Аватар")
                modeButton(.ironMan, title: "Iron Man")
            }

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

    private func modeButton(_ value: EffectMode, title: String) -> some View {
        Button {
            mode = value
        } label: {
            Text(title)
                .font(.system(size: 14, weight: .semibold, design: .rounded))
                .foregroundColor(mode == value ? .black : .white)
                .padding(.horizontal, 14)
                .padding(.vertical, 9)
                .background(mode == value ? Color.white : Color.white.opacity(0.16), in: Capsule())
        }
        .buttonStyle(.plain)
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

struct SettingsPanel: View {
    @ObservedObject var settings: AppSettings
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                Section("Детектор рук") {
                    Picker("Режим", selection: $settings.detector) {
                        Text("Vision (обычный)").tag(HandDetectorKind.vision)
                        Text("Нейро CoreML").tag(HandDetectorKind.neural)
                    }
                    .pickerStyle(.segmented)
                    Text(settings.detector == .neural ? "Нейросеть-рефайнер (эксперимент): уточняет 21 точку по кадру." : "Стандартный Vision-детектор.")
                        .font(.footnote)
                        .foregroundColor(.secondary)
                }
                Section("Частота кадров") {
                    Picker("FPS", selection: $settings.fps) {
                        ForEach(CameraFPS.allCases) { Text("\($0.rawValue)").tag($0) }
                    }
                    .pickerStyle(.segmented)
                }
                Section("Качество камеры") {
                    Picker("Разрешение", selection: $settings.resolution) {
                        ForEach(CameraResolution.allCases) { Text($0.title).tag($0) }
                    }
                    Text("Если формат недоступен на устройстве, камера выберет ближайший.")
                        .font(.footnote)
                        .foregroundColor(.secondary)
                }
            }
            .navigationTitle("Настройки")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Готово") { dismiss() }
                }
            }
        }
    }
}

struct MetalCameraView: UIViewRepresentable {
    let controller: CameraController
    let statusSink: (String) -> Void
    @ObservedObject private var settings = AppSettings.shared

    func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero, device: MTLCreateSystemDefaultDevice())
        view.colorPixelFormat = .bgra8Unorm
        view.framebufferOnly = true
        view.preferredFramesPerSecond = 120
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

    func updateUIView(_ uiView: MTKView, context: Context) {
        let fps = settings.fps.rawValue
        if uiView.preferredFramesPerSecond != fps { uiView.preferredFramesPerSecond = fps }
    }

    final class Coordinator {
        var renderer: Renderer?
    }
}
