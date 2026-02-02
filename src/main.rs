//! High-performance video player with GPU rendering.
//!
//! Phase 1: Software decode, wgpu rendering, cpal audio, minimal egui UI.
//! Phase 2: NVDEC hardware decode with CUDA-Vulkan interop (optional).

mod app;
mod audio;
#[cfg(feature = "nvdec")]
mod cuda;
mod demuxer;
mod render;
mod video;

use std::sync::Arc;

use anyhow::Result;
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    window::{Window, WindowId},
};

use app::App;
use render::RenderContext;

/// Application state during initialization
struct InitState {
    window: Option<Arc<Window>>,
    app: Option<App>,
    initial_file: Option<std::path::PathBuf>,
}

impl ApplicationHandler for InitState {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            let window_attrs = Window::default_attributes()
                .with_title("Video Player")
                .with_inner_size(winit::dpi::LogicalSize::new(1280, 720));

            match event_loop.create_window(window_attrs) {
                Ok(window) => {
                    let window = Arc::new(window);
                    self.window = Some(window.clone());

                    // Initialize wgpu and app
                    let rt = tokio::runtime::Runtime::new().unwrap();
                    match rt.block_on(async {
                        let render_ctx = RenderContext::new(window.clone()).await?;
                        App::new(render_ctx, window.clone())
                    }) {
                        Ok(mut app) => {
                            // Open initial file if provided
                            if let Some(path) = self.initial_file.take() {
                                if let Err(e) = app.open_file(path) {
                                    log::error!("Failed to open file: {}", e);
                                }
                            }
                            self.app = Some(app);
                            log::info!("Application initialized");
                        }
                        Err(e) => {
                            log::error!("Failed to initialize app: {}", e);
                            event_loop.exit();
                        }
                    }
                }
                Err(e) => {
                    log::error!("Failed to create window: {}", e);
                    event_loop.exit();
                }
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(window) = &self.window else { return };
        let Some(app) = &mut self.app else { return };

        // Let egui handle the event first
        let egui_consumed = app.handle_event(window, &event);

        match event {
            WindowEvent::CloseRequested => {
                app.stop();
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                app.resize(size);
                window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = app.update(window) {
                    match e.downcast_ref::<wgpu::SurfaceError>() {
                        Some(wgpu::SurfaceError::Lost) => {
                            app.resize(app.render_ctx.size);
                        }
                        Some(wgpu::SurfaceError::OutOfMemory) => {
                            log::error!("Out of GPU memory");
                            event_loop.exit();
                        }
                        _ => {
                            log::error!("Render error: {}", e);
                        }
                    }
                }
                // Always request next frame for responsive UI
                window.request_redraw();
            }
            WindowEvent::KeyboardInput { event, .. } if !egui_consumed => {
                if event.state == winit::event::ElementState::Pressed {
                    match event.logical_key.as_ref() {
                        winit::keyboard::Key::Named(winit::keyboard::NamedKey::Space) => {
                            app.toggle_play();
                        }
                        winit::keyboard::Key::Named(winit::keyboard::NamedKey::Escape) => {
                            app.stop();
                        }
                        _ => {}
                    }
                }
                window.request_redraw();
            }
            WindowEvent::DroppedFile(path) => {
                if let Err(e) = app.open_file(path) {
                    log::error!("Failed to open dropped file: {}", e);
                }
                window.request_redraw();
            }
            _ => {
                // Request redraw for any UI interaction
                if egui_consumed {
                    window.request_redraw();
                }
            }
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        // Use Poll mode for continuous redraw when playing
        if let Some(app) = &self.app {
            if app.is_playing() {
                event_loop.set_control_flow(ControlFlow::Poll);
                if let Some(window) = &self.window {
                    window.request_redraw();
                }
            } else {
                event_loop.set_control_flow(ControlFlow::Wait);
            }
        }
    }
}

fn main() -> Result<()> {
    // Initialize logging (suppress noisy internal logs)
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .filter_module("wgpu_core", log::LevelFilter::Warn)
        .filter_module("wgpu_hal", log::LevelFilter::Warn)
        .filter_module("naga", log::LevelFilter::Warn)
        .filter_module("zbus", log::LevelFilter::Warn)
        .filter_module("tracing", log::LevelFilter::Warn)
        .init();

    // Initialize FFmpeg
    ffmpeg_next::init()?;

    log::info!("Starting video player...");

    // Create event loop
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Wait);

    // Parse command line arguments
    let initial_file = std::env::args().nth(1).map(std::path::PathBuf::from);
    if let Some(ref path) = initial_file {
        log::info!("Opening file: {}", path.display());
    }

    // Run application
    let mut state = InitState {
        window: None,
        app: None,
        initial_file,
    };

    event_loop.run_app(&mut state)?;

    Ok(())
}
