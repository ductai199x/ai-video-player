//! Main application state, player control, and UI.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use anyhow::Result;
use crossbeam::channel::{self, Receiver, Sender};
use parking_lot::Mutex;

use crate::audio::{AudioChunk, AudioClock, AudioDecoder, AudioOutput};
use crate::demuxer::{DemuxPacket, Demuxer};
use crate::render::{RenderContext, VideoRenderer};
use crate::video::{create_decoder, FrameBuffer, VideoDecoder, VideoFrame, VideoInfo};

/// Commands sent to the player threads
#[derive(Debug, Clone)]
#[allow(dead_code)] // Play, Pause, Stop reserved for future use
pub enum PlayerCommand {
    Play,
    Pause,
    Seek(f64),
    Stop,
}

/// Player state shared between threads
pub struct SharedState {
    /// Is playback currently active?
    pub playing: AtomicBool,
    /// Are we currently seeking?
    pub seeking: AtomicBool,
    /// Should threads stop?
    pub should_stop: AtomicBool,
    /// Need to sync audio clock to first video frame after seek?
    pub need_sync: AtomicBool,
    /// Has playback reached end of file?
    pub ended: AtomicBool,
    /// Current playback position (from audio clock)
    pub position: Mutex<f64>,
    /// Total duration
    pub duration: Mutex<Option<f64>>,
    /// Video info
    pub video_info: Mutex<Option<VideoInfo>>,
}

impl SharedState {
    pub fn new() -> Self {
        Self {
            playing: AtomicBool::new(false),
            seeking: AtomicBool::new(false),
            should_stop: AtomicBool::new(false),
            need_sync: AtomicBool::new(false),
            ended: AtomicBool::new(false),
            position: Mutex::new(0.0),
            duration: Mutex::new(None),
            video_info: Mutex::new(None),
        }
    }
}

/// Main application
pub struct App {
    /// Window handle for fullscreen toggle
    window: Arc<winit::window::Window>,
    /// Render context
    pub render_ctx: RenderContext,
    /// Video renderer
    pub video_renderer: VideoRenderer,
    /// egui context
    pub egui_ctx: egui::Context,
    /// egui winit state
    pub egui_state: egui_winit::State,
    /// egui wgpu renderer
    pub egui_renderer: egui_wgpu::Renderer,

    /// Frame buffer (shared with decoder thread)
    frame_buffer: Option<Arc<FrameBuffer>>,
    /// Audio clock (shared with audio output)
    audio_clock: Arc<AudioClock>,
    /// Audio output
    audio_output: Option<AudioOutput>,
    /// Audio chunk receiver (from decoder thread)
    audio_chunk_rx: Option<Receiver<AudioChunk>>,

    /// Shared state
    state: Arc<SharedState>,

    /// Command sender (to player threads)
    command_tx: Option<Sender<PlayerCommand>>,

    /// Thread handles
    demuxer_thread: Option<JoinHandle<()>>,
    video_decoder_thread: Option<JoinHandle<()>>,
    audio_decoder_thread: Option<JoinHandle<()>>,

    /// UI state
    ui_volume: f32,
    ui_pre_mute_volume: f32,
    ui_seek_position: Option<f64>,

    /// Currently displayed frame (for holding reference)
    current_frame: Option<VideoFrame>,

    /// Error message to display
    error_message: Option<String>,

    /// Pending file from file dialog
    pending_file: Option<Receiver<Option<PathBuf>>>,

    /// Frame timing for smooth playback
    last_frame_time: Option<std::time::Instant>,
    target_frame_duration: std::time::Duration,
}

impl App {
    /// Create a new application.
    pub fn new(render_ctx: RenderContext, window: Arc<winit::window::Window>) -> Result<Self> {
        let video_renderer = VideoRenderer::new(&render_ctx.device, render_ctx.format())?;

        // Create egui context
        let egui_ctx = egui::Context::default();
        let viewport_id = egui_ctx.viewport_id();

        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            viewport_id,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );

        let egui_renderer = egui_wgpu::Renderer::new(
            &render_ctx.device,
            render_ctx.format(),
            egui_wgpu::RendererOptions {
                msaa_samples: 1,
                depth_stencil_format: None,
                dithering: false,
                ..Default::default()
            },
        );

        let audio_clock = Arc::new(AudioClock::new(48000));

        Ok(Self {
            window,
            render_ctx,
            video_renderer,
            egui_ctx,
            egui_state,
            egui_renderer,
            frame_buffer: None,
            audio_clock,
            audio_output: None,
            audio_chunk_rx: None,
            state: Arc::new(SharedState::new()),
            command_tx: None,
            demuxer_thread: None,
            video_decoder_thread: None,
            audio_decoder_thread: None,
            ui_volume: 1.0,
            ui_pre_mute_volume: 1.0,
            ui_seek_position: None,
            current_frame: None,
            error_message: None,
            pending_file: None,
            last_frame_time: None,
            target_frame_duration: std::time::Duration::from_micros(16667), // Default 60fps
        })
    }

    /// Open a media file.
    pub fn open_file(&mut self, path: PathBuf) -> Result<()> {
        // Stop any existing playback
        self.stop();

        log::info!("Opening file: {}", path.display());

        // Create demuxer
        let demuxer = Demuxer::open(&path)?;

        // Get stream info
        let video_stream = demuxer
            .video_stream()
            .ok_or_else(|| anyhow::anyhow!("No video stream found"))?;
        let audio_stream = demuxer.audio_stream();

        // Create video decoder (tries NVDEC first, falls back to software)
        // Pass GPU resources for zero-copy hardware decoding
        let gpu_resources = Some(self.render_ctx.gpu_resources());
        let video_decoder = create_decoder(&video_stream, gpu_resources)?;
        let video_info = video_decoder.info().clone();

        // Update shared state
        *self.state.duration.lock() = demuxer.info().duration;
        *self.state.video_info.lock() = Some(video_info.clone());

        // Set target frame duration based on video fps
        if video_info.fps > 0.0 {
            self.target_frame_duration = std::time::Duration::from_secs_f64(1.0 / video_info.fps);
            log::info!("Target frame duration: {:?} ({:.1} fps)", self.target_frame_duration, video_info.fps);
        }

        // Create audio decoder and output
        let (audio_decoder, audio_output, audio_chunk_rx) = if let Some(stream) = audio_stream {
            let output = AudioOutput::new(self.audio_clock.clone())?;
            let decoder = AudioDecoder::new(&stream, output.sample_rate())?;
            let (tx, rx) = channel::bounded::<AudioChunk>(100);
            (Some((decoder, tx)), Some(output), Some(rx))
        } else {
            (None, None, None)
        };

        self.audio_output = audio_output;
        self.audio_chunk_rx = audio_chunk_rx;

        // Apply current volume setting to the new audio output
        if let Some(output) = &self.audio_output {
            output.set_volume(self.ui_volume);
        }

        // Create frame buffer
        let frame_buffer = Arc::new(FrameBuffer::new(10));
        self.frame_buffer = Some(frame_buffer.clone());

        // Create channels for communication
        let (command_tx, command_rx) = channel::unbounded::<PlayerCommand>();
        let (video_packet_tx, video_packet_rx) = channel::bounded(30);
        let (audio_packet_tx, audio_packet_rx) = channel::bounded(60);

        self.command_tx = Some(command_tx);

        // Clone shared references for threads
        let state = self.state.clone();
        let _audio_clock = self.audio_clock.clone();

        // Start demuxer thread
        let state_demux = state.clone();
        let command_rx_demux = command_rx;
        let demuxer_thread = thread::spawn(move || {
            Self::demuxer_loop(demuxer, video_packet_tx, audio_packet_tx, command_rx_demux, state_demux);
        });

        // Start video decoder thread
        let state_video = state.clone();
        let video_decoder_thread = thread::spawn(move || {
            Self::video_decoder_loop(video_decoder, video_packet_rx, frame_buffer, state_video);
        });

        // Start audio decoder thread (if we have audio)
        let audio_decoder_thread = if let Some((decoder, chunk_tx)) = audio_decoder {
            let state_audio = state.clone();
            Some(thread::spawn(move || {
                Self::audio_decoder_loop(decoder, audio_packet_rx, chunk_tx, state_audio);
            }))
        } else {
            // Drop the receiver if no audio
            drop(audio_packet_rx);
            None
        };

        self.demuxer_thread = Some(demuxer_thread);
        self.video_decoder_thread = Some(video_decoder_thread);
        self.audio_decoder_thread = audio_decoder_thread;

        // Start playing
        self.play();

        Ok(())
    }

    /// Demuxer thread loop
    fn demuxer_loop(
        mut demuxer: Demuxer,
        video_tx: Sender<ffmpeg_next::Packet>,
        audio_tx: Sender<ffmpeg_next::Packet>,
        command_rx: Receiver<PlayerCommand>,
        state: Arc<SharedState>,
    ) {
        loop {
            if state.should_stop.load(Ordering::SeqCst) {
                break;
            }

            // Check for seek commands (non-blocking)
            match command_rx.try_recv() {
                Ok(PlayerCommand::Seek(timestamp)) => {
                    log::debug!("Demuxer seeking to {:.2}s", timestamp);
                    if let Err(e) = demuxer.seek(timestamp) {
                        log::error!("Seek error: {}", e);
                    }
                    // Signal that seek is complete
                    state.seeking.store(false, Ordering::SeqCst);
                    continue;
                }
                Ok(PlayerCommand::Stop) => {
                    break;
                }
                Ok(_) => {} // Ignore other commands
                Err(channel::TryRecvError::Empty) => {}
                Err(channel::TryRecvError::Disconnected) => break,
            }

            // Wait while paused (don't read packets if not playing)
            if !state.playing.load(Ordering::SeqCst) {
                thread::sleep(std::time::Duration::from_millis(50));
                continue;
            }

            // Wait while seeking flag is set (seek in progress)
            if state.seeking.load(Ordering::SeqCst) {
                thread::sleep(std::time::Duration::from_millis(10));
                continue;
            }

            match demuxer.read_packet() {
                Ok(DemuxPacket::Video(packet)) => {
                    if video_tx.send(packet).is_err() {
                        break;
                    }
                }
                Ok(DemuxPacket::Audio(packet)) => {
                    // Ignore send error if no audio decoder
                    let _ = audio_tx.send(packet);
                }
                Ok(DemuxPacket::Eof) => {
                    log::debug!("Demuxer: end of file, pausing at last frame");
                    // Pause at end instead of exiting - allows user to seek backward
                    state.ended.store(true, Ordering::SeqCst);
                    state.playing.store(false, Ordering::SeqCst);
                    // Wait for seek command or stop
                    loop {
                        if state.should_stop.load(Ordering::SeqCst) {
                            break;
                        }
                        // Check for seek commands
                        match command_rx.try_recv() {
                            Ok(PlayerCommand::Seek(timestamp)) => {
                                log::debug!("Demuxer seeking after EOF to {:.2}s", timestamp);
                                if let Err(e) = demuxer.seek(timestamp) {
                                    log::error!("Seek error: {}", e);
                                }
                                state.ended.store(false, Ordering::SeqCst);
                                state.seeking.store(false, Ordering::SeqCst);
                                break; // Resume normal playback loop
                            }
                            Ok(PlayerCommand::Stop) => {
                                state.should_stop.store(true, Ordering::SeqCst);
                                break;
                            }
                            Ok(_) => {}
                            Err(channel::TryRecvError::Empty) => {
                                thread::sleep(std::time::Duration::from_millis(50));
                            }
                            Err(channel::TryRecvError::Disconnected) => {
                                state.should_stop.store(true, Ordering::SeqCst);
                                break;
                            }
                        }
                    }
                    // Check if we should exit or continue
                    if state.should_stop.load(Ordering::SeqCst) {
                        break;
                    }
                    continue; // Continue playback after seek
                }
                Err(e) => {
                    log::error!("Demuxer error: {}", e);
                    break;
                }
            }
        }

        log::debug!("Demuxer thread exiting");
    }

    /// Video decoder thread loop
    fn video_decoder_loop(
        mut decoder: Box<dyn VideoDecoder>,
        packet_rx: Receiver<ffmpeg_next::Packet>,
        frame_buffer: Arc<FrameBuffer>,
        state: Arc<SharedState>,
    ) {
        let mut was_seeking = false;

        loop {
            if state.should_stop.load(Ordering::SeqCst) {
                break;
            }

            // Wait while paused (don't decode if not playing)
            if !state.playing.load(Ordering::SeqCst) {
                thread::sleep(std::time::Duration::from_millis(50));
                continue;
            }

            // Wait while seeking
            if state.seeking.load(Ordering::SeqCst) {
                was_seeking = true;
                // Drain any old packets from the channel while seeking
                while packet_rx.try_recv().is_ok() {}
                thread::sleep(std::time::Duration::from_millis(10));
                continue;
            }

            // Reset decoder after seek completed
            if was_seeking {
                was_seeking = false;
                log::debug!("Video decoder: resetting after seek");
                decoder.reset();
                // Clear buffer again after reset to remove any frames that snuck in during the race
                frame_buffer.clear();
            }

            match packet_rx.recv_timeout(std::time::Duration::from_millis(100)) {
                Ok(packet) => {
                    match decoder.decode(&packet) {
                        Ok(Some(frame)) => {
                            // Push to buffer (blocks when full)
                            if !frame_buffer.push(frame) {
                                break; // Buffer closed
                            }
                        }
                        Ok(None) => {
                            // No frame yet (B-frames)
                        }
                        Err(e) => {
                            log::error!("Video decode error: {}", e);
                        }
                    }
                }
                Err(channel::RecvTimeoutError::Timeout) => continue,
                Err(channel::RecvTimeoutError::Disconnected) => {
                    // Flush remaining frames
                    if let Ok(frames) = decoder.flush() {
                        for frame in frames {
                            if !frame_buffer.push(frame) {
                                break;
                            }
                        }
                    }
                    break;
                }
            }
        }

        log::debug!("Video decoder thread exiting");
    }

    /// Audio decoder thread loop
    fn audio_decoder_loop(
        mut decoder: AudioDecoder,
        packet_rx: Receiver<ffmpeg_next::Packet>,
        chunk_tx: Sender<AudioChunk>,
        state: Arc<SharedState>,
    ) {
        let mut was_seeking = false;

        loop {
            if state.should_stop.load(Ordering::SeqCst) {
                break;
            }

            // Wait while paused (don't decode if not playing)
            if !state.playing.load(Ordering::SeqCst) {
                thread::sleep(std::time::Duration::from_millis(50));
                continue;
            }

            // Wait while seeking
            if state.seeking.load(Ordering::SeqCst) {
                was_seeking = true;
                // Drain any old packets from the channel while seeking
                while packet_rx.try_recv().is_ok() {}
                thread::sleep(std::time::Duration::from_millis(10));
                continue;
            }

            // Reset decoder after seek completed
            if was_seeking {
                was_seeking = false;
                log::debug!("Audio decoder: resetting after seek");
                decoder.reset();
            }

            match packet_rx.recv_timeout(std::time::Duration::from_millis(100)) {
                Ok(packet) => match decoder.decode(&packet) {
                    Ok(Some(samples)) => {
                        let chunk = AudioChunk {
                            samples: samples.data,
                            channels: samples.channels,
                        };

                        // Send to main thread (blocks if channel full)
                        if chunk_tx.send(chunk).is_err() {
                            break; // Channel closed
                        }
                    }
                    Ok(None) => {}
                    Err(e) => {
                        log::error!("Audio decode error: {}", e);
                    }
                },
                Err(channel::RecvTimeoutError::Timeout) => continue,
                Err(channel::RecvTimeoutError::Disconnected) => break,
            }
        }

        log::debug!("Audio decoder thread exiting");
    }

    /// Start playback
    pub fn play(&mut self) {
        self.state.playing.store(true, Ordering::SeqCst);
        self.audio_clock.resume();
    }

    /// Pause playback
    pub fn pause(&mut self) {
        self.state.playing.store(false, Ordering::SeqCst);
        self.audio_clock.pause();
        // Don't clear audio buffers - the data is still valid and will play in sync when resumed
    }

    /// Toggle play/pause
    pub fn toggle_play(&mut self) {
        if self.state.playing.load(Ordering::SeqCst) {
            self.pause();
        } else {
            self.play();
        }
    }

    /// Toggle fullscreen mode
    pub fn toggle_fullscreen(&self) {
        use winit::window::Fullscreen;
        if self.window.fullscreen().is_some() {
            self.window.set_fullscreen(None);
        } else {
            self.window.set_fullscreen(Some(Fullscreen::Borderless(None)));
        }
    }

    /// Stop playback and clean up
    pub fn stop(&mut self) {
        self.state.should_stop.store(true, Ordering::SeqCst);
        self.state.playing.store(false, Ordering::SeqCst);

        // Close AND clear frame buffer to release surface references BEFORE waiting for threads.
        // This is critical: surfaces are Arc-counted, and frames hold references.
        // If we don't clear now, the new video's decoder will timeout waiting for surfaces.
        if let Some(fb) = &self.frame_buffer {
            fb.close();
            fb.clear(); // Release all frame references to surfaces
        }

        // Also clear the current frame immediately to release its surface reference
        self.current_frame = None;
        self.video_renderer.clear_frame();

        // Wait for threads to finish
        if let Some(handle) = self.demuxer_thread.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.video_decoder_thread.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.audio_decoder_thread.take() {
            let _ = handle.join();
        }

        // Reset state
        self.state = Arc::new(SharedState::new());
        self.frame_buffer = None;
        self.audio_output = None;
        self.audio_chunk_rx = None;
        self.command_tx = None;
        self.current_frame = None;
        self.video_renderer.clear_frame();
        self.audio_clock.reset(0.0);
    }

    /// Handle window resize
    pub fn resize(&mut self, new_size: winit::dpi::PhysicalSize<u32>) {
        self.render_ctx.resize(new_size);
        self.video_renderer.update_transform(
            &self.render_ctx.queue,
            new_size.width,
            new_size.height,
        );
    }

    /// Handle winit event
    pub fn handle_event(&mut self, window: &winit::window::Window, event: &winit::event::WindowEvent) -> bool {
        let response = self.egui_state.on_window_event(window, event);
        response.consumed
    }

    /// Update and render a frame
    pub fn update(&mut self, window: &winit::window::Window) -> Result<()> {
        // Frame pacing: wait until it's time for the next frame
        if let Some(last_time) = self.last_frame_time {
            let elapsed = last_time.elapsed();
            if elapsed < self.target_frame_duration {
                let remaining = self.target_frame_duration - elapsed;
                // Use spin-wait for precision (sleep is too coarse)
                if remaining > std::time::Duration::from_millis(2) {
                    std::thread::sleep(remaining - std::time::Duration::from_millis(1));
                }
                // Spin for the remaining time
                while last_time.elapsed() < self.target_frame_duration {
                    std::hint::spin_loop();
                }
            }
        }
        self.last_frame_time = Some(std::time::Instant::now());

        // Check for file dialog result
        if let Some(rx) = &self.pending_file {
            if let Ok(path_opt) = rx.try_recv() {
                self.pending_file = None;
                if let Some(path) = path_opt {
                    if let Err(e) = self.open_file(path) {
                        self.error_message = Some(format!("Failed to open file: {}", e));
                    }
                }
            }
        }

        // Pump audio chunks from decoder to output (only when playing and buffer has space)
        let is_playing = self.state.playing.load(Ordering::SeqCst);
        if is_playing {
            if let (Some(rx), Some(output)) = (&self.audio_chunk_rx, &self.audio_output) {
                // Only pump while ring buffer has space - leave excess in channel for backpressure
                while output.has_space() {
                    match rx.try_recv() {
                        Ok(chunk) => {
                            output.push(chunk);
                        }
                        Err(_) => break, // Channel empty
                    }
                }
            }
        }

        // Get frame from buffer based on audio time
        let audio_time = self.audio_clock.get_time();
        *self.state.position.lock() = audio_time;

        if let Some(fb) = &self.frame_buffer {
            // Check if we need to sync after seek - if frames are in the future, sync clock to them
            // Only sync when seeking is complete (seeking flag is false)
            let audio_time = if self.state.need_sync.load(Ordering::SeqCst)
                && !self.state.seeking.load(Ordering::SeqCst)
            {
                if let Some(first_pts) = fb.peek_pts() {
                    // If the first frame is significantly in the future (but not too far - max 5s),
                    // sync the audio clock to it. The 5s limit prevents syncing to stale frames
                    // from before a backward seek.
                    let delta = first_pts - audio_time;
                    if delta > 0.1 && delta < 5.0 {
                        log::debug!("Syncing audio clock: {:.3}s -> {:.3}s", audio_time, first_pts);
                        self.audio_clock.reset(first_pts);
                    }
                    self.state.need_sync.store(false, Ordering::SeqCst);
                }
                // Re-read audio time after potential reset
                let new_time = self.audio_clock.get_time();
                *self.state.position.lock() = new_time;
                new_time
            } else {
                audio_time
            };

            if let Some(frame) = fb.pop_for_time(audio_time) {
                // If this is first frame after seek and need_sync is still set, sync to this frame
                if self.state.need_sync.swap(false, Ordering::SeqCst) {
                    log::debug!("First frame after seek: PTS={:.3}s", frame.pts());
                }

                self.video_renderer.upload_frame(
                    &self.render_ctx.device,
                    &self.render_ctx.queue,
                    &frame,
                );
                self.video_renderer.update_transform(
                    &self.render_ctx.queue,
                    self.render_ctx.size.width,
                    self.render_ctx.size.height,
                );
                self.current_frame = Some(frame);
            }
        }

        // Get surface texture
        let output = self.render_ctx.surface.get_current_texture()?;
        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        // Create command encoder
        let mut encoder =
            self.render_ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Render Encoder"),
                });

        // Render video
        self.video_renderer.render(&mut encoder, &view);

        // Build UI - gather state needed for UI
        let position = *self.state.position.lock();
        let duration = self.state.duration.lock().unwrap_or(1.0);
        let playing = self.state.playing.load(Ordering::SeqCst);
        let ended = self.state.ended.load(Ordering::SeqCst);
        let has_video = self.frame_buffer.is_some();

        // Pause audio clock when video ends (demuxer thread sets ended flag but can't access audio clock)
        if ended {
            self.audio_clock.pause();
            // Update duration to actual end position (container metadata is often inaccurate)
            if position > duration {
                *self.state.duration.lock() = Some(position);
            }
        }

        let raw_input = self.egui_state.take_egui_input(window);

        // Capture UI actions to handle after egui run (due to borrow rules)
        let mut seek_request: Option<f64> = None;
        let mut toggle_play_request = false;
        let mut stop_request = false;
        let mut toggle_fullscreen_request = false;

        // Run egui
        let full_output = self.egui_ctx.run(raw_input, |ctx| {
            // Detect double-click on video area (excludes control panel)
            egui::Area::new(egui::Id::new("video_click_area"))
                .fixed_pos(egui::pos2(0.0, 0.0))
                .order(egui::Order::Background)
                .show(ctx, |ui| {
                    let screen_rect = ctx.available_rect();
                    // Video area is everything except bottom 80px (control panel)
                    let video_rect = egui::Rect::from_min_max(
                        screen_rect.min,
                        egui::pos2(screen_rect.max.x, (screen_rect.max.y - 80.0).max(0.0)),
                    );
                    let response = ui.allocate_rect(video_rect, egui::Sense::click());
                    if response.double_clicked() {
                        toggle_fullscreen_request = true;
                    }
                });

            // Bottom panel for controls (opaque background)
            egui::TopBottomPanel::bottom("controls")
                .frame(egui::Frame::new()
                    .fill(egui::Color32::from_rgb(30, 30, 30))
                    .inner_margin(egui::Margin::symmetric(8, 8)))
                .show(ctx, |ui| {
                // Seek bar - full width using scoped spacing
                // Disable if no video loaded
                let mut seek_pos = self.ui_seek_position.unwrap_or(position);

                ui.scope(|ui| {
                    ui.spacing_mut().slider_width = ui.available_width() - 16.0;

                    // Only enable seek bar if video is loaded
                    if !has_video {
                        ui.disable();
                    }

                    let slider = egui::Slider::new(&mut seek_pos, 0.0..=duration.max(0.1))
                        .show_value(false)
                        .trailing_fill(true);
                    let response = ui.add(slider);

                    if has_video && response.dragged() {
                        self.ui_seek_position = Some(seek_pos);
                    } else if has_video && response.drag_stopped() {
                        // Request seek when drag ends
                        if let Some(pos) = self.ui_seek_position.take() {
                            seek_request = Some(pos);
                        }
                    } else if has_video && response.clicked() {
                        // Also seek on click
                        seek_request = Some(seek_pos);
                    }
                });

                // Time display and controls on same row
                ui.add_space(4.0);

                // Icon size for buttons
                let icon_size = 21.0;

                ui.horizontal(|ui| {
                    // Open file button (disabled while dialog is open)
                    let dialog_open = self.pending_file.is_some();
                    let open_btn = egui::Button::new(egui::RichText::new("📂").size(icon_size));
                    if ui.add_enabled(!dialog_open, open_btn).on_hover_text("Open file").clicked() {
                        // Spawn file dialog in background thread
                        let (tx, rx) = channel::bounded(1);
                        self.pending_file = Some(rx);
                        thread::spawn(move || {
                            let path = rfd::FileDialog::new()
                                .add_filter("Video", &["mp4", "mkv", "webm", "avi", "mov"])
                                .pick_file();
                            let _ = tx.send(path);
                        });
                    }

                    ui.separator();

                    // Play/Pause/Replay button - disabled if no video
                    let (play_icon, play_tooltip) = if ended {
                        ("⏮", "Replay")
                    } else if playing {
                        ("⏸", "Pause")
                    } else {
                        ("▶", "Play")
                    };
                    let play_btn = egui::Button::new(egui::RichText::new(play_icon).size(icon_size));
                    if ui.add_enabled(has_video, play_btn).on_hover_text(play_tooltip).clicked() {
                        if ended {
                            // Replay from beginning
                            seek_request = Some(0.0);
                        } else {
                            toggle_play_request = true;
                        }
                    }

                    // Stop button - disabled if no video
                    let stop_btn = egui::Button::new(egui::RichText::new("⏹").size(icon_size));
                    if ui.add_enabled(has_video, stop_btn).on_hover_text("Stop").clicked() {
                        stop_request = true;
                    }

                    // Fullscreen button
                    let fs_icon = if self.window.fullscreen().is_some() { "⛶" } else { "⛶" };
                    if ui.button(egui::RichText::new(fs_icon).size(icon_size)).on_hover_text("Toggle fullscreen").clicked() {
                        toggle_fullscreen_request = true;
                    }

                    ui.separator();

                    // Time display with ended indicator
                    let time_text = if ended {
                        format!("{} / {} (Ended)", format_time(position), format_time(duration))
                    } else {
                        format!("{} / {}", format_time(position), format_time(duration))
                    };
                    ui.label(time_text);

                    // Right-align volume controls
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        // Volume slider (rightmost in RTL, so appears on the right)
                        let vol_slider = egui::Slider::new(&mut self.ui_volume, 0.0..=1.0)
                            .show_value(false);
                        if ui.add_sized([100.0, 24.0], vol_slider).changed() {
                            if let Some(output) = &self.audio_output {
                                output.set_volume(self.ui_volume);
                            }
                            // Update pre-mute volume if not muted
                            if self.ui_volume > 0.0 {
                                self.ui_pre_mute_volume = self.ui_volume;
                            }
                        }

                        // Mute button (to the left of volume slider)
                        let (mute_icon, mute_tooltip) = if self.ui_volume == 0.0 { ("🔇", "Unmute") } else { ("🔊", "Mute") };
                        if ui.button(egui::RichText::new(mute_icon).size(icon_size)).on_hover_text(mute_tooltip).clicked() {
                            if self.ui_volume == 0.0 {
                                // Unmute - restore previous volume
                                self.ui_volume = self.ui_pre_mute_volume.max(0.5);
                            } else {
                                // Mute - save current volume and set to 0
                                self.ui_pre_mute_volume = self.ui_volume;
                                self.ui_volume = 0.0;
                            }
                            if let Some(output) = &self.audio_output {
                                output.set_volume(self.ui_volume);
                            }
                        }
                    });
                });

                ui.add_space(8.0);
            });

            // Error dialog
            if let Some(error) = self.error_message.clone() {
                egui::Window::new("Error")
                    .collapsible(false)
                    .resizable(false)
                    .show(ctx, |ui| {
                        ui.label(&error);
                        if ui.button("OK").clicked() {
                            self.error_message = None;
                        }
                    });
            }
        });

        self.egui_state.handle_platform_output(window, full_output.platform_output);

        let clipped_primitives = self.egui_ctx.tessellate(full_output.shapes, full_output.pixels_per_point);

        for (id, image_delta) in &full_output.textures_delta.set {
            self.egui_renderer.update_texture(
                &self.render_ctx.device,
                &self.render_ctx.queue,
                *id,
                image_delta,
            );
        }

        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.render_ctx.size.width, self.render_ctx.size.height],
            pixels_per_point: window.scale_factor() as f32,
        };

        self.egui_renderer.update_buffers(
            &self.render_ctx.device,
            &self.render_ctx.queue,
            &mut encoder,
            &clipped_primitives,
            &screen_descriptor,
        );

        // Render egui
        let render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("egui Render Pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        self.egui_renderer.render(
            &mut render_pass.forget_lifetime(),
            &clipped_primitives,
            &screen_descriptor,
        );

        for id in &full_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }

        // Submit
        self.render_ctx.queue.submit(std::iter::once(encoder.finish()));
        output.present();

        // Handle UI requests (after rendering to avoid borrow conflicts)
        if toggle_play_request {
            self.toggle_play();
        }
        if stop_request {
            self.stop();
        }
        if toggle_fullscreen_request {
            self.toggle_fullscreen();
        }
        if let Some(target) = seek_request {
            self.perform_seek(target);
        }

        Ok(())
    }

    /// Perform a seek to the target timestamp.
    fn perform_seek(&mut self, target: f64) {
        log::debug!("Seeking to {:.2}s", target);

        // If video had ended, resume playback
        let was_ended = self.state.ended.load(Ordering::SeqCst);
        if was_ended {
            self.state.ended.store(false, Ordering::SeqCst);
        }

        // Set seeking flag to pause decoder threads
        self.state.seeking.store(true, Ordering::SeqCst);

        // Set need_sync flag to sync audio clock to first video frame
        self.state.need_sync.store(true, Ordering::SeqCst);

        // Clear video frame buffer
        if let Some(fb) = &self.frame_buffer {
            fb.clear();
        }

        // Clear audio buffer and pending chunks
        if let Some(output) = &self.audio_output {
            output.clear();
        }
        // Drain the audio chunk channel
        if let Some(rx) = &self.audio_chunk_rx {
            while rx.try_recv().is_ok() {}
        }

        // Reset audio clock to target position
        self.audio_clock.reset(target);

        // Send seek command to demuxer (this will clear the seeking flag when done)
        if let Some(tx) = &self.command_tx {
            let _ = tx.send(PlayerCommand::Seek(target));
        }

        // Clear current frame to force fetch of new frame
        self.current_frame = None;

        // Resume playback after seek (if we were ended or paused)
        if was_ended {
            self.play();
        }
    }

    /// Check if playback is active
    pub fn is_playing(&self) -> bool {
        self.frame_buffer.is_some()
    }
}

/// Format seconds as MM:SS or HH:MM:SS for videos over an hour
fn format_time(seconds: f64) -> String {
    let total_secs = seconds as u64;
    let hours = total_secs / 3600;
    let mins = (total_secs % 3600) / 60;
    let secs = total_secs % 60;
    if hours > 0 {
        format!("{}:{:02}:{:02}", hours, mins, secs)
    } else {
        format!("{:02}:{:02}", mins, secs)
    }
}
