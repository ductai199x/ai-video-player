//! Video decoder trait and software decoder implementation.

use anyhow::Result;
use ffmpeg_next as ffmpeg;

use super::frame::{CpuFrame, PixelFormat, VideoFrame};

/// Information about the video stream
#[derive(Debug, Clone)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    #[allow(dead_code)] // Available for progress display
    pub duration: Option<f64>,
    pub codec_name: String,
}

/// Trait for video decoders (software and hardware)
pub trait VideoDecoder: Send {
    /// Decode a packet, returning a frame if available.
    ///
    /// Video codecs often have B-frames, so one packet may not produce
    /// one frame immediately. Call this repeatedly with packets until
    /// all frames are extracted.
    fn decode(&mut self, packet: &ffmpeg::Packet) -> Result<Option<VideoFrame>>;

    /// Flush the decoder, returning any remaining frames.
    ///
    /// Call this at end of stream.
    fn flush(&mut self) -> Result<Vec<VideoFrame>>;

    /// Reset the decoder state (call after seeking).
    ///
    /// Clears internal buffers without sending EOF.
    fn reset(&mut self);

    /// Get video stream information.
    fn info(&self) -> &VideoInfo;
}

/// Software video decoder using FFmpeg
pub struct SoftwareDecoder {
    decoder: ffmpeg::decoder::Video,
    info: VideoInfo,
    time_base: f64,
}

impl SoftwareDecoder {
    /// Create a new software decoder for the given stream.
    pub fn new(stream: &ffmpeg::Stream) -> Result<Self> {
        let context = ffmpeg::codec::context::Context::from_parameters(stream.parameters())?;
        let decoder = context.decoder().video()?;

        let time_base = stream.time_base();
        let time_base_f64 = time_base.numerator() as f64 / time_base.denominator() as f64;

        let fps = stream
            .avg_frame_rate()
            .numerator() as f64
            / stream.avg_frame_rate().denominator().max(1) as f64;

        let duration = if stream.duration() > 0 {
            Some(stream.duration() as f64 * time_base_f64)
        } else {
            None
        };

        let info = VideoInfo {
            width: decoder.width(),
            height: decoder.height(),
            fps: if fps > 0.0 { fps } else { 30.0 }, // Default to 30fps if unknown
            duration,
            codec_name: decoder
                .codec()
                .map(|c| c.name().to_string())
                .unwrap_or_else(|| "unknown".to_string()),
        };

        log::info!(
            "Video decoder initialized: {}x{} @ {:.2}fps, codec: {}",
            info.width,
            info.height,
            info.fps,
            info.codec_name
        );

        Ok(Self {
            decoder,
            info,
            time_base: time_base_f64,
        })
    }

    /// Convert a decoded FFmpeg frame to our VideoFrame format.
    fn convert_frame(&self, frame: &ffmpeg::frame::Video) -> Result<VideoFrame> {
        let pts = frame.pts().unwrap_or(0) as f64 * self.time_base;

        // If already YUV420P, we can copy directly
        if frame.format() == ffmpeg::format::Pixel::YUV420P {
            let width = frame.width();
            let height = frame.height();

            let y_stride = frame.stride(0);
            let u_stride = frame.stride(1);
            let v_stride = frame.stride(2);

            // Copy Y plane
            let y_data: Vec<u8> = frame.data(0)[..y_stride * height as usize].to_vec();

            // Copy U plane (half height for 4:2:0)
            let uv_height = height as usize / 2;
            let u_data: Vec<u8> = frame.data(1)[..u_stride * uv_height].to_vec();
            let v_data: Vec<u8> = frame.data(2)[..v_stride * uv_height].to_vec();

            Ok(VideoFrame::Cpu(CpuFrame {
                y_data,
                u_data,
                v_data,
                y_stride,
                u_stride,
                v_stride,
                width,
                height,
                pts,
                format: PixelFormat::Yuv420p,
            }))
        } else {
            // Need to convert to YUV420P - create scaler on demand
            let mut scaler = ffmpeg::software::scaling::Context::get(
                frame.format(),
                frame.width(),
                frame.height(),
                ffmpeg::format::Pixel::YUV420P,
                frame.width(),
                frame.height(),
                ffmpeg::software::scaling::Flags::BILINEAR,
            )?;

            let mut output = ffmpeg::frame::Video::empty();
            scaler.run(frame, &mut output)?;

            let width = output.width();
            let height = output.height();

            let y_stride = output.stride(0);
            let u_stride = output.stride(1);
            let v_stride = output.stride(2);

            let y_data: Vec<u8> = output.data(0)[..y_stride * height as usize].to_vec();
            let uv_height = height as usize / 2;
            let u_data: Vec<u8> = output.data(1)[..u_stride * uv_height].to_vec();
            let v_data: Vec<u8> = output.data(2)[..v_stride * uv_height].to_vec();

            Ok(VideoFrame::Cpu(CpuFrame {
                y_data,
                u_data,
                v_data,
                y_stride,
                u_stride,
                v_stride,
                width,
                height,
                pts,
                format: PixelFormat::Yuv420p,
            }))
        }
    }
}

impl VideoDecoder for SoftwareDecoder {
    fn decode(&mut self, packet: &ffmpeg::Packet) -> Result<Option<VideoFrame>> {
        self.decoder.send_packet(packet)?;

        let mut frame = ffmpeg::frame::Video::empty();
        match self.decoder.receive_frame(&mut frame) {
            Ok(()) => {
                let video_frame = self.convert_frame(&frame)?;
                // Log first few frames for debugging
                static FRAME_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let count = FRAME_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if count < 5 {
                    log::info!("Video frame #{}: pts={:.3}s", count, video_frame.pts());
                }
                Ok(Some(video_frame))
            }
            Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    fn flush(&mut self) -> Result<Vec<VideoFrame>> {
        self.decoder.send_eof()?;

        let mut frames = Vec::new();
        let mut frame = ffmpeg::frame::Video::empty();

        loop {
            match self.decoder.receive_frame(&mut frame) {
                Ok(()) => {
                    frames.push(self.convert_frame(&frame)?);
                }
                Err(ffmpeg::Error::Eof) => break,
                Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => break,
                Err(e) => return Err(e.into()),
            }
        }

        Ok(frames)
    }

    fn reset(&mut self) {
        // Flush decoder buffers without sending EOF (for seeking)
        self.decoder.flush();
    }

    fn info(&self) -> &VideoInfo {
        &self.info
    }
}
