//! Audio decoder using FFmpeg.

use anyhow::Result;
use ffmpeg_next as ffmpeg;

/// Information about the audio stream
#[derive(Debug, Clone)]
#[allow(dead_code)] // Fields available for future use
pub struct AudioInfo {
    pub sample_rate: u32,
    pub channels: u16,
    pub duration: Option<f64>,
    pub codec_name: String,
}

/// Decoded audio samples with timing information
#[derive(Debug)]
pub struct AudioSamples {
    /// Interleaved f32 samples (L, R, L, R, ...)
    pub data: Vec<f32>,
    /// Number of channels
    pub channels: u16,
    /// Presentation timestamp in seconds
    pub pts: f64,
}

/// Audio decoder using FFmpeg software decoding.
pub struct AudioDecoder {
    decoder: ffmpeg::decoder::Audio,
    resampler: Option<ffmpeg::software::resampling::Context>,
    #[allow(dead_code)] // Available for future use
    info: AudioInfo,
    time_base: f64,
    target_sample_rate: u32,
    target_channels: u16,
}

impl AudioDecoder {
    /// Create a new audio decoder for the given stream.
    pub fn new(stream: &ffmpeg::Stream, target_sample_rate: u32) -> Result<Self> {
        let context = ffmpeg::codec::context::Context::from_parameters(stream.parameters())?;
        let decoder = context.decoder().audio()?;

        let time_base = stream.time_base();
        let time_base_f64 = time_base.numerator() as f64 / time_base.denominator() as f64;

        let duration = if stream.duration() > 0 {
            Some(stream.duration() as f64 * time_base_f64)
        } else {
            None
        };

        let channels = decoder.channels() as u16;
        let target_channels = channels.min(2); // Max stereo output

        let info = AudioInfo {
            sample_rate: decoder.rate(),
            channels,
            duration,
            codec_name: decoder
                .codec()
                .map(|c| c.name().to_string())
                .unwrap_or_else(|| "unknown".to_string()),
        };

        log::info!(
            "Audio decoder initialized: {} Hz, {} channels, codec: {}",
            info.sample_rate,
            info.channels,
            info.codec_name
        );

        Ok(Self {
            decoder,
            resampler: None,
            info,
            time_base: time_base_f64,
            target_sample_rate,
            target_channels,
        })
    }

    /// Ensure resampler is initialized.
    fn ensure_resampler(&mut self) -> Result<&mut ffmpeg::software::resampling::Context> {
        if self.resampler.is_none() {
            let channel_layout = if self.target_channels == 1 {
                ffmpeg::ChannelLayout::MONO
            } else {
                ffmpeg::ChannelLayout::STEREO
            };

            let resampler = ffmpeg::software::resampling::Context::get(
                self.decoder.format(),
                self.decoder.channel_layout(),
                self.decoder.rate(),
                ffmpeg::format::Sample::F32(ffmpeg::format::sample::Type::Packed),
                channel_layout,
                self.target_sample_rate,
            )?;
            self.resampler = Some(resampler);
        }
        Ok(self.resampler.as_mut().unwrap())
    }

    /// Convert decoded frame to f32 samples.
    fn convert_frame(&mut self, frame: &ffmpeg::frame::Audio) -> Result<AudioSamples> {
        let pts = frame.pts().unwrap_or(0) as f64 * self.time_base;

        let resampler = self.ensure_resampler()?;

        let mut output = ffmpeg::frame::Audio::empty();
        resampler.run(frame, &mut output)?;

        // Get the output data as f32 samples
        let sample_count = output.samples();
        let channels = self.target_channels as usize;
        let total_samples = sample_count * channels;

        let data: Vec<f32> = if output.is_packed() {
            // Packed: all samples in plane 0
            let bytes = output.data(0);
            let float_slice: &[f32] =
                unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, total_samples) };
            float_slice.to_vec()
        } else {
            // Planar: separate plane per channel (shouldn't happen with F32 Packed output)
            let mut samples = Vec::with_capacity(total_samples);
            for i in 0..sample_count {
                for ch in 0..channels {
                    let bytes = output.data(ch);
                    let sample = f32::from_ne_bytes([
                        bytes[i * 4],
                        bytes[i * 4 + 1],
                        bytes[i * 4 + 2],
                        bytes[i * 4 + 3],
                    ]);
                    samples.push(sample);
                }
            }
            samples
        };

        Ok(AudioSamples {
            data,
            channels: self.target_channels,
            pts,
        })
    }

    /// Decode a packet, returning samples if available.
    pub fn decode(&mut self, packet: &ffmpeg::Packet) -> Result<Option<AudioSamples>> {
        self.decoder.send_packet(packet)?;

        let mut frame = ffmpeg::frame::Audio::empty();
        match self.decoder.receive_frame(&mut frame) {
            Ok(()) => {
                let samples = self.convert_frame(&frame)?;
                // Log first few audio frames for debugging
                static FRAME_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let count = FRAME_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if count < 5 {
                    log::info!(
                        "Audio frame #{}: pts={:.3}s, samples={}",
                        count,
                        samples.pts,
                        samples.data.len()
                    );
                }
                Ok(Some(samples))
            }
            Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Flush the decoder.
    #[allow(dead_code)] // Available for end-of-stream handling
    pub fn flush(&mut self) -> Result<Vec<AudioSamples>> {
        self.decoder.send_eof()?;

        let mut samples_list = Vec::new();
        let mut frame = ffmpeg::frame::Audio::empty();

        loop {
            match self.decoder.receive_frame(&mut frame) {
                Ok(()) => {
                    samples_list.push(self.convert_frame(&frame)?);
                }
                Err(ffmpeg::Error::Eof) => break,
                Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => break,
                Err(e) => return Err(e.into()),
            }
        }

        // Also flush the resampler
        if let Some(resampler) = &mut self.resampler {
            if let Some(delay) = resampler.delay() {
                if delay.output > 0 {
                    let mut output = ffmpeg::frame::Audio::empty();
                    if resampler.flush(&mut output).is_ok() && output.samples() > 0 {
                        let sample_count = output.samples();
                        let channels = self.target_channels as usize;
                        let total_samples = sample_count * channels;
                        let bytes = output.data(0);
                        let float_slice: &[f32] = unsafe {
                            std::slice::from_raw_parts(bytes.as_ptr() as *const f32, total_samples)
                        };
                        samples_list.push(AudioSamples {
                            data: float_slice.to_vec(),
                            channels: self.target_channels,
                            pts: 0.0, // PTS not meaningful for flushed samples
                        });
                    }
                }
            }
        }

        Ok(samples_list)
    }

    /// Reset decoder state (call after seeking).
    pub fn reset(&mut self) {
        self.decoder.flush();
        // Recreate resampler on next decode
        self.resampler = None;
    }

    /// Get audio stream information.
    #[allow(dead_code)]
    pub fn info(&self) -> &AudioInfo {
        &self.info
    }

    /// Get target sample rate.
    #[allow(dead_code)]
    pub fn target_sample_rate(&self) -> u32 {
        self.target_sample_rate
    }

    /// Get target channel count.
    #[allow(dead_code)]
    pub fn target_channels(&self) -> u16 {
        self.target_channels
    }
}
