//! Audio output using cpal with ring buffer.

use std::sync::Arc;

use anyhow::Result;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use crossbeam::queue::ArrayQueue;
use parking_lot::Mutex;

use super::clock::AudioClock;

/// A chunk of audio samples to be played
#[derive(Clone, Debug)]
pub struct AudioChunk {
    pub samples: Vec<f32>,
    pub channels: u16,
}

/// Audio output device with ring buffer.
pub struct AudioOutput {
    _stream: cpal::Stream,
    ring_buffer: Arc<ArrayQueue<AudioChunk>>,
    #[allow(dead_code)] // Available for future use
    clock: Arc<AudioClock>,
    sample_rate: u32,
    channels: u16,
    volume: Arc<Mutex<f32>>,
}

impl AudioOutput {
    /// Create a new audio output device.
    ///
    /// Returns the audio output and its associated clock.
    pub fn new(clock: Arc<AudioClock>) -> Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| anyhow::anyhow!("No audio output device found"))?;

        log::info!("Audio device: {}", device.name().unwrap_or_default());

        let config = device.default_output_config()?;
        log::info!("Audio config: {:?}", config);

        let sample_rate = config.sample_rate().0;
        let channels = config.channels();

        clock.set_sample_rate(sample_rate);

        // Ring buffer holds ~1 second of audio in chunks
        let ring_buffer = Arc::new(ArrayQueue::new(100));
        let volume = Arc::new(Mutex::new(1.0f32));

        let ring_buffer_clone = ring_buffer.clone();
        let clock_clone = clock.clone();
        let volume_clone = volume.clone();

        let stream = match config.sample_format() {
            cpal::SampleFormat::F32 => Self::build_stream::<f32>(
                &device,
                &config.into(),
                ring_buffer_clone,
                clock_clone,
                volume_clone,
                channels,
            )?,
            cpal::SampleFormat::I16 => Self::build_stream::<i16>(
                &device,
                &config.into(),
                ring_buffer_clone,
                clock_clone,
                volume_clone,
                channels,
            )?,
            cpal::SampleFormat::U16 => Self::build_stream::<u16>(
                &device,
                &config.into(),
                ring_buffer_clone,
                clock_clone,
                volume_clone,
                channels,
            )?,
            _ => return Err(anyhow::anyhow!("Unsupported sample format")),
        };

        stream.play()?;

        Ok(Self {
            _stream: stream,
            ring_buffer,
            clock,
            sample_rate,
            channels,
            volume,
        })
    }

    fn build_stream<T: cpal::Sample + cpal::SizedSample + cpal::FromSample<f32>>(
        device: &cpal::Device,
        config: &cpal::StreamConfig,
        ring_buffer: Arc<ArrayQueue<AudioChunk>>,
        clock: Arc<AudioClock>,
        volume: Arc<Mutex<f32>>,
        output_channels: u16,
    ) -> Result<cpal::Stream> {
        // Buffer for current chunk being played
        let current_chunk: Arc<Mutex<Option<(AudioChunk, usize)>>> = Arc::new(Mutex::new(None));

        let stream = device.build_output_stream(
            config,
            move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
                let paused = clock.is_paused();
                let vol = *volume.lock();

                let mut samples_written = 0usize;

                for sample in data.iter_mut() {
                    if paused {
                        *sample = T::EQUILIBRIUM;
                        continue;
                    }

                    let mut chunk_guard = current_chunk.lock();

                    // Get or load a chunk
                    let value = if let Some((chunk, pos)) = chunk_guard.as_mut() {
                        if *pos < chunk.samples.len() {
                            let val = chunk.samples[*pos] * vol;
                            *pos += 1;
                            val
                        } else {
                            // Chunk exhausted, try to get a new one
                            *chunk_guard = ring_buffer.pop().map(|c| (c, 0));
                            if let Some((new_chunk, pos)) = chunk_guard.as_mut() {
                                if *pos < new_chunk.samples.len() {
                                    let val = new_chunk.samples[*pos] * vol;
                                    *pos += 1;
                                    val
                                } else {
                                    0.0
                                }
                            } else {
                                0.0
                            }
                        }
                    } else {
                        // No current chunk, try to get one
                        *chunk_guard = ring_buffer.pop().map(|c| (c, 0));
                        if let Some((new_chunk, pos)) = chunk_guard.as_mut() {
                            if *pos < new_chunk.samples.len() {
                                let val = new_chunk.samples[*pos] * vol;
                                *pos += 1;
                                val
                            } else {
                                0.0
                            }
                        } else {
                            0.0
                        }
                    };

                    *sample = T::from_sample(value);
                    samples_written += 1;
                }

                // Update clock based on samples written (in frames, not individual samples)
                if !paused && samples_written > 0 {
                    let frames_written = samples_written / output_channels as usize;
                    clock.add_samples(frames_written as u64);
                }
            },
            |err| {
                log::error!("Audio stream error: {}", err);
            },
            None,
        )?;

        Ok(stream)
    }

    /// Push audio samples to the ring buffer.
    ///
    /// The samples should be interleaved and match the device channel count.
    pub fn push(&self, chunk: AudioChunk) -> bool {
        // Convert channel count if needed
        let chunk = if chunk.channels != self.channels {
            self.convert_channels(chunk)
        } else {
            chunk
        };

        let result = self.ring_buffer.push(chunk);
        if result.is_err() {
            log::warn!("Audio ring buffer full, dropping chunk");
        }
        result.is_ok()
    }

    /// Convert between mono/stereo.
    fn convert_channels(&self, chunk: AudioChunk) -> AudioChunk {
        let samples = if chunk.channels == 1 && self.channels == 2 {
            // Mono to stereo: duplicate each sample
            chunk.samples.iter().flat_map(|&s| [s, s]).collect()
        } else if chunk.channels == 2 && self.channels == 1 {
            // Stereo to mono: average pairs
            chunk
                .samples
                .chunks(2)
                .map(|pair| (pair[0] + pair.get(1).copied().unwrap_or(pair[0])) / 2.0)
                .collect()
        } else {
            // For other conversions, just take first N channels or pad with zeros
            let mut samples = Vec::with_capacity(
                chunk.samples.len() / chunk.channels as usize * self.channels as usize,
            );
            for frame in chunk.samples.chunks(chunk.channels as usize) {
                for ch in 0..self.channels as usize {
                    samples.push(frame.get(ch).copied().unwrap_or(0.0));
                }
            }
            samples
        };

        AudioChunk {
            samples,
            channels: self.channels,
        }
    }

    /// Clear the ring buffer (for seeking).
    pub fn clear(&self) {
        while self.ring_buffer.pop().is_some() {}
    }

    /// Check if the ring buffer has space for more chunks.
    pub fn has_space(&self) -> bool {
        self.ring_buffer.len() < self.ring_buffer.capacity()
    }

    /// Get the current buffer fill level (0.0 to 1.0).
    #[allow(dead_code)]
    pub fn buffer_level(&self) -> f32 {
        self.ring_buffer.len() as f32 / self.ring_buffer.capacity() as f32
    }

    /// Get the sample rate.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Get the channel count.
    #[allow(dead_code)]
    pub fn channels(&self) -> u16 {
        self.channels
    }

    /// Get the audio clock.
    #[allow(dead_code)]
    pub fn clock(&self) -> &Arc<AudioClock> {
        &self.clock
    }

    /// Set the volume (0.0 to 1.0).
    pub fn set_volume(&self, vol: f32) {
        *self.volume.lock() = vol.clamp(0.0, 1.0);
    }

    /// Get the current volume.
    #[allow(dead_code)]
    pub fn volume(&self) -> f32 {
        *self.volume.lock()
    }
}
