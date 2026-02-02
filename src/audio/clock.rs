//! Audio clock - the master clock for A/V synchronization.
//!
//! The audio clock tracks playback position based on the number of
//! samples that have been played by the audio output device.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Atomic f64 implementation using bit casting
struct AtomicF64(AtomicU64);

impl AtomicF64 {
    fn new(val: f64) -> Self {
        Self(AtomicU64::new(val.to_bits()))
    }

    fn load(&self, order: Ordering) -> f64 {
        f64::from_bits(self.0.load(order))
    }

    fn store(&self, val: f64, order: Ordering) {
        self.0.store(val.to_bits(), order);
    }
}

/// Audio clock for A/V synchronization.
///
/// The audio device callback increments `samples_played` as samples are
/// consumed. The render thread queries `get_time()` to determine which
/// video frame to display.
pub struct AudioClock {
    /// Base PTS (presentation timestamp) at the start of playback or after seek
    base_pts: AtomicF64,
    /// Number of samples played since base_pts was set
    samples_played: AtomicU64,
    /// Sample rate (e.g., 48000)
    sample_rate: AtomicU32,
    /// Whether playback is paused
    paused: std::sync::atomic::AtomicBool,
}

impl AudioClock {
    /// Create a new audio clock with the given sample rate.
    pub fn new(sample_rate: u32) -> Self {
        Self {
            base_pts: AtomicF64::new(0.0),
            samples_played: AtomicU64::new(0),
            sample_rate: AtomicU32::new(sample_rate),
            paused: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// Get the current playback time in seconds.
    pub fn get_time(&self) -> f64 {
        let base = self.base_pts.load(Ordering::SeqCst);
        let samples = self.samples_played.load(Ordering::SeqCst);
        let rate = self.sample_rate.load(Ordering::SeqCst) as f64;

        base + (samples as f64 / rate)
    }

    /// Add samples that have been played.
    ///
    /// Called by the audio output callback after playing samples.
    pub fn add_samples(&self, count: u64) {
        self.samples_played.fetch_add(count, Ordering::SeqCst);
    }

    /// Reset the clock to a new base PTS (called after seeking).
    pub fn reset(&self, new_base_pts: f64) {
        self.samples_played.store(0, Ordering::SeqCst);
        self.base_pts.store(new_base_pts, Ordering::SeqCst);
    }

    /// Set the sample rate.
    pub fn set_sample_rate(&self, rate: u32) {
        self.sample_rate.store(rate, Ordering::SeqCst);
    }

    /// Get the sample rate.
    #[allow(dead_code)]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate.load(Ordering::SeqCst)
    }

    /// Pause the clock.
    pub fn pause(&self) {
        self.paused.store(true, Ordering::SeqCst);
    }

    /// Resume the clock.
    pub fn resume(&self) {
        self.paused.store(false, Ordering::SeqCst);
    }

    /// Check if playback is paused.
    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::SeqCst)
    }
}

impl Default for AudioClock {
    fn default() -> Self {
        Self::new(48000) // Default to 48kHz
    }
}
