//! Audio decoding, output, and synchronization.

pub mod clock;
pub mod decoder;
pub mod output;

pub use clock::AudioClock;
pub use decoder::AudioDecoder;
pub use output::{AudioChunk, AudioOutput};
