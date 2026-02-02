//! FFmpeg-based demuxer for extracting video/audio packets from media files.

use std::path::Path;

use anyhow::Result;
use ffmpeg_next as ffmpeg;

/// Packet types returned by the demuxer
pub enum DemuxPacket {
    Video(ffmpeg::Packet),
    Audio(ffmpeg::Packet),
    /// End of file reached
    Eof,
}

impl std::fmt::Debug for DemuxPacket {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Video(_) => write!(f, "Video(Packet)"),
            Self::Audio(_) => write!(f, "Audio(Packet)"),
            Self::Eof => write!(f, "Eof"),
        }
    }
}

/// Information about the media file
#[derive(Debug, Clone)]
pub struct MediaInfo {
    pub duration: Option<f64>,
    pub has_video: bool,
    pub has_audio: bool,
    pub format_name: String,
}

/// FFmpeg-based demuxer.
pub struct Demuxer {
    input: ffmpeg::format::context::Input,
    video_stream_index: Option<usize>,
    audio_stream_index: Option<usize>,
    info: MediaInfo,
    /// Counter for packets after seek (for debug logging)
    packets_since_seek: u64,
}

impl Demuxer {
    /// Open a media file for demuxing.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        log::info!("Opening media file: {}", path.display());

        let input = ffmpeg::format::input(path)?;

        let video_stream_index = input
            .streams()
            .best(ffmpeg::media::Type::Video)
            .map(|s| s.index());

        let audio_stream_index = input
            .streams()
            .best(ffmpeg::media::Type::Audio)
            .map(|s| s.index());

        let duration = if input.duration() > 0 {
            Some(input.duration() as f64 / ffmpeg::ffi::AV_TIME_BASE as f64)
        } else {
            None
        };

        let format_name = input
            .format()
            .name()
            .split(',')
            .next()
            .unwrap_or("unknown")
            .to_string();

        let info = MediaInfo {
            duration,
            has_video: video_stream_index.is_some(),
            has_audio: audio_stream_index.is_some(),
            format_name,
        };

        log::info!(
            "Media info: format={}, duration={:.2?}s, video={}, audio={}",
            info.format_name,
            info.duration,
            info.has_video,
            info.has_audio
        );

        Ok(Self {
            input,
            video_stream_index,
            audio_stream_index,
            info,
            packets_since_seek: u64::MAX, // Don't log initially
        })
    }

    /// Read the next packet from the file.
    ///
    /// Returns `DemuxPacket::Eof` when no more packets are available.
    pub fn read_packet(&mut self) -> Result<DemuxPacket> {
        loop {
            match self.input.packets().next() {
                Some((stream, packet)) => {
                    let stream_index = stream.index();

                    if Some(stream_index) == self.video_stream_index {
                        // Log first few video packets after seek
                        if self.packets_since_seek < 3 {
                            let time_base = stream.time_base();
                            let pts = packet.pts().unwrap_or(0) as f64
                                * time_base.numerator() as f64
                                / time_base.denominator() as f64;
                            log::info!("Demuxer: video packet #{} after seek, PTS={:.3}s", self.packets_since_seek, pts);
                            self.packets_since_seek += 1;
                        }
                        return Ok(DemuxPacket::Video(packet));
                    } else if Some(stream_index) == self.audio_stream_index {
                        return Ok(DemuxPacket::Audio(packet));
                    }
                    // Skip other streams (subtitles, data, etc.)
                    continue;
                }
                None => return Ok(DemuxPacket::Eof),
            }
        }
    }

    /// Seek to a position in the file.
    ///
    /// `timestamp` is in seconds.
    pub fn seek(&mut self, timestamp: f64) -> Result<()> {
        let ts = (timestamp * ffmpeg::ffi::AV_TIME_BASE as f64) as i64;

        // Reset packet counter for debug logging
        self.packets_since_seek = 0;

        // Seek to a keyframe at or before the target timestamp.
        // Use 0 as minimum (not i64::MIN) to avoid issues with some containers.
        // The range 0..ts+1 means "find keyframe between 0 and ts (inclusive)".
        match self.input.seek(ts, 0..(ts + 1)) {
            Ok(()) => {
                log::info!("Seek successful to {:.2}s (ts={})", timestamp, ts);
            }
            Err(e) => {
                log::warn!("Seek to {:.2}s failed: {}, trying alternative method", timestamp, e);
                // Try seeking to beginning then forward if backward seek failed
                if timestamp > 0.0 {
                    self.input.seek(0, 0..1)?;
                    self.input.seek(ts, 0..(ts + 1))?;
                } else {
                    self.input.seek(0, 0..1)?;
                }
            }
        }

        Ok(())
    }

    /// Get the video stream, if available.
    pub fn video_stream(&self) -> Option<ffmpeg::Stream<'_>> {
        self.video_stream_index
            .map(|idx| self.input.stream(idx).unwrap())
    }

    /// Get the audio stream, if available.
    pub fn audio_stream(&self) -> Option<ffmpeg::Stream<'_>> {
        self.audio_stream_index
            .map(|idx| self.input.stream(idx).unwrap())
    }

    /// Get media info.
    pub fn info(&self) -> &MediaInfo {
        &self.info
    }
}
