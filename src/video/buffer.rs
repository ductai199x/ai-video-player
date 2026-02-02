//! Thread-safe bounded frame buffer with blocking semantics.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use parking_lot::{Condvar, Mutex};

use super::frame::VideoFrame;

/// Thread-safe bounded frame buffer with blocking push semantics.
///
/// The producer (decoder thread) blocks when the buffer is full,
/// providing natural backpressure. The consumer (render thread)
/// can query frames by presentation time.
pub struct FrameBuffer {
    frames: Mutex<VecDeque<VideoFrame>>,
    capacity: usize,
    not_full: Condvar,
    not_empty: Condvar,
    closed: AtomicBool,
}

impl FrameBuffer {
    /// Create a new frame buffer with the given capacity.
    pub fn new(capacity: usize) -> Self {
        Self {
            frames: Mutex::new(VecDeque::with_capacity(capacity)),
            capacity,
            not_full: Condvar::new(),
            not_empty: Condvar::new(),
            closed: AtomicBool::new(false),
        }
    }

    /// Push a frame to the buffer. BLOCKS if buffer is full.
    ///
    /// Returns `false` if the buffer was closed (shutdown signal).
    pub fn push(&self, frame: VideoFrame) -> bool {
        let mut frames = self.frames.lock();

        // Wait until there's space or we're closed
        while frames.len() >= self.capacity {
            if self.closed.load(Ordering::SeqCst) {
                return false;
            }
            self.not_full.wait(&mut frames);
        }

        // Check again after waking
        if self.closed.load(Ordering::SeqCst) {
            return false;
        }

        frames.push_back(frame);
        self.not_empty.notify_one();
        true
    }

    /// Push a frame with timeout. Returns `false` if timed out or closed.
    #[allow(dead_code)]
    pub fn push_timeout(&self, frame: VideoFrame, timeout: Duration) -> bool {
        let mut frames = self.frames.lock();

        // Wait until there's space, timeout, or closed
        while frames.len() >= self.capacity {
            if self.closed.load(Ordering::SeqCst) {
                return false;
            }
            let result = self.not_full.wait_for(&mut frames, timeout);
            if result.timed_out() {
                return false;
            }
        }

        if self.closed.load(Ordering::SeqCst) {
            return false;
        }

        frames.push_back(frame);
        self.not_empty.notify_one();
        true
    }

    /// Get frame for target time.
    ///
    /// This is NON-BLOCKING - returns `None` if no suitable frame is available.
    /// Returns the first frame if its PTS is at or before target_time.
    pub fn pop_for_time(&self, target_time: f64) -> Option<VideoFrame> {
        let mut frames = self.frames.lock();

        if frames.is_empty() {
            return None;
        }

        // Simple approach: return the first frame if it's time to show it
        // A frame is ready if its PTS <= target_time (with small tolerance)
        const EPSILON: f64 = 0.002; // 2ms tolerance
        let first_pts = frames[0].pts();

        if first_pts <= target_time + EPSILON {
            let frame = frames.pop_front();
            self.not_full.notify_one();
            return frame;
        }

        // First frame is in the future - wait
        None
    }

    /// Peek at the next frame's PTS without removing it.
    pub fn peek_pts(&self) -> Option<f64> {
        let frames = self.frames.lock();
        frames.front().map(|f| f.pts())
    }

    /// Get the number of frames currently in the buffer.
    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.frames.lock().len()
    }

    /// Check if buffer is empty.
    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.frames.lock().is_empty()
    }

    /// Clear all frames from the buffer (for seeking).
    pub fn clear(&self) {
        let mut frames = self.frames.lock();
        frames.clear();
        self.not_full.notify_all();
    }

    /// Close the buffer (for shutdown).
    ///
    /// This will wake up any blocked producers and signal them to stop.
    pub fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        self.not_full.notify_all();
        self.not_empty.notify_all();
    }

    /// Check if buffer is closed.
    #[allow(dead_code)]
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }

    /// Reopen the buffer (after seek).
    #[allow(dead_code)]
    pub fn reopen(&self) {
        self.closed.store(false, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video::frame::{CpuFrame, PixelFormat};

    fn make_frame(pts: f64) -> VideoFrame {
        VideoFrame::Cpu(CpuFrame {
            y_data: vec![0; 16],
            u_data: vec![0; 4],
            v_data: vec![0; 4],
            y_stride: 4,
            u_stride: 2,
            v_stride: 2,
            width: 4,
            height: 4,
            pts,
            format: PixelFormat::Yuv420p,
        })
    }

    #[test]
    fn test_push_pop() {
        let buffer = FrameBuffer::new(3);

        buffer.push(make_frame(0.0));
        buffer.push(make_frame(0.033));
        buffer.push(make_frame(0.066));

        assert_eq!(buffer.len(), 3);

        // Pop frame for time 0.05 - should get frame at 0.033
        let frame = buffer.pop_for_time(0.05);
        assert!(frame.is_some());
        assert_eq!(frame.unwrap().pts(), 0.033);

        // Only one frame should remain (0.066)
        assert_eq!(buffer.len(), 1);
    }

    #[test]
    fn test_pop_no_suitable_frame() {
        let buffer = FrameBuffer::new(3);

        buffer.push(make_frame(1.0));
        buffer.push(make_frame(2.0));

        // All frames are in the future
        let frame = buffer.pop_for_time(0.5);
        assert!(frame.is_none());
        assert_eq!(buffer.len(), 2);
    }
}
