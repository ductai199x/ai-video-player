# Video Player Architecture

## Overview

A high-performance video player with GPU-accelerated decoding, rendering, and Python-based AI plugin support. Designed for zero-copy frame handling from decode to display, with optional AI processing in the pipeline.

## Target Platforms

- **Linux** (primary development on WSL2)
- **Windows** (native)
- **macOS**

## Requirements

1. **Hardware rendering** - GPU-accelerated UI using wgpu (Vulkan/Metal/DX12)
2. **Hardware decoding → GPU rendering** - Zero CPU copy from decode to display (Phase 2)
3. **Python AI plugins** - Real-time video/audio processing (Phase 3)

## Development Approach

- **Phase 1**: Software decode, cross-platform stability, correct A/V sync
- **Phase 2**: NVIDIA hardware decode (NVDEC), CUDA-Vulkan interop
- **Phase 3**: Python plugin system with CUDA tensor sharing
- **GPU Support**: NVIDIA initially, architecture ready for AMD (VA-API/AMF) and Intel (QSV)
- **Error Handling**: Graceful degradation - keep playing until impossible

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                          Video File                                  │
└─────────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        DEMUXER (FFmpeg)                        [✓]  │
│                   Separates video/audio streams                      │
└─────────────────────────────────────────────────────────────────────┘
                    │                              │
                    ▼                              ▼
┌────────────────────────────────┐  ┌────────────────────────────────┐
│      VIDEO DECODE PIPELINE [✓] │  │      AUDIO DECODE PIPELINE [✓] │
│                                 │  │                                 │
│  ┌───────────────────────────┐  │  │  ┌───────────────────────────┐  │
│  │   Software Decode (FFmpeg)│  │  │  │   FFmpeg Audio Decode     │  │
│  │   OR                      │  │  │  │   (AAC, Opus, MP3, etc.)  │  │
│  │   NVDEC Hardware Decode   │  │  │  │                           │  │
│  │   (H264, HEVC, VP9, AV1)  │  │  │  │   Output: PCM f32 samples │  │
│  │                           │  │  │  │                           │  │
│  │   Output: YUV420P or NV12 │  │  │  └───────────────────────────┘  │
│  └───────────────────────────┘  │  │               │                 │
│               │                 │  │               ▼                 │
│               │                 │  │  ┌───────────────────────────┐  │
│               │                 │  │  │   AUDIO PLUGIN CHAIN      │  │
│               │                 │  │  │   (Phase 3 - NOT YET)     │  │
│               ▼                 │  │  └───────────────────────────┘  │
│  ┌───────────────────────────┐  │  │               │                 │
│  │   VIDEO PLUGIN CHAIN      │  │  └───────────────┼─────────────────┘
│  │   (Phase 3 - NOT YET)     │  │                  │
│  └───────────────────────────┘  │                  ▼
│               │                 │  ┌────────────────────────────────┐
└───────────────┼─────────────────┘  │      Audio Output (cpal)  [✓]  │
                │                    │      Ring buffer (100 chunks)   │
                ▼                    └────────────────────────────────┘
┌────────────────────────────────┐                   │
│   CUDA → Vulkan Interop   [✓]  │                   │
│   via wgpu HAL API             │                   │
│   (zero-copy for NVDEC path)   │                   │
└────────────────────────────────┘                   │
                │                                    │
                ▼                                    │
┌─────────────────────────────────────────────────────────────────────┐
│                         RENDERER (wgpu)                        [✓]  │
│                                                                      │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │                    Video Render Pass                         │    │
│  │                                                              │    │
│  │   - YUV420P → RGB shader (software decode)                   │    │
│  │   - NV12 → RGB shader (hardware decode)                      │    │
│  │   - Aspect ratio letterboxing                                │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                              │                                       │
│                              ▼                                       │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │                    UI Render Pass (egui)                     │    │
│  │                                                              │    │
│  │   - Icon controls (▶ ⏸ ⏹ 📂 🔊 ⛶)                           │    │
│  │   - Seek bar with time display (HH:MM:SS)                    │    │
│  │   - Fullscreen (double-click or button)                      │    │
│  │   - [Future: Subtitles, Plugin UI, Settings]                 │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                              │                                       │
└──────────────────────────────┼───────────────────────────────────────┘
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         DISPLAY (Vulkan)                        [✓] │
└─────────────────────────────────────────────────────────────────────┘
```

## Component Details

### 1. Demuxer (FFmpeg)

**Purpose:** Extract video/audio/subtitle streams from container formats.

**Technology:** `ffmpeg-next` crate (Rust bindings to FFmpeg)

**Responsibilities:**
- Open media files (MP4, MKV, WebM, AVI, etc.)
- Demux streams without decoding
- Handle seeking at container level
- Provide packet timestamps for A/V sync

**Output:**
- Video packets → Video decode pipeline
- Audio packets → Audio decode pipeline
- Subtitle data → Subtitle renderer (NOT YET IMPLEMENTED)

### 2. Video Decode Pipeline

#### 2.1 Hardware Decoder (NVDEC)

**Purpose:** Decode video on GPU, output frames in GPU memory.

**Technology:**
- `nvidia-video-codec-sdk` or `cuvid` via FFmpeg
- Direct NVDEC API via `cudarc` for more control

**Supported Codecs:**
- H.264/AVC
- H.265/HEVC
- VP9
- AV1
- MPEG-2/4

**Output Format:** NV12 (Y plane + interleaved UV plane) in CUDA memory

**Frame Buffer:**
- Ring buffer of decoded frames (configurable size, default 10)
- Frames remain in CUDA memory
- Reference counting for plugin access

#### 2.2 Video Plugin Chain

**Purpose:** Optional AI-based video processing.

**Technology:** PyO3 + PyTorch

**Plugin Interface (Python):**
```python
from video_player import VideoPlugin, CUDATensor

class MyPlugin(VideoPlugin):
    """Base class for video plugins."""

    def init(self, width: int, height: int, fps: float) -> None:
        """Called when video opens. Initialize models here."""
        pass

    def process(self, frame: CUDATensor) -> CUDATensor:
        """
        Process a video frame.

        Args:
            frame: NV12 frame as CUDA tensor, shape (H*1.5, W) uint8
                   or converted to RGB, shape (H, W, 3) uint8

        Returns:
            Processed frame (same format as input, or RGB)
        """
        return frame  # Default: passthrough

    def cleanup(self) -> None:
        """Called when video closes. Release resources."""
        pass
```

**Example Plugins:**
- **Upscaler:** Real-ESRGAN, 2x/4x upscaling
- **Denoiser:** Remove compression artifacts
- **Frame Interpolation:** RIFE for 60fps conversion
- **Style Transfer:** Apply artistic effects

**Memory Management:**
- CUDA tensors shared directly with PyTorch (zero-copy)
- Plugin can modify in-place or return new tensor
- Automatic memory pool for intermediate buffers

### 3. Audio Decode Pipeline

#### 3.1 Audio Decoder

**Purpose:** Decode audio to PCM samples.

**Technology:** FFmpeg software decoder (hardware audio decode not beneficial)

**Supported Codecs:**
- AAC
- Opus
- MP3
- FLAC
- AC3/EAC3

**Output:** PCM float32, resampled to device sample rate (typically 48kHz)

#### 3.2 Audio Plugin Chain

**Purpose:** Optional AI-based audio processing.

**Plugin Interface (Python):**
```python
from video_player import AudioPlugin

class MyAudioPlugin(AudioPlugin):
    def process(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        """Process audio chunk (typically 10-50ms)."""
        return samples

    def get_transcription(self) -> Optional[str]:
        """Return latest transcription if available."""
        return None
```

**Example Plugins:**
- **Transcription:** Whisper (can run on CPU or GPU)
- **Translation:** Real-time translation of transcribed text
- **Audio Enhancement:** Noise reduction, normalization

#### 3.3 Audio Output

**Purpose:** Play audio through system audio.

**Technology:** `cpal` crate

**Features:**
- Ring buffer for low-latency playback (100 chunks, ~1 second of audio)
- Sample rate conversion
- Volume control with persistence across video changes
- A/V sync (audio is master clock)
- `has_space()` backpressure check to prevent overflow on resume

### 4. CUDA-Vulkan Interop

**Purpose:** Share GPU memory between CUDA (decode/plugins) and Vulkan (render).

**Technology:** Vulkan extensions
- `VK_KHR_external_memory`
- `VK_KHR_external_memory_fd` (Linux)
- `VK_KHR_external_memory_win32` (Windows)

**Implementation:**
1. Allocate CUDA memory with `cudaExternalMemoryGetMappedBuffer`
2. Export as fd/handle
3. Import into Vulkan as `VkDeviceMemory`
4. Create `VkImage` backed by this memory
5. Use in wgpu via `wgpu::hal` unsafe APIs

**Alternative:** If interop is too complex, fall back to:
- CUDA → Host → Vulkan copy (slower but simpler)
- Only use for high-res or high-fps content

### 5. Renderer (wgpu)

**Purpose:** GPU-accelerated rendering of video and UI.

**Technology:** `wgpu` (Vulkan backend on Linux/Windows, Metal on macOS)

#### 5.1 Video Render Pass

**Shader Pipeline:**
```wgsl
// Vertex shader: Full-screen quad using vertex index
// Fragment shader: YUV420P → RGB conversion (BT.709 limited range)

@group(0) @binding(0) var y_texture: texture_2d<f32>;   // Y plane
@group(0) @binding(1) var u_texture: texture_2d<f32>;   // U plane (separate)
@group(0) @binding(2) var v_texture: texture_2d<f32>;   // V plane (separate)
@group(0) @binding(3) var tex_sampler: sampler;

@group(1) @binding(0) var<uniform> uniforms: Uniforms; // Aspect ratio transform

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    // Apply letterbox/pillarbox transform
    let uv = input.tex_coord * uniforms.transform.xy + uniforms.transform.zw;

    // Black bars for letterbox/pillarbox regions
    if uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    // Sample Y, U, V planes
    let y_raw = textureSample(y_texture, tex_sampler, uv).r;
    let u_raw = textureSample(u_texture, tex_sampler, uv).r;
    let v_raw = textureSample(v_texture, tex_sampler, uv).r;

    // BT.709 limited range (16-235) to full range conversion
    let y = (y_raw - 0.0625) * 1.1644;
    let u = (u_raw - 0.5) * 1.1384;
    let v = (v_raw - 0.5) * 1.1384;

    // BT.709 YUV to RGB matrix
    let r = y + 1.5748 * v;
    let g = y - 0.1873 * u - 0.4681 * v;
    let b = y + 1.8556 * u;

    return vec4(clamp(r, 0.0, 1.0), clamp(g, 0.0, 1.0), clamp(b, 0.0, 1.0), 1.0);
}
```

**Features:**
- Aspect ratio preservation (letterboxing/pillarboxing)
- Color space conversion: BT.709 (currently implemented)
- Future: BT.601, BT.2020, HDR support

#### 5.2 UI Render Pass (egui)

**Technology:** `egui` + `egui-wgpu`

**UI Components (Implemented):**
- Transport controls with icon buttons (▶ ⏸ ⏹ ⏮)
- Seek bar with time display (HH:MM:SS for videos > 1 hour)
- Volume control with mute toggle (🔊 🔇)
- File open dialog (📂)
- Fullscreen toggle (⛶) - button + double-click on video
- End-of-video handling (pause at last frame, Replay button)
- Drag-and-drop file support

**UI Components (Future):**
- Playlist/file browser
- Subtitle display
- Plugin configuration panels
- Settings dialog

### 6. A/V Synchronization

**Strategy:** Audio as master clock

**Implementation:**
1. Audio callback tracks playback position (sample count → time)
2. Video renderer queries audio time
3. Video displays frame with PTS closest to audio time
4. If video behind: skip frames
5. If video ahead: wait/repeat frame

**Seeking:**
1. Seek demuxer to target time
2. Flush video/audio decoders
3. Flush plugin pipelines
4. Resume playback from new position

---

## CRITICAL: Implementation Guide

**READ THIS BEFORE CODING. DO NOT DEVIATE FROM THIS DESIGN.**

### Threading Model (4 threads)

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   DEMUXER   │     │   VIDEO     │     │   AUDIO     │     │   MAIN/     │
│   THREAD    │     │   DECODER   │     │   DECODER   │     │   RENDER    │
│             │     │   THREAD    │     │   THREAD    │     │   THREAD    │
└──────┬──────┘     └──────┬──────┘     └──────┬──────┘     └──────┬──────┘
       │                   │                   │                   │
       │ video packets     │                   │                   │
       ├──────────────────►│                   │                   │
       │ (bounded:30)      │                   │                   │
       │                   │ decoded frames    │                   │
       │                   ├───────────────────┼──────────────────►│
       │                   │ (FrameBuffer:10,  │                   │
       │                   │  BLOCKS when full)│                   │
       │ audio packets     │                   │                   │
       ├───────────────────┼──────────────────►│                   │
       │ (bounded:60)      │                   │                   │
       │                   │                   │ audio chunks      │
       │                   │                   ├──────────────────►│
       │                   │                   │ (channel:100)     │
       │                   │                   │                   │
       │                   │                   │    Main pumps     │
       │                   │                   │    chunks to      │
       │                   │                   │    AudioOutput    │
       │                   │                   │    ring buffer    │
       │                   │                   │                   │
       │   AudioClock.get_time() ◄─────────────┼───────────────────┤
       │   (cpal callback increments sample_count via add_samples) │
```

### Data Structures

#### 1. Video Frame Buffer (CRITICAL - get this right)
```rust
// A simple bounded buffer with blocking push
struct FrameBuffer {
    buffer: Mutex<VecDeque<VideoFrame>>,
    capacity: usize,
    not_full: Condvar,   // Signal when space available
    not_empty: Condvar,  // Signal when frames available
}

impl FrameBuffer {
    // Producer (video decoder) calls this - BLOCKS when full
    fn push(&self, frame: VideoFrame) {
        let mut buf = self.buffer.lock();
        while buf.len() >= self.capacity {
            buf = self.not_full.wait(buf);  // BLOCK until space
        }
        buf.push_back(frame);
        self.not_empty.notify_one();
    }

    // Consumer (render) calls this - returns first frame if ready
    fn pop_for_time(&self, target_time: f64) -> Option<VideoFrame> {
        let mut buf = self.buffer.lock();

        if buf.is_empty() {
            return None;
        }

        // Check ONLY the first frame - if it's ready (PTS <= target_time), return it
        // This ensures smooth sequential playback without skipping frames.
        const EPSILON: f64 = 0.002; // 2ms tolerance
        if buf[0].pts <= target_time + EPSILON {
            let frame = buf.pop_front();
            self.not_full.notify_one();  // Signal producer
            return frame;
        }

        None  // First frame is in the future, wait
    }

    fn clear(&self) {
        self.buffer.lock().clear();
        self.not_full.notify_all();
    }
}
```

#### 2. Audio Ring Buffer (chunk-based)
- Ring buffer of 100 `AudioChunk` slots (using `crossbeam::ArrayQueue`)
- Each `AudioChunk` contains PCM samples from one decoded packet
- cpal callback pulls samples from chunks at hardware rate
- Main thread pumps chunks from decoder channel with `has_space()` check
- `sample_count` atomic tracks how many samples played
- `audio_time = base_pts + (sample_count / sample_rate)`

#### 3. Audio Time (Master Clock)
```rust
struct AudioClock {
    base_pts: AtomicF64,       // PTS of first sample after seek
    samples_played: AtomicU64, // Samples played since base_pts
    sample_rate: AtomicU32,    // e.g., 48000
    paused: AtomicBool,        // Pause state for audio callback
}

impl AudioClock {
    fn get_time(&self) -> f64 {
        let base = self.base_pts.load();
        let samples = self.samples_played.load();
        let rate = self.sample_rate.load() as f64;
        base + (samples as f64 / rate)
    }

    fn add_samples(&self, count: u64) {
        self.samples_played.fetch_add(count);
    }

    fn reset(&self, new_base_pts: f64) {
        self.samples_played.store(0);
        self.base_pts.store(new_base_pts);
    }

    fn pause(&self) { self.paused.store(true); }
    fn resume(&self) { self.paused.store(false); }
}

// Post-seek sync is handled by SharedState.need_sync flag
// Main thread syncs clock to first video frame PTS after seek
```

### Thread Responsibilities

#### Demuxer Thread
```
loop {
    packet = demuxer.read_packet()
    if packet.is_video:
        video_packet_queue.send(packet)  // May block if queue full
    else if packet.is_audio:
        audio_packet_queue.send(packet)  // May block if queue full
}
```
- ONLY demuxes, does NOT decode
- Sends packets to appropriate queues
- Blocks naturally when queues are full (backpressure)

#### Video Decoder Thread
```
loop {
    if !playing:
        sleep(50ms)       // Pause to prevent buffer overflow
        continue
    packet = video_packet_queue.recv()  // Blocks until packet
    frame = decoder.decode(packet)
    if frame:
        frame_buffer.push(frame)  // BLOCKS when buffer full
}
```
- ONLY decodes, does NOT do timing
- Pushes to frame buffer
- Blocks naturally when buffer full (this is the pacing mechanism!)
- **Pauses when video is paused** to prevent buffer overflow on resume

#### Audio Decoder Thread
```
loop {
    if !playing:
        sleep(50ms)       // Pause to prevent buffer overflow
        continue
    packet = audio_packet_queue.recv()  // Blocks until packet
    chunk = decoder.decode(packet)
    chunk_tx.send(chunk)  // Send to Main Thread via channel
}
```
- ONLY decodes, does NOT do timing
- Sends decoded chunks via channel to Main Thread
- **Pauses when video is paused** to prevent buffer overflow on resume
- Main Thread handles pumping chunks to ring buffer and post-seek sync

#### Main/Render Thread (vsync-driven, ~60fps)
```
on_redraw:
    audio_time = audio_clock.get_time()

    // Get frame to display
    if let Some(frame) = frame_buffer.pop_for_time(audio_time):
        upload_to_gpu(frame)

    // Pump audio with backpressure check
    if playing:
        while audio_output.has_space():
            if let Some(chunk) = audio_chunk_rx.try_recv():
                audio_output.push(chunk)
            else:
                break

    render_video()
    render_ui()
    present()
```
- Runs at display refresh rate (vsync)
- Queries audio time (master clock)
- Gets appropriate frame from buffer
- **Pumps audio chunks with backpressure** via `has_space()` check
- Does NOT do any decoding

### Common Mistakes to AVOID

1. **DO NOT** put timing/sleep in decoder threads
   - The blocking buffer IS the pacing mechanism

2. **DO NOT** drop frames when buffer is full
   - Block the producer instead (backpressure)

3. **DO NOT** have decoder thread query audio time
   - Decoder just decodes, render thread does sync

4. **DO NOT** use unbounded queues/channels
   - Bounded queues provide natural backpressure

5. **DO NOT** decode ahead without limit
   - Buffer capacity limits how far ahead decoding goes

6. **DO NOT** try to sync audio to video
   - Audio is master, video syncs to audio

7. **DO NOT** continue decoding when paused
   - Decoder threads must check `!playing` and sleep, otherwise buffers overflow on resume

8. **DO NOT** pump audio without checking `has_space()`
   - Ring buffer can overflow if pumped unconditionally after pause

9. **DO NOT** use `send_eof()` when seeking
   - Use `reset()`/`flush()` to clear decoder state without signaling end of stream

### Seeking Implementation

```
fn seek(target_time: f64):
    // 1. Signal threads to stop processing
    seeking.store(true)

    // 2. Clear all buffers
    frame_buffer.clear()
    audio_ring_buffer.clear()
    video_packet_queue.clear()
    audio_packet_queue.clear()

    // 3. Seek demuxer
    demuxer.seek(target_time)

    // 4. Flush decoders (clear internal state, but NOT send EOF)
    video_decoder.reset()  // Uses flush(), not send_eof()
    audio_decoder.reset()

    // 5. Reset audio clock
    audio_clock.reset(target_time)
    state.need_sync.store(true)  // Flag for Main Thread sync

    // 6. Resume
    seeking.store(false)

    // 7. Post-seek sync (happens in Main Thread)
    // When first video frame arrives, Main Thread checks need_sync flag
    // and syncs audio_clock to that frame's PTS
```

### Buffer Sizes (actual implementation)

| Buffer | Size | Rationale |
|--------|------|-----------|
| Video packet queue | 30 packets | ~1 sec of compressed video |
| Audio packet queue | 60 packets | ~1 sec of compressed audio |
| Video frame buffer | 10 frames | ~0.3 sec at 30fps |
| Audio ring buffer | 100 chunks | ~1 sec of audio (chunk-based, not sample-based) |

### Why Audio is Master Clock

1. **Human perception**: Ears detect tiny glitches, eyes don't notice frame drops
2. **Hardware constraint**: Audio device MUST receive samples at exact rate
3. **Simplicity**: Audio just plays, video adjusts to match

### Implementation Notes (Phase 1)

These details reflect the actual implementation choices made for robustness:

1. **First-frame selection in `pop_for_time`**: Only checks the FIRST frame in the buffer. If its PTS <= target_time (with 2ms tolerance), it's returned. This ensures smooth sequential playback without frame skipping.

2. **Decoder thread pause on `!playing`**: When video is paused, decoder threads sleep instead of continuing to decode. This prevents buffer overflow when playback resumes (the ring buffer would otherwise fill up during pause and overflow on resume).

3. **`has_space()` backpressure**: The main thread checks `audio_output.has_space()` before pumping chunks from the decode channel. This provides a second layer of protection against audio ring buffer overflow.

4. **Post-seek sync via `need_sync` flag**: After seeking, the audio clock doesn't immediately trust its base_pts estimate. Instead, it waits for the first decoded audio chunk to arrive and syncs to that audio's actual PTS. This ensures accurate A/V sync even when demuxer seeks to a slightly different position than requested.

5. **Chunk-based audio ring buffer**: Uses 100 `AudioChunk` slots rather than raw samples. Each chunk contains decoded PCM samples from one packet, making the buffer easier to reason about and providing natural packet-level granularity.

6. **Volume persistence**: When opening a new video, the current UI volume setting is applied to the new `AudioOutput` instance, ensuring volume doesn't reset to max unexpectedly.

---

## Unified Architecture (Software + Hardware Decode)

This architecture works for BOTH software and hardware decoding with zero code changes to the threading/sync logic. Only the decoder and renderer implementations differ.

### Core Abstractions

#### 1. VideoFrame (enum - works for both paths)
```rust
/// A decoded video frame - can be CPU or GPU backed
pub enum VideoFrame {
    Cpu(CpuFrame),
    Gpu(GpuFrame),
}

impl VideoFrame {
    pub fn pts(&self) -> f64 {
        match self {
            VideoFrame::Cpu(f) => f.pts,
            VideoFrame::Gpu(f) => f.pts,
        }
    }

    pub fn width(&self) -> u32 { ... }
    pub fn height(&self) -> u32 { ... }
}

/// CPU-backed frame (software decode)
pub struct CpuFrame {
    pub y_data: Vec<u8>,
    pub u_data: Vec<u8>,
    pub v_data: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub pts: f64,
    pub format: PixelFormat,  // YUV420P, NV12, etc.
}

/// GPU-backed frame (hardware decode) - supports multiple modes:
/// 1. Zero-copy pool: CUDA writes to shared memory, Vulkan copies to display textures
/// 2. Pre-allocated surfaces: Pool-managed textures with upload
/// 3. CPU staging: Fallback when interop unavailable
pub struct GpuFrame {
    // True zero-copy: CUDA-Vulkan shared memory pool
    pub zero_copy_pool: Option<Arc<ZeroCopySharedPool>>,
    // Pre-allocated surface with wgpu textures
    pub surface: Option<Arc<HwDecodeSurface>>,
    // Fallback: CPU data for staging upload
    pub cpu_data: Option<GpuFrameData>,
    pub width: u32,
    pub height: u32,
    pub pts: f64,
    pub format: PixelFormat,  // NV12 for hardware decode
}
```

#### 2. VideoDecoder (trait - implement for SW and HW)
```rust
pub trait VideoDecoder: Send {
    /// Decode a packet, return a frame if available
    fn decode(&mut self, packet: &[u8], pts: f64) -> Result<Option<VideoFrame>>;

    /// Flush decoder state (call after seek)
    fn flush(&mut self);

    /// Get decoder info
    fn info(&self) -> DecoderInfo;
}

pub struct DecoderInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub is_hardware: bool,
}

// Implementations
pub struct SoftwareDecoder { /* FFmpeg SW decoder */ }
pub struct NvdecDecoder { /* NVDEC HW decoder + surface pool */ }

impl VideoDecoder for SoftwareDecoder {
    fn decode(&mut self, packet: &[u8], pts: f64) -> Result<Option<VideoFrame>> {
        // Decode to CPU buffer
        let frame = self.ffmpeg_decode(packet, pts)?;
        Ok(frame.map(VideoFrame::Cpu))
    }
    // ...
}

impl VideoDecoder for NvdecDecoder {
    fn decode(&mut self, packet: &[u8], pts: f64) -> Result<Option<VideoFrame>> {
        // Decode to GPU surface (blocks if no free surface)
        let frame = self.nvdec_decode(packet, pts)?;
        Ok(frame.map(VideoFrame::Gpu))
    }
    // ...
}
```

#### 3. FrameBuffer (generic - works with any VideoFrame)
```rust
/// Thread-safe bounded frame buffer with blocking semantics
pub struct FrameBuffer {
    frames: Mutex<VecDeque<VideoFrame>>,
    capacity: usize,
    not_full: Condvar,
    not_empty: Condvar,
    closed: AtomicBool,
}

impl FrameBuffer {
    pub fn new(capacity: usize) -> Self { ... }

    /// Push a frame. BLOCKS if buffer is full.
    /// Returns false if buffer was closed (shutdown).
    pub fn push(&self, frame: VideoFrame) -> bool {
        let mut frames = self.frames.lock().unwrap();
        while frames.len() >= self.capacity {
            if self.closed.load(Ordering::SeqCst) {
                return false;
            }
            frames = self.not_full.wait(frames).unwrap();
        }
        frames.push_back(frame);
        self.not_empty.notify_one();
        true
    }

    /// Get first frame if it's ready for target time.
    /// Non-blocking - returns None if no suitable frame.
    pub fn pop_for_time(&self, target_time: f64) -> Option<VideoFrame> {
        let mut frames = self.frames.lock().unwrap();

        if frames.is_empty() {
            return None;
        }

        // Only check the FIRST frame - ensures sequential playback
        const EPSILON: f64 = 0.002; // 2ms tolerance
        if frames[0].pts() <= target_time + EPSILON {
            let frame = frames.pop_front();
            self.not_full.notify_one();
            return frame;
        }

        None  // First frame is in the future
    }

    /// Clear all frames (for seeking)
    pub fn clear(&self) {
        let mut frames = self.frames.lock().unwrap();
        frames.clear();  // Drops all frames, returns GPU surfaces to pool
        self.not_full.notify_all();
    }

    /// Close the buffer (for shutdown)
    pub fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        self.not_full.notify_all();
        self.not_empty.notify_all();
    }
}
```

#### 4. VideoRenderer (handles both frame types)
```rust
pub struct VideoRenderer {
    yuv_pipeline: wgpu::RenderPipeline,   // For YUV420P (software decode)
    nv12_pipeline: wgpu::RenderPipeline,  // For NV12 (hardware decode)
    // For CPU frames: upload textures (Y, U, V planes)
    y_texture: Option<wgpu::Texture>,
    u_texture: Option<wgpu::Texture>,
    v_texture: Option<wgpu::Texture>,
    // For GPU frames: bind group from zero-copy pool
    current_bind_group: Option<wgpu::BindGroup>,
}

impl VideoRenderer {
    /// Upload a frame for rendering
    pub fn upload_frame(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frame: &VideoFrame) {
        match frame {
            VideoFrame::Cpu(cpu_frame) => {
                // Upload Y, U, V planes via queue.write_texture()
                self.upload_yuv420p(device, queue, cpu_frame);
            }
            VideoFrame::Gpu(gpu_frame) => {
                if let Some(pool) = &gpu_frame.zero_copy_pool {
                    // Zero-copy: use pool's pre-bound display textures
                    self.current_bind_group = Some(pool.bind_group().clone());
                } else if let Some(data) = &gpu_frame.cpu_data {
                    // Fallback: upload NV12 data
                    self.upload_nv12(device, queue, data);
                }
            }
        }
    }
}
```

### Threading Model (IDENTICAL for both paths)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              MAIN THREAD                                     │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │  Event Loop (winit)                                                  │    │
│  │    │                                                                 │    │
│  │    ├─► on_redraw:                                                    │    │
│  │    │     audio_time = audio_clock.get_time()                        │    │
│  │    │     if let Some(frame) = frame_buffer.pop_for_time(audio_time):│    │
│  │    │         renderer.upload_frame(frame)  // CPU upload OR GPU bind│    │
│  │    │     renderer.render()                                          │    │
│  │    │     ui.render()                                                │    │
│  │    │                                                                 │    │
│  │    └─► on_input: handle play/pause/seek/volume                      │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
        ▲                           ▲                           ▲
        │ frame_buffer              │ audio_clock               │ commands
        │ (pop_for_time)            │ (get_time)                │
        │                           │                           │
┌───────┴───────┐           ┌───────┴───────┐           ┌───────┴───────┐
│ VIDEO DECODER │           │ AUDIO DECODER │           │    DEMUXER    │
│    THREAD     │           │    THREAD     │           │    THREAD     │
├───────────────┤           ├───────────────┤           ├───────────────┤
│ loop {        │           │ loop {        │           │ loop {        │
│   pkt = rx()  │◄────┐     │   pkt = rx()  │◄────┐     │   pkt = demux │
│   frame =     │     │     │   samples =   │     │     │   if video:   │
│     decode()  │     │     │     decode()  │     │     │     vtx.send()├──┐
│   buffer.push │     │     │   chunk_tx    │     │     │   if audio:   │  │
│     (frame)   │     │     │    .send()    │     │     │     atx.send()├──┼─┐
│ } // BLOCKS   │     │     │ } // to Main  │     │     │ }             │  │ │
│   when full   │     │     │               │     │     │               │  │ │
└───────────────┘     │     └───────────────┘     │     └───────────────┘  │ │
                      │           │               │                        │ │
                      │           └───────────────┼──► Main pumps to       │ │
                      │             audio_chunk   │   AudioOutput ring     │ │
                      └───────────────────────────┼────────────────────────┘ │
                        video_packet_rx           └──────────────────────────┘
                                                    audio_packet_rx
```

### Data Flow

```
VIDEO PATH:
┌──────────┐    packets     ┌──────────┐    VideoFrame     ┌──────────┐
│ Demuxer  ├───────────────►│ Video    ├──────────────────►│ Frame    │
│          │  (bounded:30)  │ Decoder  │   (CPU or GPU)    │ Buffer   │
└──────────┘                └──────────┘                   └────┬─────┘
                                                                │
                            pop_for_time(audio_time)            │
                                                                ▼
┌──────────┐                ┌──────────┐    VideoFrame     ┌──────────┐
│ Display  │◄───────────────│ Renderer ├◄──────────────────│ Main     │
│          │                │          │                   │ Thread   │
└──────────┘                └──────────┘                   └────┬─────┘
                                                                │
AUDIO PATH:                                                     │ get_time()
┌──────────┐    packets     ┌──────────┐    AudioChunk     │    │
│ Demuxer  ├───────────────►│ Audio    ├───────────────────┼────┘
│          │  (bounded:60)  │ Decoder  │   (channel:100)   │
└──────────┘                └──────────┘                   │
                                                           │
                            Main Thread pumps chunks ──────┘
                            (with has_space() check)
                                       │
                                       ▼
                                  ┌──────────┐
                                  │ Audio    │ ◄── ring buffer (100 chunks)
                                  │ Output   │
                                  └────┬─────┘
                                       │ cpal callback
                                       │ add_samples()
                                       ▼
                                  ┌──────────┐
                                  │ Audio    │ ◄── sample_count (atomic)
                                  │ Clock    │
                                  └──────────┘
```

### Component Responsibilities (STRICT)

| Component | DOES | DOES NOT |
|-----------|------|----------|
| Demuxer Thread | Read packets, send to queues, pause when not playing, handle EOF/ended state | Decode, timing, sync |
| Video Decoder Thread | Decode packets to frames, push to FrameBuffer (blocks when full), pause when not playing | Timing, sync, render |
| Audio Decoder Thread | Decode packets to AudioChunks, send via channel to Main Thread, pause when not playing | Timing, sync, push to ring buffer |
| Frame Buffer | Store frames, block producer when full, return first ready frame by PTS | Decode, render, timing |
| Audio Clock | Track playback position via sample_count (set by cpal callback) | Decode, render, sync logic |
| Audio Output | Ring buffer playback, `has_space()` for backpressure, cpal callback calls `clock.add_samples()` | Decode, sync |
| Main/Render Thread | Query audio time, get frame, pump audio chunks to AudioOutput, handle post-seek sync, render | Decode, demux |

### Zero-Copy Surface Pool (Hardware Path)

The CUDA-Vulkan interop uses a shared pool with display textures:

```rust
pub struct ZeroCopySharedPool {
    // Shared CUDA-Vulkan memory for NV12 frame data
    shared_surface: ZeroCopySharedSurface,
    // wgpu textures for display (Y and UV planes)
    display_y_texture: wgpu::Texture,
    display_uv_texture: wgpu::Texture,
    // Bind group for rendering
    bind_group: wgpu::BindGroup,
    pub width: u32,
    pub height: u32,
}

// Flow:
// 1. NVDEC decodes to CUDA memory
// 2. cuMemcpy to shared CUDA-Vulkan memory
// 3. vkCmdCopyImage to display textures
// 4. Renderer binds display textures and draws
// No CPU copy involved!
```

### Seeking (Same for Both Paths)

```rust
fn seek(&mut self, target: f64) {
    // 1. Pause everything
    self.set_seeking(true);

    // 2. Clear all buffers (GPU surfaces auto-return to pool)
    self.frame_buffer.clear();
    self.audio_ring_buffer.clear();

    // 3. Seek demuxer
    self.demuxer.seek(target);

    // 4. Reset decoders (clears internal state, NOT send EOF)
    self.video_decoder.reset();  // flush() not send_eof()
    self.audio_decoder.reset();

    // 5. Reset audio clock and set sync flag
    self.audio_clock.reset(target);
    self.state.need_sync.store(true);  // Flag for Main Thread sync

    // 6. Resume
    self.set_seeking(false);

    // Post-seek: Main Thread syncs audio_clock to first video frame PTS
}
```

### File Structure

#### Current File Structure
```
src/
├── main.rs                   # Entry point, window creation, event loop
├── app.rs                    # App state, egui UI, playback control, threading
├── demuxer.rs                # FFmpeg demuxer (extract packets)
├── video/
│   ├── mod.rs
│   ├── frame.rs              # VideoFrame enum (CPU or GPU backed)
│   ├── gpu_frame.rs          # GpuFrame with zero-copy support
│   ├── buffer.rs             # FrameBuffer (blocking bounded queue)
│   ├── decoder.rs            # Software decoder (FFmpeg)
│   └── nvdec.rs              # NVDEC hardware decoder (feature = "nvdec")
├── audio/
│   ├── mod.rs
│   ├── decoder.rs            # Audio decoder (FFmpeg)
│   ├── output.rs             # cpal output + ring buffer (100 chunks)
│   └── clock.rs              # AudioClock (master clock)
├── render/
│   ├── mod.rs
│   ├── context.rs            # wgpu setup
│   ├── video.rs              # VideoRenderer (YUV420P + NV12 support)
│   └── shaders/
│       ├── yuv.wgsl          # YUV420P→RGB conversion
│       └── nv12.wgsl         # NV12→RGB conversion (hardware decode)
└── cuda/                     # (feature = "nvdec")
    ├── mod.rs
    ├── context.rs            # CUDA context initialization
    ├── interop.rs            # CUDA-Vulkan interop types
    └── wgpu_interop.rs       # Zero-copy CUDA→wgpu via HAL API
```

#### Future (Phase 3+)
```
src/
└── plugin/
    ├── mod.rs
    ├── python.rs             # PyO3 bindings
    └── api.rs                # Plugin API definitions
```

### Configuration (PLANNED - NOT YET IMPLEMENTED)

```rust
// Future: centralized configuration struct
pub struct PlayerConfig {
    /// Use hardware decoding if available
    pub prefer_hardware: bool,

    /// Frame buffer capacity
    pub frame_buffer_size: usize,  // default: 10

    /// Audio buffer size in seconds
    pub audio_buffer_secs: f32,    // default: 1.0

    /// NVDEC surface pool size (hardware only)
    pub nvdec_surfaces: usize,     // default: 16
}
// Currently these are hardcoded constants in the code.
```

### Error Handling

```rust
pub enum PlayerError {
    DemuxerError(String),
    DecoderError(String),
    RenderError(String),
    AudioError(String),
    NoHardwareSupport,
    // ...
}

// Fallback: if NVDEC fails, fall back to software
fn create_decoder(info: &StreamInfo, config: &PlayerConfig) -> Box<dyn VideoDecoder> {
    if config.prefer_hardware {
        match NvdecDecoder::new(info) {
            Ok(decoder) => return Box::new(decoder),
            Err(e) => log::warn!("NVDEC unavailable: {}, falling back to software", e),
        }
    }
    Box::new(SoftwareDecoder::new(info).expect("Software decoder must work"))
}

## Dependencies

### Phase 1 - Rust Crates

```toml
[dependencies]
# Windowing and UI
winit = "0.30"
egui = "0.33"
egui-wgpu = "0.33"
egui-winit = "0.33"

# GPU rendering
wgpu = { version = "27", features = ["vulkan-portability"] }

# Media
ffmpeg-next = "8"

# Audio
cpal = "0.15"

# Utilities
crossbeam = "0.8"
parking_lot = "0.12"
log = "0.4"
env_logger = "0.11"
anyhow = "1"
thiserror = "2"
rfd = "0.15"              # File dialog
tokio = "1"               # Async runtime
bytemuck = "1"            # Safe byte casting
```

### Phase 2+ - Additional Crates
```toml
# CUDA (Phase 2)
cudarc = { version = "0.12", features = ["driver", "cuda-12000"] }
ash = "0.38"              # Raw Vulkan bindings for CUDA-Vulkan interop

# Python plugins (Phase 3)
pyo3 = { version = "0.22", features = ["auto-initialize"] }
```

### System Dependencies

**Phase 1:**
- FFmpeg 6.x+ (libavcodec, libavformat, libavutil, libswresample, libswscale)
- Vulkan 1.2+ / Metal / DX12 (wgpu handles this)

**Phase 2+:**
- NVIDIA Driver 525+ (for NVDEC/CUDA)
- Python 3.10+ (for plugins)
- PyTorch 2.x (for AI plugins)

## Performance Targets

### Phase 1 (Software Decode)
| Metric | Target |
|--------|--------|
| 1080p30 playback | Stable, no dropped frames |
| 1080p60 playback | Stable on modern CPUs |
| A/V sync | < 30ms drift |
| Seek latency | < 500ms |
| UI frame rate | 60fps |

### Phase 2+ (Hardware Decode)
| Metric | Target |
|--------|--------|
| 4K60 playback | < 5% CPU, < 20% GPU |
| Seek latency | < 100ms |
| A/V sync | < 20ms drift |
| Plugin latency | < 1 frame (16ms at 60fps) |

## Future Enhancements

1. **HDR Support** - HDR10, Dolby Vision
2. **Hardware encoding** - For recording/streaming
3. **Network streaming** - RTSP, HLS, DASH
4. **Multi-GPU** - Decode on one GPU, render on another
5. **Wayland** - Native Wayland support
6. **macOS** - VideoToolbox + Metal path

## Development Phases

### Phase 1: Core Playback (MVP) ✓ COMPLETE
Focus: Stability and correctness at any resolution/framerate

- [x] Project setup (Cargo.toml, dependencies)
- [x] Basic demuxer (FFmpeg) - extract video/audio packets
- [x] Software video decode (FFmpeg) - CPU-based, cross-platform
- [x] Audio decode and playback (cpal)
- [x] A/V sync (audio as master clock with post-seek sync recovery)
- [x] Frame buffer with blocking semantics
- [x] Basic wgpu rendering (YUV420P→RGB shader with aspect ratio)
- [x] Minimal egui UI (play/pause, seek, volume, file open)
- [x] Graceful error handling
- [x] Pause/resume without buffer overflow (decoder thread pause + backpressure)
- [x] Seek with proper buffer clearing and sync recovery
- [x] Volume persistence across video changes
- [x] Fullscreen toggle (double-click on video + button)
- [x] Icon buttons with hover tooltips
- [x] HH:MM:SS time format for videos > 1 hour
- [x] End-of-video handling (pause at last frame, Replay)
- [x] Drag-and-drop file support

### Phase 2: Hardware Decode (Zero-Copy) ✓ COMPLETE
Focus: NVIDIA GPU acceleration

- [x] NVDEC hardware decoder
- [x] CUDA surface pool management
- [x] CUDA-Vulkan interop (VK_KHR_external_memory via wgpu HAL)
- [x] NV12 direct rendering (zero-copy from CUDA to Vulkan)
- [x] Fallback to Phase 1 software path if unavailable

### Phase 3: Plugin System
Focus: Python AI plugin ecosystem

- [ ] Python runtime integration (PyO3)
- [ ] Video plugin API (passthrough initially)
- [ ] Audio plugin API (passthrough initially)
- [ ] CUDA tensor sharing with PyTorch (zero-copy)
- [ ] 2-second pre-buffer for plugin processing headroom
- [ ] Example plugins (upscaler, transcription)
- [ ] Plugin loading at startup (hot-reload deferred)

### Phase 4: Polish
- [ ] Subtitle support (embedded + AI-generated)
- [ ] Playlist
- [ ] Settings persistence
- [ ] Additional GPU vendors (AMD, Intel)
- [ ] Documentation
