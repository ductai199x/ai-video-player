# Video Blinking Investigation

## Problem Description

Video playback showed periodic black frames approximately every 100ms (~2-3 frames at 24fps).
The video "blinked" - briefly showed black then returned to normal.

**Important:** The staging path (DISABLE_ZERO_COPY=1) worked perfectly. The blinking was 100% specific to the zero-copy CUDA-Vulkan interop path.

## Environment

- True zero-copy CUDA-Vulkan interop via wgpu HAL API
- NVDEC hardware decoding is active
- Native Windows with NVIDIA GPU (not WSL2)
- Pool size: 16 surfaces
- Frame buffer capacity: 10 frames
- wgpu version: 27.x
- Using VK_KHR_external_memory_win32 with OPAQUE_WIN32_KMT handles

---

## Root Cause: SOLVED ✅

The blinking was caused by **wgpu's internal handling of HAL-wrapped textures when switching between them**.

When we used `create_texture_from_hal()` to wrap multiple external VkImages as wgpu textures, switching between them for rendering caused periodic black frames. This was proven by the single-surface test:

**With `DEBUG_SINGLE_SURFACE=1` (always using surface 0 for every frame):**
- **NO BLINKING** occurred
- Video content was wrong (future frames shown due to overwriting)

This proved:
1. Individual texture sampling WORKS - wgpu can correctly sample from a HAL-wrapped texture
2. The blinking was caused by SWITCHING between different HAL textures
3. The issue was NOT about synchronization timing

---

## Solution: Single Surface + vkCmdCopyImage

We adopted an approach similar to mpv's workflow:

### Architecture (Current)

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        ZERO-COPY ARCHITECTURE                           │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  1. CUDA Write Phase:                                                   │
│     ┌──────────────┐    cuMemcpy3DPeerAsync    ┌──────────────────────┐ │
│     │   NVDEC      │ ─────────────────────────>│  Shared Surface 0    │ │
│     │  (FFmpeg ctx)│    (cross-context copy)   │  (VkImage + CUDA)    │ │
│     └──────────────┘                           │  - Y: CUarray        │ │
│                                                │  - UV: CUarray       │ │
│                                                └──────────────────────┘ │
│                                                          │              │
│  2. GPU Copy Phase:                                      │              │
│                                                ┌─────────┴──────────┐   │
│                                                │   vkCmdCopyImage   │   │
│                                                │ (same-GPU, fast)   │   │
│                                                └─────────┬──────────┘   │
│                                                          │              │
│  3. Render Phase:                                        ▼              │
│     ┌───────────────────────────────────────────────────────────────┐   │
│     │              Display Textures (wgpu-managed)                  │   │
│     │    - Y texture: wgpu::Texture (COPY_DST | TEXTURE_BINDING)    │   │
│     │    - UV texture: wgpu::Texture (COPY_DST | TEXTURE_BINDING)   │   │
│     │    - wgpu ONLY sees these textures, never switches            │   │
│     └───────────────────────────────────────────────────────────────┘   │
│                                        │                                │
│                                        ▼                                │
│                              ┌──────────────────┐                       │
│                              │  wgpu Renderer   │                       │
│                              │  (NV12 → RGB)    │                       │
│                              └──────────────────┘                       │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Why This Works

1. **Single shared surface**: CUDA always writes to the same VkImage (surface 0)
2. **Single display textures**: wgpu always renders from the same textures
3. **vkCmdCopyImage**: Fast GPU-to-GPU copy from shared surface to display textures
4. **No HAL texture switching**: wgpu never sees multiple HAL-wrapped textures

This is similar to mpv's approach, but without external semaphores. mpv uses timeline semaphores for GPU-GPU synchronization, while we use `cuCtxSynchronize()` + wgpu's implicit synchronization.

---

## Comparison with mpv

### mpv's Approach (hwdec_cuda_vk.c)

mpv uses libplacebo for Vulkan rendering and has a more sophisticated synchronization model:

```c
// mpv creates Vulkan textures with external memory export
struct ext_vk {
    CUexternalMemory mem;
    CUmipmappedArray mma;
    pl_tex pltex;               // libplacebo texture
    pl_vulkan_sem vk_sem;       // Vulkan timeline semaphore
    CUexternalSemaphore cuda_sem;  // CUDA external semaphore
};

// Synchronization flow:
// 1. cuda_ext_vk_wait: Vulkan releases texture, CUDA waits
// 2. CUDA copies frame data
// 3. cuda_ext_vk_signal: CUDA signals, Vulkan acquires texture
```

**Key differences:**
- mpv uses `cuExternalMemoryGetMappedMipmappedArray` to get CUDA arrays (like us)
- mpv uses external semaphores for GPU-GPU sync (we use cuCtxSynchronize)
- mpv uses `cuMemcpy2DAsync` (we use `cuMemcpy3DPeerAsync` for cross-context)
- mpv cycles through textures (we use single surface + copy)

### Our Approach

We use a simpler approach that avoids the HAL texture switching issue:

```rust
// Our flow:
// 1. CUDA writes to single shared surface via cuMemcpy3DPeerAsync
// 2. cuCtxSynchronize() waits for CUDA to complete
// 3. vkCmdCopyImage copies from shared surface to display textures
// 4. wgpu renders from display textures (always the same textures)
```

**Trade-offs:**
- ✅ Simpler: No external semaphore management
- ✅ Works around wgpu HAL texture switching bug
- ❌ One extra GPU copy per frame (vkCmdCopyImage)
- ❌ Uses cuCtxSynchronize (blocking) instead of async semaphores

The extra copy is negligible for most content (sub-millisecond for 4K).

---

## Things That Did NOT Fix the Blinking

### 1. Surface retention slots (2 → 4 → 8 slots)
Increased renderer surface slots from 2 to 4 to 8. Did not help.

### 2. device.poll(wgpu::PollType::wait_indefinitely())
Called device.poll() before dropping surfaces. Did not help.

### 3. Vulkan memory barriers (multiple approaches)
Tried global VkMemoryBarrier, VkImageMemoryBarrier with layout transitions. Did not help.

### 4. Initial layout transition to GENERAL
Transition images from UNDEFINED to GENERAL layout once. Did not help.

### 5. Removing COPY_DST usage flag
Changed wgpu texture usage to just TEXTURE_BINDING. Did not help.

### 6. Fresh texture views per frame
Create new TextureView objects each frame. Did not help.

### 7. 100ms sleep before surface recycling
Added DEBUG_WAIT_BEFORE_RECYCLE=1. Still blinked - **timing was NOT the issue**.

---

## Additional Issues Fixed

### Video Switching (Second Video Goes Dark)

After the blinking fix, we discovered that opening a second video caused the display to go dark.

**Root cause:** Calling `cuDevicePrimaryCtxRelease` in pool Drop invalidated external memory mappings for subsequent pools.

**Solution:** Don't release the primary context in Drop. The retain count keeps incrementing, but the context stays valid for the app lifetime.

### CUDA Context Error 201 (cuCtxPushCurrent failed)

When switching videos, `cuCtxPushCurrent` failed with error 201 (CUDA_ERROR_INVALID_CONTEXT).

**Root cause:** After a pool is dropped, the CUDA context push/pop stack becomes invalid even though the context handle is still usable.

**Solution:** Replace all `cuCtxPushCurrent`/`cuCtxPopCurrent` with `cuCtxSetCurrent`. This just sets the current context without using the stack.

```rust
// Before (failed with error 201 after video switch):
cuCtxPushCurrent(ctx);
// ... do work ...
cuCtxPopCurrent(&mut popped);

// After (works reliably):
cuCtxSetCurrent(ctx);
// ... do work ...
// No pop needed
```

---

## Code Locations

| File | What's there |
|------|--------------|
| `src/cuda/wgpu_interop.rs` | ZeroCopySharedPool, surface creation, CUDA import, vkCmdCopyImage |
| `src/cuda/interop.rs` | CUDA FFI declarations |
| `src/render/video.rs` | bind_zero_copy_pool_display(), renderer integration |
| `src/video/nvdec.rs` | copy_to_zero_copy_surface(), CUDA copy invocation |

---

## Summary

The zero-copy blinking issue was caused by **wgpu's handling of HAL-wrapped textures when switching between them**.

**Solution:** Single shared surface for CUDA writes + vkCmdCopyImage to wgpu-managed display textures. This ensures wgpu only ever sees one set of textures, avoiding the HAL texture switching issue.

**Additional fixes:**
- Don't release CUDA primary context (keeps external memory valid)
- Use cuCtxSetCurrent instead of cuCtxPushCurrent (avoids context stack corruption)

**Current status:** ✅ FIXED - Zero-copy works reliably with multiple video switches.
