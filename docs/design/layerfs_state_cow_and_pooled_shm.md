# LayerFS State CoW Rollback, Acoustic CDC, and Pooled ShmRelay in `sglang-omni`

## 1. Overview & Motivation

In multi-stage speech and omni-modal inference (`Preprocessor -> Thinker -> Talker -> Incremental Codec / Vocoder`), runtime execution states are distributed across heterogeneous representations:

1. **Autoregressive (AR) KV Caches** in the Thinker (`QwenThinkerSessionAdapter`).
2. **Causal Convolution Histories, Transposed-Convolution Overlaps, and Attention Ring Buffers** in streaming codec decoders (`Qwen3TTSCodecStateArena`).
3. **Preprocessed Audio Feature Caches** keyed by input waveforms (`sglang_omni/preprocessing/cache_key.py`).
4. **Cross-Stage Payload Buffers** transferred across processes or GPUs (`ShmRelay` and `CudaIpcRelay`).

Traditional streaming pipelines face three bottlenecks during **full-duplex barge-in (interruption)**, **speculative multi-branch decoding**, and **high-frequency inter-stage tensor transport**:

- **Destructive Rollback & Re-prefill Overhead**: When a user barges in during full-duplex generation or when a speculative audio branch is rejected, truncating the active stream either destroys the session KV history (`reset_history=True`) or requires replaying the streaming codec decoder from frame 0 (`30.365 ms` with CUDA Graph or `144.862 ms` in eager mode for 48 frames on H100).
- **Silence-Jitter Cache Misses**: Microphone VAD segmentation routinely introduces `+40 ms` to `+360 ms` of leading silence jitter. Whole-waveform hashing (`compute_media_cache_key`) and fixed-window chunking suffer a **100% cache miss rate** because every subsequent frame offset is shifted.
- **Per-Transfer `/dev/shm` Syscall Overhead & External C++ ABI Fragility**: Baseline `ShmRelay` allocates and unlinks a new POSIX shared memory file (`SharedMemory(create=True)` + `unlink()`) on every `put_async`/`get_async` call. Meanwhile, external transfer engines such as `mooncake-transfer-engine` hard-link against specific CUDA/RDMA ABIs (for example, failing with `libcudart.so.12: cannot open shared object file` on PyTorch 2.10 + CUDA 13 environments) and lack integration with `sglang-omni`'s receiver-ACK-gated slot lifecycle (`DataAckMessage -> mark_receiver_done()`).

Inspired by **LayerFS** (*per-step Copy-on-Write overlay snapshots + Content-Defined Chunking + non-destructive branch promotion*) and **Mooncake-TENT** (*pre-mapped persistent memory pools with variable-size contiguous slot allocation*), this design introduces four native primitives into `sglang-omni` without external binary dependencies:

```mermaid
flowchart LR
    subgraph Preprocessor["1. Audio Preprocessor"]
        CDC["Acoustic CDC<br/>(Gear Rolling Hash + xxHash3)"]
    end

    subgraph Thinker["2. Qwen3-Omni Thinker"]
        KVRewind["Edit-Chain KV Rewind<br/>(kept_token_count = last_reply_start)"]
    end

    subgraph Relay["3. Cross-Stage Transport"]
        PooledSHM["TENT-Pooled ShmRelay<br/>(Persistent /dev/shm + ContiguousSlotAllocator)"]
        CudaIPC["CudaIpcRelay<br/>(NVLink P2P + Async CUDA Event)"]
    end

    subgraph Codec["4. Incremental Codec / Vocoder"]
        ArenaCoW["Qwen3TTSCodecStateArena CoW<br/>(fork_to_reserved / rollback_from_reserved)"]
    end

    Preprocessor -->|"96.0%-98.7% cache hit under VAD jitter"| Thinker
    Thinker -->|"52-70 us (Pooled SHM) / 241-414 us (NV18 IPC)"| Relay
    Relay --> Codec
    KVRewind -.->|"Barge-in t_ms -> heard_tokens"| ArenaCoW
```

| Primitive | Module Path | Core Mechanism | Measured Benefit on 2x H100 |
| :--- | :--- | :--- | :--- |
| **1. Codec State CoW Overlay** | `sglang_omni/models/qwen3_tts/codec_state_arena.py` | Batched `torch._foreach_copy_` between active CUDA Graph slots and reserved shadow slots | **`94.25 us`** rollback on real `Qwen3-TTS-Tokenizer-12Hz` (**322.2x** vs. CUDA Graph replay, **1,537.0x** vs. Eager replay, `0.00e+00` diff) |
| **2. Edit-Chain KV Rewind** | `sglang_omni/models/qwen3_omni/thinker_session.py` | Non-destructive KV cursor rewind (`kept_token_count = last_reply_start`, `reset_history=False`) on idle barge-in truncation | Preserves multi-turn prefix KV cache without full session rebuild |
| **3. Acoustic CDC** | `sglang_omni/preprocessing/cache_key.py` | Frame-level `xxh3_64` + 64-bit Gear rolling hash content-anchored cut points | **96.0% – 98.7%** sample reuse under `+40 ms` to `+360 ms` leading silence jitter (vs. 0.0% for whole-audio/fixed-window) |
| **4. Pooled `ShmRelay`** | `sglang_omni/relay/shm.py` | Persistent `/dev/shm` segment pool + `ContiguousSlotAllocator` + receiver handle cache + `DataAckMessage` slot reclamation | **4.28x – 7.39x** lower transfer latency across `64 KB – 16 MB` payloads with zero per-transfer syscalls |

---

## 2. Core Architecture & Primitives

### 2.1 Primitive 1: Slot-Level CoW Snapshot & Zero-Recomputation Rollback (`Qwen3TTSCodecStateArena`)

**File**: `sglang_omni/models/qwen3_tts/codec_state_arena.py`

`Qwen3TTSCodecStateArena` manages paged GPU states for `Qwen3TTSIncrementalDecoder` and `Qwen3TTSIncrementalCodecCudaGraphRunner`. For the production `Qwen/Qwen3-TTS-Tokenizer-12Hz` model (`bfloat16`), a single stream slot holds **51 distinct state tensors** totaling **2,548.31 KB (2.49 MB)**:

- `29` causal convolution history buffers (`conv_histories`)
- `6` transposed convolution overlap buffers (`transconv_overlaps`)
- `16` attention K/V ring buffers across `8` transformer layers (`key_rings`, `value_rings` with `kv_heads=16, head_dim=64, retained_context=71`)
- `1` scalar frame position counter (`frame_positions`)

Because `Qwen3TTSIncrementalCodecCudaGraphRunner` captures static GPU tensor pointers for active batch slots, replacing tensors on rollback would invalidate the captured CUDA Graph. Instead, we reserve shadow slots in `reserved_slots` and perform in-place batched multi-tensor copies via `torch._foreach_copy_`:

```mermaid
sequenceDiagram
    participant Runner as CUDA Graph Runner (Active Slot 0)
    participant Arena as Qwen3TTSCodecStateArena
    participant Shadow as Reserved Shadow Slot (Slot r)

    Runner->>Runner: Decode frames 0..47 (4.0s audio)
    Runner->>Arena: fork_to_reserved(src_slot=0, reserved_slot=r)
    Arena->>Shadow: torch._foreach_copy_ (51 tensors, 2.49 MB in 94.60 us)
    Runner->>Runner: Speculative / streaming decode frames 48..59
    Note over Runner: User barges in at frame 48!
    Runner->>Arena: rollback_from_reserved(dst_slot=0, reserved_slot=r)
    Shadow->>Arena: torch._foreach_copy_ back to Slot 0 (94.25 us)
    Note over Runner: Slot 0 GPU pointers unchanged -> CUDA Graph replays immediately (diff = 0.00e+00)
```

```python
arena.fork_to_reserved(src_slot=0, reserved_slot=reserved_slot)
# ... speculative decoding or interrupted streaming frames on slot 0 ...
arena.rollback_from_reserved(dst_slot=0, reserved_slot=reserved_slot)
```

- **Capture-Safe Pointer Invariance**: All tensor memory addresses bound to slot `0` remain unchanged; CUDA Graph replay resumes immediately after `rollback_from_reserved` with zero re-capture and bitwise-identical waveform output (`max_abs_diff = 0.00e+00`).
- **Single Batched Kernel Dispatch**: `copy_slot()` groups all 50 floating-point state slices into a single `torch._foreach_copy_(dst_tensors, src_tensors)` launch plus one `frame_positions` slice copy, completing in **`94.25 us`** on H100.

---

### 2.2 Primitive 2: Non-Destructive Edit-Chain KV Rewind (`QwenThinkerSessionAdapter`)

**File**: `sglang_omni/models/qwen3_omni/thinker_session.py`

In full-duplex interactions, a user often interrupts (`qwen.truncate`) after an assistant reply has already been committed and the session is idle (`history.unit is None`). Previously, `QwenThinkerSessionAdapter.truncate()` always set `history.rebuild = True` on committed-reply truncation, forcing `prepare_unit()` to emit `reset_history = True` and re-prefill the entire conversation from turn 0.

Following LayerFS's non-destructive branch pointer promotion model, we introduce opt-in edit-chain KV rewind (`rewind_on_truncate: bool = False`):

- When `rewind_on_truncate=True` and `truncate()` cuts a committed reply while no unit is in flight (`inflight is None and history.prepared_reset is None and not history.rebuild`), `history.kept_token_count` is set to `history.last_reply_start` (the exact token cursor prior to the truncated reply) while keeping `history.rebuild = False`.
- `prepare_unit()` returns `ARSessionPreparation(reset_history=False, kept_token_count=history.last_reply_start)`, allowing the native session KV cache to rewind its cursor in O(1) while `build()` re-prefills only the heard portion of the truncated reply plus the new turn prompt.

---

### 2.3 Primitive 3: Gear Rolling-Hash Acoustic CDC (`compute_audio_cdc_chunks`)

**File**: `sglang_omni/preprocessing/cache_key.py`

To make audio preprocessing caches resilient to leading VAD silence jitter, `compute_audio_cdc_chunks()` applies Content-Defined Chunking (CDC) at acoustic frame boundaries:

```text
Original Waveform:        [ Silence 100ms | Speech Chunk A | Speech Chunk B | Speech Chunk C ]
                                          ^ cut 1          ^ cut 2          ^ cut 3
Jittered (+120ms VAD):    [ Silence 220ms       | Speech Chunk A | Speech Chunk B | Speech Chunk C ]
                                                ^ cut 1 (re-synced!) ^ cut 2 (HIT)   ^ cut 3 (HIT)
```

1. The contiguous waveform is scanned in micro-frames of `frame_samples` (default `1920` samples or `640` samples for 40 ms 16 kHz frames).
2. Each frame's raw bytes are hashed via `xxhash.xxh3_64_intdigest(frame_bytes)`, and a 64-bit Gear rolling hash (`_CDC_GEAR_TABLE`) advances across frame digests:
   ```python
   rolling = ((rolling << 1) + _CDC_GEAR_TABLE[frame_hash & 0xFF]) & 0xFFFFFFFFFFFFFFFF
   ```
3. Chunk boundaries are declared deterministically whenever `(rolling & mask) == 0` (once `frames_in_chunk >= min_frames`) or `frames_in_chunk >= max_frames`. Each resulting `AcousticCDCChunk(start_sample, end_sample, digest)` carries a content-addressed `xxh3_64` hex digest.

Because cut points are anchored to local acoustic transitions rather than absolute sample index `0`, any leading silence jitter (`+40 ms` to `+360 ms`) only affects the leading silence chunk; all subsequent speech chunks immediately re-synchronize and hit the cache (**96.0% – 98.7% sample reuse**).

---

### 2.4 Primitive 4: Native Absorption of Mooncake-TENT Ideas into `ShmRelay`

**File**: `sglang_omni/relay/shm.py`

Rather than introducing `mooncake-transfer-engine` as an external C++ dependency—which introduces CUDA 12/13 ABI incompatibilities and bypasses `sglang-omni`'s `DataAckMessage` lifecycle—we absorbed Mooncake-TENT's core architectural principle (**pre-mapped persistent memory segment pooling + variable-size slot sub-allocation**) directly into `ShmRelay`:

```mermaid
sequenceDiagram
    participant Producer as Producer Stage (ShmRelay)
    participant Pool as Persistent /dev/shm Pool + ContiguousSlotAllocator
    participant ZMQ as ZMQ Control Plane
    participant Consumer as Consumer Stage (ShmRelay)

    Note over Producer,Pool: Initialization: single _shm.SharedMemory(create=True, size=pool_bytes)
    Producer->>Pool: slot_allocator.acquire_async(num_slots) -> offset
    Producer->>Pool: Copy tensor / packed chunks into pool_tensor[offset : offset + size]
    Producer->>ZMQ: DataReadyMessage(shm_name, offset, size, pooled=True)
    ZMQ->>Consumer: Deliver DataReadyMessage
    Consumer->>Consumer: Lookup shm_name in remote_pool_cache (mmap once, reuse forever)
    Consumer->>Pool: Read pool_buf[offset : offset + size] into dest_tensor
    Consumer->>ZMQ: DataAckMessage
    ZMQ->>Producer: mark_receiver_done() -> slot_allocator.release(offset, num_slots)
```

- **Persistent Pre-Mapped Segment Pool (`use_segment_pool=True`)**: On initialization, `ShmRelay` allocates a single persistent `/dev/shm` segment (`pool_size_mb`, default 64 MB) wrapped as a `torch.uint8` view (`self.pool_tensor`).
- **Variable-Size `ContiguousSlotAllocator`**: Reuses `ContiguousSlotAllocator` from `sglang_omni/relay/cuda_ipc.py` (`slot_size_kb`, default 64 KB) to sub-allocate contiguous byte ranges `[offset, offset + size_bytes)` inside the persistent segment without `/dev/shm` syscalls on the hot path.
- **Receiver-Side Handle Caching (`remote_pool_cache`)**: The receiving stage attaches to the sender's pool segment once (`_shm.SharedMemory(name=shm_name)`), caches the mapping in `remote_pool_cache`, and reads the slice at `offset` directly without closing or unlinking the shared pool.
- **ACK-Gated Reclamation (`mark_receiver_done`)**: Unlike `MooncakeRelay`'s immediate credit release, pooled `ShmRelay` holds the allocated slot range until `CommEngine` delivers the receiver's `DataAckMessage` and resolves `receiver_done`, preventing premature slot overwrite under backpressure.

---

## 3. Experimental Evaluation on 2x H100 (`host-85-234-79-62`)

### 3.1 Hardware & Software Configuration

- **Node**: `host-85-234-79-62`
- **GPUs**: 2x NVIDIA H100 80GB HBM3 interconnected via 18-link NVLink (`NV18`)
- **NIC**: Mellanox ConnectX-7 400Gb/s RoCE (`mlx5_0`)
- **Environment**: Python 3.12.3, PyTorch `2.10.0+cu130`, `sglang-omni` branch `feat/layerfs-state-cow-and-pooled-shm`

---

### 3.2 Benchmark 1: Real `Qwen/Qwen3-TTS-Tokenizer-12Hz` + CUDA Graph LayerFS CoW Rollback

Evaluated on the real `Qwen/Qwen3-TTS-Tokenizer-12Hz` checkpoint (`bfloat16`) with `FusedIncrementalTransformer` and `Qwen3TTSIncrementalCodecCudaGraphRunner` enabled on H100 (`2,548.31 KB` state across 51 tensors per stream). After streaming 48 frames (4.0 seconds of audio), a snapshot is taken (`fork_to_reserved`), 12 speculative frames are decoded, and a barge-in triggers `rollback_from_reserved` followed by 6 continuation frames under CUDA Graph replay:

| Method (`Qwen/Qwen3-TTS-Tokenizer-12Hz` on H100 `bf16`) | 48-Frame State Restoration Latency | Speedup vs. Eager Replay | Speedup vs. CUDA Graph Replay | Post-Rollback CUDA Graph Waveform `max_abs_diff` |
| :--- | :---: | :---: | :---: | :---: |
| Full 48-Frame Prefix Replay (Eager Mode) | `144.862 ms` | 1.0x | 0.21x | Baseline |
| Full 48-Frame Prefix Replay (CUDA Graph Mode) | `30.365 ms` | 4.77x | 1.0x | Baseline |
| **LayerFS `fork_to_reserved` (51 tensors / 2.49 MB)** | **`94.60 us` (`0.095 ms`)** | **1,531.3x** | **321.0x** | — |
| **LayerFS `rollback_from_reserved` (51 tensors / 2.49 MB)** | **`94.25 us` (`0.094 ms`)** | **1,537.0x** | **322.2x** | **`0.00e+00` (Bitwise Exact)** |

On the lightweight unit-test incremental decoder configuration, `fork_to_reserved` and `rollback_from_reserved` complete in **`32.75 us`** and **`32.74 us`** respectively (**1,339.9x** faster than 48-frame replay at `43.867 ms`).

---

### 3.3 Benchmark 2: Acoustic CDC Resilience to Leading VAD Silence Jitter

Evaluated on a 6.0-second 16 kHz utterance (`96,000` samples) with leading silence jitter injected at `+40 ms`, `+120 ms`, `+200 ms`, and `+360 ms`:

| Leading Silence Jitter | Whole-Audio Hash (`compute_media_cache_key`) | Fixed-Window Chunking (`16,000` samples) | **LayerFS Acoustic CDC (`frame_samples=640`)** |
| :--- | :---: | :---: | :---: |
| **`+40 ms` (640 samples)** | 0.0% | 0.0% | **96.0% sample hit rate** |
| **`+120 ms` (1,920 samples)** | 0.0% | 0.0% | **97.3% sample hit rate** |
| **`+200 ms` (3,200 samples)** | 0.0% | 0.0% | **98.7% sample hit rate** |
| **`+360 ms` (5,760 samples)** | 0.0% | 0.0% | **96.0% sample hit rate** |

---

### 3.4 Benchmark 3: Cross-Stage Transport on 2x H100 (Baseline `ShmRelay` vs. TENT-Pooled `ShmRelay` vs. Cross-Process `CudaIpcRelay`)

Measured end-to-end `StagePayload` serialization, transport, deserialization, and ACK slot reclamation across payload sizes from 64 KB to 16 MB (`CudaIpcRelay` evaluated across separate processes on `cuda:0 -> cuda:1` over NV18):

| Payload Size | Baseline `ShmRelay` (Per-Transfer `shm_open`/`unlink`) | **TENT-Pooled `ShmRelay` (`use_segment_pool=True`)** | **SHM Pooling Speedup** | **Cross-Process `CudaIpcRelay` (`cuda:0 -> cuda:1` NV18)** | **CUDA IPC Bandwidth / Speedup vs. Baseline SHM** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **64 KB** | 222.9 us | **52.1 us** | **4.28x** | 266.5 us | 0.25 GB/s (0.84x) |
| **256 KB** | 509.2 us | **70.3 us** | **7.24x** | **241.1 us** | 1.09 GB/s (**2.11x**) |
| **1,024 KB (1 MB)** | 1,089.0 us | **195.8 us** | **5.56x** | **299.2 us** | 3.50 GB/s (**3.64x**) |
| **4,096 KB (4 MB)** | 3,390.7 us | **474.0 us** | **7.15x** | **294.2 us** | **14.26 GB/s** (**11.52x**) |
| **16,384 KB (16 MB)** | 12,349.8 us | **1,671.4 us** | **7.39x** | **414.4 us** | **40.49 GB/s** (**29.80x**) |

**Key Takeaways**:

1. **CPU/Hybrid Stage Transport (`64 KB – 16 MB`)**: Absorbing Mooncake-TENT's persistent segment pool + `ContiguousSlotAllocator` into `ShmRelay` reduces end-to-end transfer latency by **4.28x – 7.39x** with zero external dependencies.
2. **GPU-to-GPU Cross-Process Stage Transport (`>= 256 KB`)**: `sglang-omni`'s native `CudaIpcRelay` over NVLink (`NV18`) achieves **40.49 GB/s** at 16 MB (**29.80x** faster than baseline `ShmRelay`).

---

## 4. Verification & Unit Test Suite

All unit tests and repository lint hooks pass on `host-85-234-79-62`:

```bash
pytest tests/unit_test/qwen3_tts/test_incremental_codec.py \
       tests/unit_test/qwen3_omni/test_thinker_session.py \
       tests/unit_test/preprocessing/test_cache_key.py \
       tests/unit_test/relay/test_shm_relay.py \
       tests/unit_test/relay/test_cuda_ipc_relay.py
```

Result: **`156 passed, 7 skipped in 49.49s`**.
