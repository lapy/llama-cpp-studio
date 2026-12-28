# Media job runner validation boundary

Status (2026-12-28): the generic one-shot media runner has software/fixture coverage only.
No execution of `onecat 2.1.0` on real V100 hardware is recorded by this change. Treat the
hardware checklist below as acceptance work still required, not as results.

## Software/fixture scope

The change adds automated coverage for:

- **GPU leases** — exclusive acquisition and overlap waiting, resident-generation eviction,
  VRAM-drain safety floor/timeouts against a fake memory probe, resident-model admission
  rejected while a lease is held (HTTP 503 with `Retry-After: 30`), release in error/cancel
  paths, and the preset conflict snapshot.
- **Manifest and CLI scanning** — `one_shot_jobs` schema acceptance/rejection, required
  binding/parameter flags matched against the checked-in annotated `onecat video --help` /
  `onecat image --help` fixtures, readiness checks for version and ABI, parameter
  bounds/types, preset defaults, and output rules.
- **Command construction** — explicit argv, no shell, manifest model/LoRA paths, asset-path
  containment, GPU-profile device/env mapping and `--compact`, and rejection of unknown or
  out-of-bounds values.
- **Store and recovery** — allowed state transitions, SQLite persistence, job-folder
  containment, startup sweep of interrupted rows, recorded-PGID reaping, and queued/active
  cancellation semantics.
- **Runner** — one active job at a time, process-group spawn and kill escalation
  (SIGTERM → 5 s → SIGKILL), timeout handling, progress parsing, log ring, artifact
  verification, and postprocessing with fake engine and ffprobe launchers.
- **API and SSE** — `202` job creation, asset validation/dedupe, `409` state conflicts, `422`
  validation, `503` lease-admission propagation, SSE snapshot/replay plus live events, and
  artifact `FileResponse` Range/206/HEAD serving.
- **Media workspace** — composer/parameter/reference-image behavior, capability gating,
  active-run SSE state, gallery actions, and Reuse Params with API-boundary mocks.

These tests run without CUDA, without a real `onecat` binary and without model weights. They
establish argument lists, state machines, API contracts and UI behavior; they do not prove
that 1CatRT loads, generates, or releases GPU memory as expected.

## Real-hardware acceptance checklist

Required before describing the feature as hardware-validated:

1. **Host and runtime.** On the target Linux x86_64 host, install 1CatRT 2.1.0, activate it
   for the model/engine, and confirm `onecat --version` reports `2.1.x` and
   `onecat doctor --json` reports `abi_version: 20400`, a healthy SM70 backend, and the
   expected V100 count. Confirm the installed bundle's `lib1cat_sm70.so` matches the binary
   (upstream requires updating both together from the same package).
2. **GPU topology.** Run both profiles: `v100_tp4` (4 GPUs, TP4) and `v100_tp2`
   (2 GPUs, TP2 via `--compact`). Upstream's documented configuration is V100 32 GB cards
   with full NVLink for TP; verify topology and free VRAM with `onecat doctor --json`.
3. **Model weights.** Place the MiniMax-H3 checkpoints at the preset paths declared by the
   active `1catrt` definition. The image path needs the tokenizer plus the diffusion,
   text-encoder and VAE files (`~46 GiB` for the INT8 set); the video path needs its tokenizer,
   diffusion/text-encoder/VAE assets and the Turbo LoRA. No weights are downloaded or
   committed by Studio.
4. **Capability and presets.** `GET /api/media/presets?refresh=true` should report the 1CatRT
   capability ready with every version/ABI/help check passing and both kind presets present.
   A 2.0.x install, an ABI mismatch, or a missing flag must instead show a failed check and
   disable submission.
5. **End-to-end video.** Submit each allowed aspect ratio and the 3 s and 15 s duration
   bounds with 0, 1 and 9 reference images. Verify the job runs to `completed`, the MP4 plays
   with 24 fps and 32 kHz stereo audio, the duration matches the requested clip, the
   companion WAV is present, and `ffprobe` metadata is persisted. Confirm the whole job
   (model load, generation, mux, postprocessing) fits the 3600 s timeout.
6. **End-to-end image.** Verify `onecat image` writes its numbered PNG files into the
   job-owned output directory, exactly one image is promoted to the canonical artifact,
   the PNG dimensions are valid, and metadata comes from the file header.
7. **GPU exclusion.** With a resident model loaded on overlapping GPUs, submit a media job
   and observe that the resident model is evicted, its process group stops, the free-VRAM
   floor is reached, and the job starts. While the job holds the lease, an inference request
   that would cold-start another overlapping model must return `503` with
   `Retry-After: 30` and must not spawn an engine. After completion the lease releases and a
   later request may start normally.
8. **Serialization and recovery.** Confirm a second job waits in `queued` while one runs.
   Cancel a queued job and a running job; verify SIGTERM→SIGKILL escalation, no orphan
   `onecat`/`ffmpeg` process, and a terminal `cancelled` row. Kill the service during a run,
   restart it, and verify the stale row becomes failed with the restart message and the
   recorded process group is gone. Then verify the next queued/submitted job can acquire the
   GPUs.
9. **Resource truth.** Record wall time, peak VRAM, output size, and any driver/OOM or
   timeout failures for each preset/profile. Throughput and quality are workload/hardware
   observations, not software-test guarantees.

## Upstream evidence (1CatRT v2.1.0)

Verified against the upstream `v2.1.0` tag and README on 2026-12-28:

| Fact used by Studio | Upstream source |
| --- | --- |
| 1CatRT 2.1.0 adds MiniMax H3 image and audio-video generation on V100; `onecat image` and `onecat video` run on two or four GPUs; clips are 3–15 s with 32 kHz stereo audio. | [README](https://github.com/1CatAI/1CatRT/blob/v2.1.0/README.md), [release v2.1.0](https://github.com/1CatAI/1CatRT/releases/tag/v2.1.0) |
| C ABI is `20400`; `onecat doctor --json` emits `schema_version`, `engine_version`, `abi_version`, `backend`, `healthy`, `warnings`, `hints`, `gpu_count` and `gpus[]` (SM, clocks, VRAM, ECC, NVLink). | [types.h](https://github.com/1CatAI/1CatRT/blob/v2.1.0/csrc/core/include/onecat/types.h), [doctor.rs](https://github.com/1CatAI/1CatRT/blob/v2.1.0/crates/onecat-cli/src/doctor.rs), [README](https://github.com/1CatAI/1CatRT/blob/v2.1.0/README.md) |
| `onecat video` accepts `--model`, `--prompt`, optional `--size`, `--aspect-ratio` (seven values upstream), `--megapixels` (default 0.5), `--duration` (default 5.0; canonical 3/5/8/10/15, snapped to 17k+5 frames at 24 fps), `--steps` (default 8), `--shift-video`/`--shift-audio`, `--seed`, repeatable `--ref-image` (up to 9), `--ref-video` (up to 3), `--ref-audio` (up to 3), `--ref-image-size`, `--compact`, `--low-vram`, `--dit`, `--lora`, `--no-lora`, `--sol-vae`, and `--out`. | [video.rs](https://github.com/1CatAI/1CatRT/blob/v2.1.0/crates/onecat-cli/src/video.rs) |
| `onecat video` writes the MP4 at `--out` and a companion `.wav` beside it; muxing is 24 fps H.264 with 32 kHz 16-bit stereo PCM, and the CLI reports `duration_s = frames / 24`. | [video.rs](https://github.com/1CatAI/1CatRT/blob/v2.1.0/crates/onecat-cli/src/video.rs), [media.rs](https://github.com/1CatAI/1CatRT/blob/v2.1.0/crates/onecat-vision/src/h3_video/media.rs) |
| `onecat image` accepts repeatable `--prompt`, `--literal-prompt`, comma-separated `--size` (256–2048 px per side, default `1024x1024`), `--min-generation-area`, `--seed`, `--repeat`, `--compact`, `--low-vram`, `--nvfp4-dit`, `--nvfp4-text`, and `--out`; `--out` is a directory of fresh numbered `p{p}-{shape}-{w}x{h}-s{seed}-{i}.png` files. | [image.rs](https://github.com/1CatAI/1CatRT/blob/v2.1.0/crates/onecat-cli/src/image.rs), [h3-image.md](https://github.com/1CatAI/1CatRT/blob/v2.1.0/docs/h3-image.md) |
| `--compact` selects two GPUs (TP2 with packed weights) instead of four (TP4); `--low-vram` is a separate four-GPU packed mode and conflicts with `--compact`. Upstream documents 2 × V100 32 GB with `--compact` and 4 × V100 32 GB with TP4. | [video.rs](https://github.com/1CatAI/1CatRT/blob/v2.1.0/crates/onecat-cli/src/video.rs), [image.rs](https://github.com/1CatAI/1CatRT/blob/v2.1.0/crates/onecat-cli/src/image.rs), [h3-image.md](https://github.com/1CatAI/1CatRT/blob/v2.1.0/docs/h3-image.md), [README](https://github.com/1CatAI/1CatRT/blob/v2.1.0/README.md) |

### Studio manifest narrowing

The `1catrt` manifest intentionally exposes a smaller surface than the upstream CLI. This is
manifest data, not engine-ID code: changing it does not require a code change.

- Video aspect ratio is limited to `16:9`, `9:16`, `1:1` and `21:9`. Upstream also accepts
  `4:3`, `3:4` and `9:21`; those are not offered until the manifest adds them.
- Duration is an integer number of seconds (3–15). Upstream's CLI accepts an `f32` and snaps
  the value to `17k+5` frames at 24 fps; the manifest narrows this for the UI.
- Studio binds reference **images** only (up to 9 per job). Upstream `--ref-video` and
  `--ref-audio` are not exposed. The video preset also omits upstream `--size`, `--seed`,
  `--shift-video`, `--shift-audio`, `--ref-image-size`, `--low-vram`, `--dit` and
  `--no-lora`.
- Studio submits one prompt per job, so the upstream image command's repeatable `--prompt`
  is sent once. Upstream `--repeat`, `--min-generation-area`, `--nvfp4-dit`, `--nvfp4-text`,
  and `--low-vram` are not part of the image preset; `--low-vram` is likewise not exposed by
  the GPU profiles.
- `sol_vae` defaults to true in Studio and is emitted as a bare `--sol-vae` flag. Upstream's
  bare flag defaults off; the checked-in help fixture is annotated with
  `[default: true]` to match the manifest default, and the video fixture shows the
  manifest's narrowed four aspect-ratio choices rather than the upstream source's seven.
- Parameter bounds in the manifest (for example duration 3–15, steps 1–50, megapixels
  0.2–1.5, prompt length 4000) are Studio admission policy; upstream help may advertise a
  wider range or different defaults.

The `one_shot_jobs` declaration still requires the scanned help to advertise every flag the
manifest binds; if upstream changes or drops one, the capability is reported not ready.
