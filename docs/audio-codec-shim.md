# Generic audio codec shim

Studio's audio transport is engine-agnostic. The codec shim sits between any
audio client and any audio engine, and does only the work the engine cannot:

- identify the codec of an upload, a live stream, or an engine response;
- decode compressed input to the engine's native WAV/PCM form;
- encode native engine audio to Opus, MP3, AAC, FLAC, WebM, Vorbis, or raw PCM
  while it is generated;
- forward bytes unchanged when the engine already speaks the requested codec.

It activates because of a **capability mismatch**, not because of an engine id.
A new audio engine needs no Studio transport branch: if its definition declares
audio input/output (or it has an audio capability entry), the same shim applies.

## Codec matrix

| Codec | Container / MIME            | Streaming | Notes                                              |
| ----- | --------------------------- | --------- | -------------------------------------------------- |
| `wav` | RIFF/WAVE, `audio/wav`      | yes       | Native engine baseline; stripped to PCM when fed in |
| `pcm` | raw s16le, `audio/pcm`      | yes       | Engine live-ingest baseline                         |
| `opus`| Ogg Opus, `audio/opus`      | yes       | Low-delay profile, 10 ms frames and Ogg pages       |
| `ogg` | Ogg, `audio/ogg`            | yes       | Opus by default; Vorbis can be decoded              |
| `webm`| WebM/Opus, `audio/webm`     | yes       | Browser `MediaSource` friendly                      |
| `mp3` | MPEG audio, `audio/mpeg`    | yes       | Xing/ID3 headers disabled for immediate playback    |
| `aac` | ADTS, `audio/aac`           | yes       | `m4a` input is decoded; output is ADTS              |
| `flac`| FLAC, `audio/flac`          | yes       | Lossless                                            |
| `vorbis` | Ogg Vorbis, `audio/vorbis` | yes    | Encode/decode                                       |

Names, MIME types, file extensions, and common aliases (`wave`, `mpeg`,
`webm_opus`, `ogg_opus`, ...) normalize to one canonical value. Unknown labels
are rejected with the supported list rather than silently ignored.

## Activation

The shim resolves support in this order:

1. **Declared engine codecs.** An engine capability record may add
   `audio_input_codecs` / `audio_output_codecs` tuples (canonical names). The
   shim passes those codecs through untouched.
2. **Observed engine response.** For output, the upstream `Content-Type` is
   authoritative. If the engine already answered in the requested codec, no
   encoder runs even when the engine did not declare that support.
3. **Conservative audio baseline.** Any audio engine without a declaration
   accepts WAV uploads, accepts PCM live input, and produces WAV output. Studio
   transcodes everything else at the edge.

Non-audio engines are never given audio work. An unknown or omitted engine id
inside an audio route gets the conservative baseline, which is why the
management audio routes can work before model resolution completes.

## Directions

### Uploads

`POST /v1/audio/transcriptions`, details, alignments, and generic multipart
uploads on the management origin pass a WAV file through unchanged and decode
other audio to WAV only when the engine does not declare that codec. The
converted file is rebuilt with a seek-correct RIFF header; the shim never
forwards ffmpeg's pipe-style `0xFFFFFFFF` size fields. On the native origin the
dataplane resolves the multipart `model` field from the buffered body, so the
management upload route keeps working without a query pin. Native multipart
passthrough to an engine keeps its existing behavior; raw and live bodies use
the streaming path below.

### Live request bodies

Any `POST` under the native audio family with a raw/audio `Content-Type` and a
model resolvable from the query or an `x-studio-model` header is forwarded
incrementally. The body is never buffered first. This is transport-shaped, not
path-shaped, so a new engine live route needs no Studio change.

If the client sends a compressed stream the engine does not accept, the shim
decodes it to raw PCM on the fly and completes the query with the layout the
engine expects (`sample_format=s16le`, `sample_rate`, `channels`). WAV live
input is header-stripped to PCM for the same reason described below.

### Responses

For native audio responses, the requested output codec may come from:

1. JSON `response_format`, `output_format`, `audio_format`, or `format`;
2. the same name as a query parameter;
3. the `Accept` header.

If the engine response is already that codec, the shim streams it untouched.
Otherwise it re-encodes the response body as it arrives and returns chunked
audio. Both the management origin (`/v1/audio/...`) and the native inference
origin (`:2000/v1/audio/...`) apply the same policy, so a direct inference
client and the Studio UI get the same behavior.

### Streaming speech SSE

Some streaming TTS models answer `/v1/audio/speech` with
`text/event-stream`, not an audio body. Each `speech.audio.delta` event carries
base64 **raw PCM16 little-endian** samples; a client that expects WAV/Opus and
plays that body hears JSON/base64 noise.

For speech requests the shim therefore asks the engine for `response_format=pcm`
when the client requested WAV, Opus, MP3, or another encoded form (unless the
engine declares native support for it). It then:

1. unwraps `speech.audio.delta` events into a PCM byte stream;
2. ignores unrelated events, stops at `[DONE]`, and turns an `error` event into
   a transport error;
3. encodes the PCM to the client's target codec as it arrives.

The engine-side PCM layout defaults to **24 kHz mono PCM16** (the Qwen3-TTS,
PocketTTS, and Higgs Audio native layout). A deployment using another layout can
supply `sample_rate` and `channels` in the request body or query string. Raw
PCM and SSE responses use those values when transcoding; WAV responses take
their layout from the RIFF header.

A WAV target is buffered long enough to replace ffmpeg's pipe-style
`0xFFFFFFFF` RIFF/data sizes with real values, so the resulting file is
seek-correct. Opus/MP3/AAC/FLAC/WebM targets remain streamed.

Task SSE audio (`task.stream.event.audio`) is still a base64 WAV artifact, not a
raw delta stream; this layer does not rewrite event payloads.

## Why the shim parses WAV

ffmpeg's WAV demuxer is not pipe-friendly: on non-seekable input it ignores
`-probesize` and waits for roughly 100 KiB or EOF before emitting
([FFmpeg ticket #7002](https://trac.ffmpeg.org/ticket/7002)). A live TTS stream
is often smaller than that, so feeding WAV directly would add seconds of
latency.

The shim parses the RIFF header itself (PCM 16/24/32-bit, float 32/64-bit),
then feeds the data chunk to ffmpeg as named raw PCM. Header parsing is bounded
to 256 KiB and malformed headers produce an actionable transport error.

## Low-latency design

- Named input containers use a 32-byte probe and zero analysis time, so ffmpeg
  does not wait for seconds of media before starting.
- Opus uses `-application lowdelay`, 10 ms frames, 10 ms Ogg pages, CBR, and
  `-flush_packets 1`.
- MP3 disables the Xing/Info frame and ID3 tags, which otherwise postpone
  playable output until the encoder finishes.
- One ffmpeg process per stream, fed from an async source. Bounded per-stream
  buffers give backpressure from the client through ffmpeg to the engine
  generation instead of accumulating the whole utterance in memory.
- The first encoded packet is awaited **before** response headers are sent, so
  a codec failure is still a real 4xx/5xx JSON error. Later failures can only
  end the body and are recorded in the request trace.
- Closing the response generator (client disconnect) terminates the ffmpeg
  process group. No orphan encoder survives a dropped stream.
- At most four concurrent live transcodes are admitted on the management
  origin and eight on the native dataplane; further requests wait rather than
  spawning unbounded encoders.

Responses carry:

| Header                        | Meaning                                      |
| ----------------------------- | -------------------------------------------- |
| `x-studio-audio-transcode: 1` | Body was re-encoded by the shim              |
| `x-studio-audio-codec`        | Canonical output codec                       |
| `x-studio-audio-source-codec` | Codec the engine actually produced           |

## Limits

- Compressed conversion requires `ffmpeg`; without it the shim answers `503`
  and leaves passthrough audio usable.
- Upload conversion keeps the existing 512 MiB per-file limit; live transcodes
  stop at 512 MiB of encoded output.
- The first encoded chunk must arrive within 30 seconds or the request fails as
  a `504` before headers are sent.
- Streaming WAV conversion supports PCM 16/24/32-bit and float 32/64-bit. Other
  WAV sample formats are rejected rather than mislabeled.
- The shim negotiates codecs; it does not change sample rate for aesthetic
  reasons. When an engine live route needs a fixed layout, the query (or the
  default 16 kHz mono) supplies it.

## Extending

- **A new codec**: add one `AudioCodec` entry in
  `backend/audio/shim/codecs.py` (MIME, muxer, encoder options, aliases). The
  negotiation, transport, and tests consume the registry; no route changes.
- **An engine with native codecs**: add the optional codec tuples to its
  proxy capability record or definition. The shim becomes a passthrough for
  those codecs automatically.
- **A new transport origin**: use `plan_input` / `plan_output` for the decision
  and `transcode_stream` for the bytes. Do not add an engine-specific branch.

## Verification

```bash
python -m pytest backend/tests/test_audio_shim.py \
  backend/tests/test_audio_dataplane_shim.py \
  backend/tests/test_audio_openai_proxy.py -q
```

The tests generate real WAV/Opus/MP3/FLAC/WebM payloads with ffmpeg. Unit tests
that do not need an encoder are skipped only when ffmpeg is unavailable.
