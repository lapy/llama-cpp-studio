"""Generic low-latency audio codec shim.

Studio's audio shim is engine-agnostic. It sits between a client and any audio
engine and only does work the engine cannot:

* identifies the codec of uploads/streams and of engine responses,
* asks an engine for a format it declares it can produce,
* decodes compressed input to the engine's native PCM/WAV form,
* encodes native engine audio to Opus/MP3/AAC/FLAC/WebM/etc. as it is
  generated, without buffering the whole utterance,
* streams bytes with backpressure and cancels the encoder on disconnect.

The public surface is intentionally small; transports import these names rather
than reimplementing codec decisions.
"""

from __future__ import annotations

from backend.audio.shim.capabilities import (
    AudioCodecSupport,
    EMPTY_SUPPORT,
    describe_engine,
    is_audio_engine,
    preferred_engine_codec,
    preferred_input_codec,
    support_for_engine,
)
from backend.audio.shim.codecs import (
    CODECS,
    NATIVE_PCM_CODECS,
    AudioCodec,
    accept_codec,
    codec_for_content_type,
    codec_for_filename,
    codec_ids,
    describe_codecs,
    finalize_wav_bytes,
    get_codec,
    is_audio_content_type,
    is_pcm_codec,
    is_streaming_codec,
    is_wav_content,
    media_type_for,
    normalize_codec,
    normalize_codec_or_error,
    output_args,
    pcm16le_to_wav,
    sniff_codec,
    wav_data_chunk_readable,
    wav_layout,
)
from backend.audio.shim.errors import (
    AudioCodecError,
    AudioShimError,
    AudioTranscodeError,
)
from backend.audio.shim.ffmpeg import (
    FfmpegStream,
    build_command,
    ffmpeg_available,
    ffmpeg_executable,
    pcm_layout_from_query,
    transcode_bytes,
    transcode_stream,
)
from backend.audio.shim.negotiation import (
    ACTION_DECODE,
    ACTION_ENCODE,
    ACTION_NONE,
    AudioTranscodePlan,
    PASSTHROUGH_FORMATS,
    plan_input,
    plan_output,
    requested_output_codec,
)
from backend.audio.shim.uploads import PreparedUpload, prepare_upload
from backend.audio.shim.wav import WavHeader, prepare_wav_stream
from backend.audio.shim.sse import SSEAudioMeta, sse_audio_pcm
from backend.audio.shim.transport import (
    MAX_AUDIO_STREAM_BYTES,
    decode_live_input,
    transcode_headers,
    transcode_response,
)

__all__ = [
    "ACTION_DECODE",
    "ACTION_ENCODE",
    "ACTION_NONE",
    "CODECS",
    "EMPTY_SUPPORT",
    "MAX_AUDIO_STREAM_BYTES",
    "NATIVE_PCM_CODECS",
    "PASSTHROUGH_FORMATS",
    "AudioCodec",
    "AudioCodecError",
    "AudioCodecSupport",
    "AudioShimError",
    "AudioTranscodeError",
    "AudioTranscodePlan",
    "FfmpegStream",
    "PreparedUpload",
    "SSEAudioMeta",
    "WavHeader",
    "accept_codec",
    "build_command",
    "codec_for_content_type",
    "codec_for_filename",
    "codec_ids",
    "decode_live_input",
    "describe_codecs",
    "describe_engine",
    "ffmpeg_available",
    "ffmpeg_executable",
    "finalize_wav_bytes",
    "get_codec",
    "is_audio_content_type",
    "is_audio_engine",
    "is_pcm_codec",
    "is_streaming_codec",
    "is_wav_content",
    "media_type_for",
    "normalize_codec",
    "normalize_codec_or_error",
    "output_args",
    "pcm16le_to_wav",
    "pcm_layout_from_query",
    "plan_input",
    "plan_output",
    "preferred_engine_codec",
    "preferred_input_codec",
    "prepare_upload",
    "prepare_wav_stream",
    "requested_output_codec",
    "sniff_codec",
    "sse_audio_pcm",
    "support_for_engine",
    "transcode_bytes",
    "transcode_headers",
    "transcode_response",
    "transcode_stream",
    "wav_data_chunk_readable",
    "wav_layout",
]
