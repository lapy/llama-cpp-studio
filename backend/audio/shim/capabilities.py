"""Per-engine audio codec capabilities for the transport shim.

The engine declaration lives with the engine's proxy capability facts
(``backend.engines.capabilities``); this module adds the audio-specific
normalization and conservative defaults. No engine id is special-cased here:
an installed engine that declares ``audio=True`` (or an audio modality in its
definition) gets the same treatment.

An empty declaration on an audio engine means the safe universal baseline:
WAV/PCM uploads, WAV speech output, PCM live streaming. The shim then decodes
compressed client input and encodes compressed client output on the fly. An
engine that natively supports Opus/MP3 declares it and the shim becomes a
passthrough for those codecs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from backend.audio.shim.codecs import NATIVE_PCM_CODECS, coerce_codec_list

DEFAULT_AUDIO_INPUT_CODECS: tuple[str, ...] = ("wav",)
DEFAULT_AUDIO_OUTPUT_CODECS: tuple[str, ...] = ("wav",)
DEFAULT_STREAMING_INPUT_CODECS: tuple[str, ...] = ("pcm",)
DEFAULT_STREAMING_OUTPUT_CODECS: tuple[str, ...] = ()


@dataclass(frozen=True)
class AudioCodecSupport:
    """What one engine accepts and produces natively."""

    engine: str
    input: frozenset[str] = frozenset()
    output: frozenset[str] = frozenset()
    streaming_input: frozenset[str] = frozenset()
    streaming_output: frozenset[str] = frozenset()
    declared: bool = False

    @property
    def audio(self) -> bool:
        return bool(self.input or self.output)

    def accepts(self, codec: Optional[str]) -> bool:
        return bool(codec and codec in self.input)

    def produces(self, codec: Optional[str]) -> bool:
        return bool(codec and codec in self.output)

    def as_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "audio": self.audio,
            "declared": self.declared,
            "input": sorted(self.input),
            "output": sorted(self.output),
            "streaming_input": sorted(self.streaming_input),
            "streaming_output": sorted(self.streaming_output),
        }


EMPTY_SUPPORT = AudioCodecSupport(engine="")

_DEFAULT_SUPPORT = AudioCodecSupport(
    engine="",
    input=frozenset(DEFAULT_AUDIO_INPUT_CODECS),
    output=frozenset(DEFAULT_AUDIO_OUTPUT_CODECS),
    streaming_input=frozenset(DEFAULT_STREAMING_INPUT_CODECS),
    streaming_output=frozenset(DEFAULT_STREAMING_OUTPUT_CODECS),
    declared=False,
)


def _engine_definition_modalities(engine_id: str) -> tuple[frozenset[str], frozenset[str]]:
    """Definition modalities for engines without a proxy capability entry."""
    if not engine_id:
        return frozenset(), frozenset()
    try:
        from backend.engines.registry import get_engine_spec

        spec = get_engine_spec(engine_id)
    except Exception:
        return frozenset(), frozenset()
    return frozenset(spec.input_modalities), frozenset(spec.output_modalities)


def is_audio_engine(engine_id: Optional[str]) -> bool:
    """True when the engine declares audio input or output, by any mechanism."""
    name = str(engine_id or "").strip()
    if not name:
        return False
    from backend.engines.capabilities import capabilities_for

    if capabilities_for(name).audio:
        return True
    inputs, outputs = _engine_definition_modalities(name)
    return "audio" in inputs or "audio" in outputs


def support_for_engine(engine_id: Optional[str]) -> AudioCodecSupport:
    """Resolve the declared codec support, or the conservative audio default.

    An unknown/omitted engine id is treated as "an audio engine whose codecs we
    have not resolved yet" and gets the universal baseline. A known non-audio
    engine gets :data:`EMPTY_SUPPORT` so a text route never gains audio work.
    """
    name = str(engine_id or "").strip()
    if not name:
        return _DEFAULT_SUPPORT
    if not is_audio_engine(name):
        return EMPTY_SUPPORT
    from backend.engines.capabilities import capabilities_for

    capabilities = capabilities_for(name)
    # Codec declarations are optional on the engine capability record. An
    # engine that adds ``audio_input_codecs``/``audio_output_codecs`` becomes a
    # native passthrough for those codecs; every other audio engine gets the
    # conservative baseline, and the shim fills the gaps.
    declared_input = coerce_codec_list(getattr(capabilities, "audio_input_codecs", ()) or ())
    declared_output = coerce_codec_list(getattr(capabilities, "audio_output_codecs", ()) or ())
    if not declared_input and not declared_output:
        return AudioCodecSupport(
            engine=name,
            input=_DEFAULT_SUPPORT.input,
            output=_DEFAULT_SUPPORT.output,
            streaming_input=_DEFAULT_SUPPORT.streaming_input,
            streaming_output=_DEFAULT_SUPPORT.streaming_output,
            declared=False,
        )
    # A declaration is authoritative for the directions it names. A stream
    # direction default is the PCM layout the engine already accepts/produces.
    streaming_input = frozenset(codec for codec in declared_input if codec in NATIVE_PCM_CODECS)
    streaming_output = frozenset(codec for codec in declared_output if codec in NATIVE_PCM_CODECS)
    return AudioCodecSupport(
        engine=name,
        input=frozenset(declared_input),
        output=frozenset(declared_output),
        streaming_input=streaming_input,
        streaming_output=streaming_output,
        declared=True,
    )


def preferred_engine_codec(support: AudioCodecSupport, *, streaming: bool = False) -> str:
    """The codec to ask the engine for when the client wants something else."""
    candidates = support.streaming_output if streaming else support.output
    for preferred in ("wav", "pcm"):
        if preferred in candidates:
            return preferred
    if candidates:
        return sorted(candidates)[0]
    return "pcm" if streaming else "wav"


def preferred_input_codec(support: AudioCodecSupport, *, streaming: bool = False) -> str:
    """The codec the shim decodes client audio into for this engine."""
    if streaming:
        for preferred in ("pcm", "wav"):
            if preferred in support.streaming_input:
                return preferred
        return "pcm"
    for preferred in ("wav", "pcm"):
        if preferred in support.input:
            return preferred
    if support.input:
        return sorted(support.input)[0]
    return "wav"


def supported_input_codecs(engine_id: Optional[str]) -> tuple[str, ...]:
    return tuple(sorted(support_for_engine(engine_id).input))


def supported_output_codecs(engine_id: Optional[str]) -> tuple[str, ...]:
    return tuple(sorted(support_for_engine(engine_id).output))


def describe_engine(engine_id: Optional[str]) -> Mapping[str, Any]:
    return support_for_engine(engine_id).as_dict()
