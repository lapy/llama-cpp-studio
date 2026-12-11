"""Errors raised by the audio transport shim."""

from __future__ import annotations


class AudioShimError(Exception):
    """A transport-level audio failure with an HTTP status for the route."""

    def __init__(self, message: str, *, status_code: int = 400):
        super().__init__(message)
        self.status_code = int(status_code)


class AudioCodecError(AudioShimError):
    """The requested source/target codec is unknown or unavailable."""


class AudioTranscodeError(AudioShimError):
    """ffmpeg failed to decode, encode, or stream the media."""

    def __init__(self, message: str, *, status_code: int = 502):
        super().__init__(message, status_code=status_code)
