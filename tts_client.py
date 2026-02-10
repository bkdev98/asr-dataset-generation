"""TTS API wrappers for MiniMax and ElevenLabs with retry and rate limiting."""

import struct
import threading
import time
import logging

import requests as http

from config import (
    MINIMAX_API_URL,
    MINIMAX_MODEL,
    MINIMAX_VOICE_ID,
    MINIMAX_API_KEY,
    ELEVENLABS_API_URL,
    ELEVENLABS_MODEL,
    ELEVENLABS_VOICE_ID,
    ELEVENLABS_API_KEY,
    SAMPLE_RATE,
    SAMPLE_WIDTH,
    CHANNELS,
    RETRY_MAX,
    RETRY_BASE_DELAY,
)

logger = logging.getLogger(__name__)


class BaseTTSClient:
    """Base class with shared rate limiting, retry, and WAV saving."""

    def __init__(self, rpm: int):
        self.min_interval = 60.0 / rpm
        self._lock = threading.Lock()
        self._last_request_time = 0.0

    def _wait_for_rate_limit(self):
        with self._lock:
            now = time.time()
            elapsed = now - self._last_request_time
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self._last_request_time = time.time()

    def _retry(self, fn):
        """Call fn() with retries on rate-limit / server errors."""
        last_error = None
        for attempt in range(RETRY_MAX):
            try:
                return fn()
            except Exception as e:
                last_error = e
                err = str(e)
                if "429" in err or "500" in err or "503" in err or "1039" in err:
                    delay = RETRY_BASE_DELAY * (2 ** attempt)
                    logger.warning(
                        f"Attempt {attempt + 1}/{RETRY_MAX} failed: {e}. "
                        f"Retrying in {delay:.1f}s..."
                    )
                    time.sleep(delay)
                else:
                    logger.error(f"Non-retryable error: {e}")
                    raise
        raise RuntimeError(f"Failed after {RETRY_MAX} retries. Last error: {last_error}")

    def generate_audio(self, text: str) -> bytes:
        raise NotImplementedError

    def save_wav(self, wav_data: bytes, filepath: str) -> float:
        """Save WAV bytes to file. Returns duration in seconds."""
        with open(filepath, "wb") as f:
            f.write(wav_data)
        return wav_duration(wav_data)


def wav_duration(wav_data: bytes) -> float:
    """Calculate WAV duration from actual data chunk size (not header nframes).

    Some providers (e.g. ElevenLabs) write bogus nframes in the header.
    This parses the RIFF chunks to find the real data size.
    """
    if len(wav_data) < 44:
        return 0.0

    # Parse fmt chunk to get actual audio parameters
    framerate = SAMPLE_RATE
    sampwidth = SAMPLE_WIDTH
    nchannels = CHANNELS

    pos = 12  # skip RIFF header (4 + 4 + 4)
    data_size = 0

    while pos + 8 <= len(wav_data):
        chunk_id = wav_data[pos:pos + 4]
        chunk_size = struct.unpack_from("<I", wav_data, pos + 4)[0]
        pos += 8

        if chunk_id == b"fmt ":
            if chunk_size >= 16:
                nchannels = struct.unpack_from("<H", wav_data, pos + 2)[0]
                framerate = struct.unpack_from("<I", wav_data, pos + 4)[0]
                sampwidth = struct.unpack_from("<H", wav_data, pos + 14)[0] // 8

        elif chunk_id == b"data":
            # Trust actual remaining bytes over declared chunk_size
            remaining = len(wav_data) - pos
            data_size = min(chunk_size, remaining)
            break

        pos += chunk_size
        if chunk_size % 2:
            pos += 1  # RIFF chunks are word-aligned

    if data_size == 0 or framerate == 0 or sampwidth == 0 or nchannels == 0:
        return 0.0

    num_frames = data_size // (sampwidth * nchannels)
    return num_frames / framerate


class MiniMaxTTSClient(BaseTTSClient):
    """MiniMax TTS (speech-2.8-hd)."""

    def __init__(self, rpm: int = 50, voice_id: str = MINIMAX_VOICE_ID):
        super().__init__(rpm)
        if not MINIMAX_API_KEY:
            raise ValueError(
                "MINIMAX_API_KEY not set. Export it: export MINIMAX_API_KEY='your-key'"
            )
        if not voice_id:
            raise ValueError(
                "MINIMAX_VOICE_ID not set. Export it: export MINIMAX_VOICE_ID='your-voice-id'"
            )
        self.voice_id = voice_id
        self.headers = {
            "Authorization": f"Bearer {MINIMAX_API_KEY}",
            "Content-Type": "application/json",
        }

    def generate_audio(self, text: str) -> bytes:
        self._wait_for_rate_limit()

        payload = {
            "model": MINIMAX_MODEL,
            "text": text,
            "stream": False,
            "voice_setting": {
                "voice_id": self.voice_id,
                "speed": 1.0,
                "vol": 1.0,
                "pitch": 0,
            },
            "audio_setting": {
                "sample_rate": SAMPLE_RATE,
                "format": "wav",
                "channel": CHANNELS,
            },
            "language_boost": "Vietnamese",
        }

        def _call():
            resp = http.post(
                MINIMAX_API_URL,
                headers=self.headers,
                json=payload,
                timeout=60,
            )
            resp.raise_for_status()
            result = resp.json()
            status_code = result.get("base_resp", {}).get("status_code", -1)
            status_msg = result.get("base_resp", {}).get("status_msg", "")
            if status_code != 0:
                raise RuntimeError(f"MiniMax error {status_code}: {status_msg}")
            return bytes.fromhex(result["data"]["audio"])

        return self._retry(_call)


class ElevenLabsTTSClient(BaseTTSClient):
    """ElevenLabs TTS (eleven_v3)."""

    def __init__(self, rpm: int = 30, voice_id: str = ELEVENLABS_VOICE_ID):
        super().__init__(rpm)
        if not ELEVENLABS_API_KEY:
            raise ValueError(
                "ELEVENLABS_API_KEY not set. Export it: export ELEVENLABS_API_KEY='your-key'"
            )
        if not voice_id:
            raise ValueError(
                "ELEVENLABS_VOICE_ID not set. Export it: export ELEVENLABS_VOICE_ID='your-voice-id'"
            )
        self.voice_id = voice_id
        self.headers = {
            "xi-api-key": ELEVENLABS_API_KEY,
            "Content-Type": "application/json",
        }

    def generate_audio(self, text: str) -> bytes:
        self._wait_for_rate_limit()

        url = f"{ELEVENLABS_API_URL}/{self.voice_id}?output_format=wav_24000"
        payload = {
            "text": text,
            "model_id": ELEVENLABS_MODEL,
            "language_code": "vi",
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.75,
                "style": 0.0,
                "speed": 1.0,
            },
        }

        def _call():
            resp = http.post(
                url,
                headers=self.headers,
                json=payload,
                timeout=60,
            )
            resp.raise_for_status()
            return resp.content  # raw WAV bytes

        return self._retry(_call)


def create_client(provider: str, rpm: int, voice_id: str | None = None) -> BaseTTSClient:
    """Factory to create the appropriate TTS client."""
    if provider == "minimax":
        return MiniMaxTTSClient(rpm=rpm, voice_id=voice_id or MINIMAX_VOICE_ID)
    elif provider == "elevenlabs":
        return ElevenLabsTTSClient(rpm=rpm, voice_id=voice_id or ELEVENLABS_VOICE_ID)
    else:
        raise ValueError(f"Unknown provider: {provider}. Use 'minimax' or 'elevenlabs'.")
