"""Configuration constants for TTS dataset generation."""

import os

# --- MiniMax ---
MINIMAX_API_URL = "https://api.minimax.io/v1/t2a_v2"
MINIMAX_MODEL = "speech-2.8-hd"
MINIMAX_VOICE_ID = os.environ.get("MINIMAX_VOICE_ID", "")
MINIMAX_API_KEY = os.environ.get("MINIMAX_API_KEY", "")
MINIMAX_DEFAULT_RPM = 50

# --- ElevenLabs ---
ELEVENLABS_API_URL = "https://api.elevenlabs.io/v1/text-to-speech"
ELEVENLABS_MODEL = "eleven_v3"
ELEVENLABS_VOICE_ID = os.environ.get("ELEVENLABS_VOICE_ID", "")
ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY", "")
ELEVENLABS_DEFAULT_RPM = 30  # concurrency-based, but RPM as practical throttle

# --- Audio format ---
SAMPLE_RATE = 24000
SAMPLE_WIDTH = 2  # 16-bit PCM
CHANNELS = 1

# --- Duration constraints (seconds) ---
MIN_DURATION = 3.0
MAX_DURATION = 15.0

# Duration distribution targets
# (min_seconds, max_seconds, target_percentage)
DURATION_BUCKETS = [
    (3, 5, 0.50),   # Short: 50%
    (6, 10, 0.40),  # Medium: 40%
    (10, 15, 0.10), # Long: 10%
]

# Vietnamese character rate estimate (chars per second)
CHARS_PER_SECOND_LOW = 15
CHARS_PER_SECOND_HIGH = 20

# Chunk size ranges (characters) derived from duration targets and char rate
CHUNK_CHAR_RANGES = {
    "short":  (45, 100),
    "medium": (90, 200),
    "long":   (150, 300),
}

# Chunk limits
MAX_CHUNK_CHARS = 300   # hard cap per chunk (~15s max at ~20 chars/s)
MIN_CHUNK_CHARS = 10

# Retry settings
RETRY_MAX = 3
RETRY_BASE_DELAY = 2.0  # seconds, exponential backoff base

# Directory paths
DEFAULT_INPUT_DIR = "./input"
DEFAULT_OUTPUT_DIR = "./dataset"
RAW_AUDIO_SUBDIR = "raw_audio"
METADATA_FILENAME = "metadata.csv"
ERROR_LOG_FILENAME = "errors.log"
