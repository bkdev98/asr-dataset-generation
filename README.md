# ASR Dataset Generation

Generate Vietnamese speech datasets for ASR (Automatic Speech Recognition) training using cloud TTS providers.

Supports **MiniMax** and **ElevenLabs** as TTS backends. Text is automatically cleaned, chunked into natural segments, and synthesized into labeled WAV files with a metadata CSV — ready for ASR model training.

## Features

- Multi-provider support (MiniMax speech-2.8-hd, ElevenLabs eleven_v3)
- Automatic text cleaning and sentence-aware chunking for Vietnamese
- Configurable duration distribution (short/medium/long segments)
- Concurrent generation with rate limiting and retry
- Resume interrupted runs
- Dry-run mode to preview chunk statistics

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set your API key(s) as environment variables:

```bash
# MiniMax
export MINIMAX_API_KEY="your-minimax-key"
export MINIMAX_VOICE_ID="your-minimax-voice-id"

# ElevenLabs
export ELEVENLABS_API_KEY="your-elevenlabs-key"
export ELEVENLABS_VOICE_ID="your-elevenlabs-voice-id"
```

## Usage

Place your Vietnamese `.txt` source files in `./input/`, then run:

```bash
# Generate with MiniMax (default)
python generate.py

# Generate with ElevenLabs
python generate.py --provider elevenlabs

# Custom options
python generate.py --provider minimax --target-hours 2.0 --workers 8 --rpm 40

# Preview chunks without calling the API
python generate.py --dry-run

# Resume an interrupted run
python generate.py --resume
```

### CLI Options

| Flag | Default | Description |
|---|---|---|
| `--provider` | `minimax` | TTS provider (`minimax` or `elevenlabs`) |
| `--input-dir` | `./input` | Directory containing `.txt` input files |
| `--output-dir` | `./dataset-<provider>` | Output directory |
| `--target-hours` | `4.0` | Target total audio duration in hours |
| `--rpm` | per-provider | Requests per minute limit |
| `--workers` | `4` | Number of concurrent workers |
| `--voice-id` | per-provider | Voice ID override |
| `--resume` | off | Resume from last generated file |
| `--dry-run` | off | Show chunk stats without generating audio |

## Output Structure

```
dataset-minimax/
  raw_audio/
    audio_00000.wav
    audio_00001.wav
    ...
  metadata.csv      # pipe-delimited: filename|transcription
  errors.log
```

Audio files are mono 24kHz 16-bit PCM WAV. The `metadata.csv` uses `|` as delimiter with format:

```
audio_00000.wav|Transcription text here.
```

## Project Structure

```
generate.py        # CLI entry point and generation orchestrator
text_processor.py  # Text loading, cleaning, and chunking
tts_client.py      # TTS API clients with retry and rate limiting
config.py          # Configuration constants
requirements.txt   # Python dependencies
```

## License

MIT
