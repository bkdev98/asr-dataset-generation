#!/usr/bin/env python3
"""Main CLI entry point for TTS dataset generation (MiniMax / ElevenLabs)."""

import argparse
import csv
import logging
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from config import (
    DEFAULT_INPUT_DIR,
    DEFAULT_OUTPUT_DIR,
    RAW_AUDIO_SUBDIR,
    METADATA_FILENAME,
    ERROR_LOG_FILENAME,
    MIN_DURATION,
    MAX_DURATION,
    MINIMAX_VOICE_ID,
    MINIMAX_DEFAULT_RPM,
    ELEVENLABS_VOICE_ID,
    ELEVENLABS_DEFAULT_RPM,
)
from text_processor import load_texts, clean_text, split_sentences, create_chunks, get_distribution_stats
from tts_client import create_client, wav_duration


PROVIDER_DEFAULTS = {
    "minimax": {"voice_id": MINIMAX_VOICE_ID, "rpm": MINIMAX_DEFAULT_RPM},
    "elevenlabs": {"voice_id": ELEVENLABS_VOICE_ID, "rpm": ELEVENLABS_DEFAULT_RPM},
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate Vietnamese TTS dataset using MiniMax or ElevenLabs"
    )
    parser.add_argument(
        "--provider", choices=["minimax", "elevenlabs"], default="minimax",
        help="TTS provider (default: minimax)"
    )
    parser.add_argument(
        "--input-dir", default=DEFAULT_INPUT_DIR,
        help="Directory containing .txt input files (default: ./input)"
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Output directory for dataset (default: ./dataset-<provider>)"
    )
    parser.add_argument(
        "--target-hours", type=float, default=4.0,
        help="Target total audio duration in hours (default: 4.0)"
    )
    parser.add_argument(
        "--rpm", type=int, default=None,
        help="Requests per minute limit (default: per-provider)"
    )
    parser.add_argument(
        "--workers", type=int, default=4,
        help="Number of concurrent workers (default: 4)"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from last generated file, skipping existing entries"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Process text only, show stats without calling the API"
    )
    parser.add_argument(
        "--voice-id", default=None,
        help="Voice ID override (default: per-provider)"
    )
    return parser.parse_args()


def setup_logging(output_dir: str):
    """Configure logging to file and stderr."""
    os.makedirs(output_dir, exist_ok=True)
    error_log = os.path.join(output_dir, ERROR_LOG_FILENAME)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(error_log),
            logging.StreamHandler(sys.stderr),
        ],
    )


def load_existing_metadata(metadata_path: str, audio_dir: str) -> tuple[set[str], int, float]:
    """Load existing metadata.csv. Returns (used_texts, next_index, total_duration)."""
    used_texts: set[str] = set()
    max_index = -1
    total_duration = 0.0

    if os.path.exists(metadata_path):
        with open(metadata_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="|")
            for row in reader:
                if len(row) >= 2:
                    filename, text = row[0], row[1]
                    used_texts.add(text)
                    try:
                        idx = int(filename.replace("audio_", "").replace(".wav", ""))
                        if idx > max_index:
                            max_index = idx
                    except ValueError:
                        pass
                    wav_path = os.path.join(audio_dir, filename)
                    if os.path.exists(wav_path):
                        try:
                            with open(wav_path, "rb") as wf:
                                total_duration += wav_duration(wf.read())
                        except Exception:
                            pass

    return used_texts, max_index + 1, total_duration


def main():
    args = parse_args()

    # Resolve per-provider defaults
    defaults = PROVIDER_DEFAULTS[args.provider]
    rpm = args.rpm or defaults["rpm"]
    voice_id = args.voice_id or defaults["voice_id"]
    output_dir = args.output_dir or f"./dataset-{args.provider}"

    audio_dir = os.path.join(output_dir, RAW_AUDIO_SUBDIR)
    metadata_path = os.path.join(output_dir, METADATA_FILENAME)
    target_seconds = args.target_hours * 3600

    setup_logging(output_dir)
    logger = logging.getLogger(__name__)

    print(f"Provider: {args.provider} | Voice: {voice_id} | RPM: {rpm}")

    # Step 1: Load and clean text
    print(f"Loading text from '{args.input_dir}'...")
    raw_text = load_texts(args.input_dir)
    cleaned = clean_text(raw_text)
    print(f"Cleaned text: {len(cleaned):,} characters")

    # Step 2: Split and chunk — build the FULL pool
    sentences = split_sentences(cleaned)
    print(f"Sentences extracted: {len(sentences):,}")

    chunks = create_chunks(sentences)
    print(f"Chunk pool created: {len(chunks):,}")

    # Step 3: Show pool stats
    stats = get_distribution_stats(chunks)
    print(f"\n--- Chunk Pool ---")
    print(f"Total chunks available: {stats['total_chunks']}")
    print(f"Estimated total duration: {stats['estimated_hours']:.2f} hours")
    print(f"Target duration: {args.target_hours:.1f} hours")
    print(f"Short  (3-5s):  {stats['short_count']:>5} ({stats['short_pct']:.1f}%)")
    print(f"Medium (6-10s): {stats['medium_count']:>5} ({stats['medium_pct']:.1f}%)")
    print(f"Long  (10-15s): {stats['long_count']:>5} ({stats['long_pct']:.1f}%)")
    print()

    if args.dry_run:
        print("Dry run complete. No audio generated.")
        print("\n--- Sample Chunks ---")
        samples = random.sample(chunks, min(5, len(chunks)))
        for i, chunk in enumerate(samples):
            print(f"  [{i}] ({len(chunk)} chars) {chunk[:80]}...")
        return

    # Step 4: Generate audio concurrently until target duration met
    os.makedirs(audio_dir, exist_ok=True)

    # Resume support
    used_texts: set[str] = set()
    next_index = 0
    total_duration = 0.0

    if args.resume and os.path.exists(metadata_path):
        used_texts, next_index, total_duration = load_existing_metadata(
            metadata_path, audio_dir
        )
        print(f"Resuming: {next_index} clips, {total_duration / 3600:.2f}h already generated")

    # Filter out already-used chunks and shuffle for diversity
    available = [c for c in chunks if c not in used_texts]
    random.shuffle(available)

    if not available:
        print("No available chunks left. Add more input text or reduce --target-hours.")
        return

    client = create_client(args.provider, rpm=rpm, voice_id=voice_id)

    csv_mode = "a" if args.resume and os.path.exists(metadata_path) else "w"
    csv_file = open(metadata_path, csv_mode, encoding="utf-8", newline="")
    csv_writer = csv.writer(csv_file, delimiter="|")

    # Thread-safe state
    lock = threading.Lock()
    generated = 0
    failures = 0
    duration_warnings = 0
    file_counter = next_index
    stop_flag = threading.Event()

    pbar = tqdm(
        total=target_seconds,
        initial=total_duration,
        desc=f"[{args.provider}] Generating",
        unit="s",
        bar_format="{desc}: {n:.0f}/{total:.0f}s [{elapsed}<{remaining}, {rate_fmt}]",
    )

    def process_chunk(chunk: str) -> tuple[str, str, float] | None:
        if stop_flag.is_set():
            return None
        with lock:
            nonlocal file_counter
            idx = file_counter
            file_counter += 1

        audio_filename = f"audio_{idx:05d}.wav"
        audio_path = os.path.join(audio_dir, audio_filename)

        wav_data = client.generate_audio(chunk)
        duration = client.save_wav(wav_data, audio_path)
        return audio_filename, chunk, duration

    print(f"Starting generation with {args.workers} workers, {rpm} RPM...")

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {}
            pool_index = 0
            batch_size = args.workers * 2

            for _ in range(min(batch_size, len(available))):
                if pool_index >= len(available):
                    break
                chunk = available[pool_index]
                pool_index += 1
                future = executor.submit(process_chunk, chunk)
                futures[future] = chunk

            while futures:
                done = set()
                for future in as_completed(futures, timeout=300):
                    done.add(future)

                    try:
                        result = future.result()
                        if result is None:
                            continue

                        audio_filename, text, duration = result

                        with lock:
                            if duration < MIN_DURATION or duration > MAX_DURATION:
                                logger.warning(
                                    f"{audio_filename}: duration {duration:.1f}s out of range "
                                    f"[{MIN_DURATION}-{MAX_DURATION}s] for text: {text[:50]}..."
                                )
                                duration_warnings += 1

                            csv_writer.writerow([audio_filename, text])
                            csv_file.flush()
                            total_duration += duration
                            generated += 1
                            pbar.update(duration)

                        if total_duration >= target_seconds:
                            stop_flag.set()
                            break

                    except Exception as e:
                        with lock:
                            logger.error(f"Failed chunk: {e}")
                            failures += 1

                for f in done:
                    del futures[f]

                if not stop_flag.is_set():
                    while len(futures) < batch_size and pool_index < len(available):
                        chunk = available[pool_index]
                        pool_index += 1
                        future = executor.submit(process_chunk, chunk)
                        futures[future] = chunk
                    if not futures and pool_index >= len(available):
                        print(f"\nChunk pool exhausted ({pool_index} chunks used). "
                              f"Reached {total_duration / 3600:.2f}h of {args.target_hours:.1f}h target.")
                        break
                else:
                    for f in futures:
                        f.cancel()
                    break

    except KeyboardInterrupt:
        stop_flag.set()
        print("\nInterrupted by user. Progress has been saved.")
    finally:
        pbar.close()
        csv_file.close()

    # Step 5: Print summary
    print(f"\n--- Generation Summary ({args.provider}) ---")
    print(f"Generated: {generated} clips")
    print(f"Failures:  {failures}")
    print(f"Duration warnings: {duration_warnings}")
    print(f"Total duration: {total_duration / 3600:.2f} hours")
    print(f"Workers: {args.workers}, RPM: {rpm}")
    print(f"Output: {output_dir}/")


if __name__ == "__main__":
    main()
