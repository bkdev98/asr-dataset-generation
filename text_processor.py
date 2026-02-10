"""Text loading, cleaning, and chunking for Vietnamese TTS dataset generation."""

import os
import re
import random
import unicodedata

from config import (
    CHUNK_CHAR_RANGES,
    DURATION_BUCKETS,
    MAX_CHUNK_CHARS,
    MIN_CHUNK_CHARS,
)


def load_texts(input_dir: str) -> str:
    """Load and concatenate all .txt files from input directory."""
    texts = []
    txt_files = sorted(
        f for f in os.listdir(input_dir) if f.endswith(".txt")
    )
    if not txt_files:
        raise FileNotFoundError(
            f"No .txt files found in '{input_dir}'. "
            "Place your Vietnamese text files there and try again."
        )
    for filename in txt_files:
        filepath = os.path.join(input_dir, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            texts.append(f.read())
    return "\n".join(texts)


def clean_text(raw: str) -> str:
    """Clean raw text: normalize, remove digits/acronyms, fix whitespace."""
    # NFC normalization to preserve Vietnamese diacritics
    text = unicodedata.normalize("NFC", raw)

    lines = text.split("\n")
    cleaned = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        # Skip lines containing digits
        if re.search(r"\d", line):
            continue
        # Skip lines with acronyms (2+ consecutive uppercase ASCII letters)
        if re.search(r"[A-Z]{2,}", line):
            continue
        # Normalize whitespace within line
        line = re.sub(r"\s+", " ", line)
        cleaned.append(line)

    return " ".join(cleaned)


def split_sentences(text: str) -> list[str]:
    """Split text into sentences on terminal punctuation followed by space/newline."""
    # Split on . ? ! followed by whitespace or end of string
    parts = re.split(r"(?<=[.?!])\s+", text)
    sentences = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        # Ensure sentence ends with terminal punctuation
        if part[-1] not in ".?!":
            part += "."
        sentences.append(part)

    # Break long sentences into shorter fragments
    result = []
    for sent in sentences:
        if len(sent) <= MAX_CHUNK_CHARS:
            result.append(sent)
        else:
            result.extend(_split_long_sentence(sent))
    return result


def _split_long_sentence(sentence: str) -> list[str]:
    """Break a long sentence at natural pause points (commas, semicolons, dashes).

    Each fragment is capped at MAX_CHUNK_CHARS.  Fragments inherit the
    original sentence's terminal punctuation where possible; otherwise a
    period is appended.
    """
    # Split at comma/semicolon/colon/dash followed by a space
    parts = re.split(r"(?<=[,;:\-–—])\s+", sentence)

    fragments: list[str] = []
    current = ""

    for part in parts:
        if not current:
            current = part
        elif len(current) + 1 + len(part) <= MAX_CHUNK_CHARS:
            current = current + " " + part
        else:
            fragments.append(current)
            current = part

    if current:
        fragments.append(current)

    # Ensure every fragment ends with terminal punctuation
    cleaned: list[str] = []
    for frag in fragments:
        frag = frag.strip()
        if not frag or len(frag) < MIN_CHUNK_CHARS:
            continue
        if frag[-1] not in ".?!":
            # Strip trailing comma/semicolon/colon/dash and add period
            frag = frag.rstrip(",;:—–-").rstrip() + "."
        cleaned.append(frag)

    return cleaned


def _estimate_duration(text: str) -> float:
    """Estimate audio duration in seconds from character count."""
    # Use midpoint of chars-per-second range
    chars_per_sec = 17.5
    return len(text) / chars_per_sec


def _is_valid_chunk(text: str) -> bool:
    """Validate a chunk meets all requirements."""
    if not text or len(text) < MIN_CHUNK_CHARS:
        return False
    if text[-1] not in ".?!":
        return False
    if re.search(r"\d", text):
        return False
    if len(text) > MAX_CHUNK_CHARS:
        return False
    return True


def create_chunks(sentences: list[str]) -> list[str]:
    """Create ALL valid chunks from sentences, covering the full text.

    Builds chunks in 3 size buckets (short/medium/long) following the target
    distribution ratios. All valid chunks are kept — the generation loop
    randomly samples from this pool until the target duration is met.

    Returns a list of text chunks ready for TTS generation.
    """
    sentences = list(sentences)  # don't mutate caller's list
    random.shuffle(sentences)

    # Distribute sentences across buckets according to target ratios
    bucket_defs = []
    for min_s, max_s, pct in DURATION_BUCKETS:
        label = (
            "short" if max_s <= 5
            else "medium" if max_s <= 10
            else "long"
        )
        bucket_defs.append((label, pct))

    # Assign sentence ranges proportionally to each bucket
    total = len(sentences)
    buckets: dict[str, list[str]] = {}
    offset = 0
    for label, pct in bucket_defs:
        count = int(total * pct)
        buckets[label] = sentences[offset : offset + count]
        offset += count
    # Give leftovers to medium bucket
    if offset < total:
        buckets["medium"].extend(sentences[offset:])

    chunks = []

    for label, _ in bucket_defs:
        char_min, char_max = CHUNK_CHAR_RANGES[label]
        pool = buckets[label]
        idx = 0

        while idx < len(pool):
            combined = pool[idx]
            idx += 1

            # Combine consecutive sentences until we reach target char range
            while idx < len(pool) and len(combined) < char_min:
                candidate = combined + " " + pool[idx]
                if len(candidate) > char_max:
                    break
                combined = candidate
                idx += 1

            if _is_valid_chunk(combined):
                chunks.append(combined)

    return chunks


def get_distribution_stats(chunks: list[str]) -> dict:
    """Calculate duration distribution statistics for chunks."""
    short = medium = long = 0
    total_est_duration = 0.0

    for chunk in chunks:
        est = _estimate_duration(chunk)
        total_est_duration += est
        if est <= 5:
            short += 1
        elif est <= 10:
            medium += 1
        else:
            long += 1

    total = len(chunks) or 1
    return {
        "total_chunks": len(chunks),
        "estimated_hours": total_est_duration / 3600,
        "short_count": short,
        "short_pct": short / total * 100,
        "medium_count": medium,
        "medium_pct": medium / total * 100,
        "long_count": long,
        "long_pct": long / total * 100,
    }
