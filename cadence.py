# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Lewis James Seals Jr.
"""Cadence: a rule-based, CPU-only instrumental song renderer.

    python cadence.py song.json -o song.wav --seed 7

song.json: {"style": "slow, warm, 70 BPM", "lyrics": "[verse]\\nline\\n[chorus]\\nline"}
Lyrics set the song's structure and melody rhythm. They are not sung.
"""

import argparse
import json
import re
import wave
from pathlib import Path

import numpy as np

RATE = 48000
MAJOR, MINOR = (0, 2, 4, 5, 7, 9, 11), (0, 2, 3, 5, 7, 8, 10)
PROGRESSIONS = {"verse": (0, 5, 3, 4), "chorus": (0, 4, 5, 3), "bridge": (5, 3, 0, 4)}
DARK = re.compile(r"\b(minor|sad|dark|blue|blues|melanchol\w*)\b", re.I)


def parse_sections(lyrics: str) -> list[tuple[str, list[str]]]:
    """Split lyrics into (tag, lines). Text before any tag counts as a verse."""
    sections = []
    for raw in lyrics.splitlines():
        line = raw.strip()
        tag = re.fullmatch(r"\[(.+)\]", line)
        if tag:
            sections.append((tag.group(1).strip().lower(), []))
        elif line:
            if not sections:
                sections.append(("verse", []))
            sections[-1][1].append(line)
    if not sections:
        raise ValueError("Lyrics are empty")
    return sections


def parse_tempo(style: str) -> int:
    found = re.search(r"(\d{2,3})\s*bpm", style, re.I)
    return min(200, max(40, int(found.group(1)))) if found else 90


def note(midi, seconds, gain, harmonics, attack=0.01, decay=1.5):
    t = np.arange(int(seconds * RATE)) / RATE
    hz = 440 * 2 ** ((midi - 69) / 12)
    signal = sum(a * np.sin(2 * np.pi * hz * k * t) for k, a in enumerate(harmonics, 1))
    envelope = np.minimum(1, t / attack) * np.exp(-decay * t)
    return gain * signal * envelope * np.clip((seconds - t) / 0.05, 0, 1)


def render(style: str, lyrics: str, seed: int = 0, key: int = 60) -> np.ndarray:
    """Return stereo samples shaped [n, 2] in the range -1 to 1."""
    rng = np.random.default_rng(seed)
    beat = 60 / parse_tempo(style)
    scale = MINOR if DARK.search(style) else MAJOR
    sections = parse_sections(lyrics)
    bar_counts = [max(4, min(16, 2 * len(lines))) for _, lines in sections]
    mix = np.zeros((int(RATE * (4 * beat * sum(bar_counts) + 1)), 2))

    def add(start, signal, pan=0.5):
        i = int(start * RATE)
        signal = signal[: len(mix) - i]
        mix[i : i + len(signal)] += np.outer(signal, (1 - pan, pan))

    def pitch(degree, base):
        octave, step = divmod(degree, 7)
        return base + 12 * octave + scale[step]

    bar_start = 0.0
    motifs = {}  # repeated sections reuse their melody
    for (tag, lines), bars in zip(sections, bar_counts):
        progression = PROGRESSIONS.get(tag.split()[0], PROGRESSIONS["verse"])
        loud = 1.25 if tag.startswith("chorus") else 1.0
        name = (tag, tuple(lines))
        if name not in motifs:
            busy = sum(len(l.split()) for l in lines) / max(1, len(lines)) > 6
            steps = 8 if busy else 4
            motifs[name] = [rng.integers(0, 3, steps) for _ in range(bars)]
        for bar, motif in enumerate(motifs[name]):
            root = progression[bar % 4]
            chord = [root, root + 2, root + 4]
            for j, degree in enumerate(chord):
                add(bar_start, note(pitch(degree, key), 4 * beat, 0.13 * loud,
                                    (1, 0.4, 0.2), 0.03, 0.7), 0.3 + 0.2 * j)
            for q in (0, 2):
                add(bar_start + q * beat,
                    note(pitch(root, key - 24), 2 * beat, 0.3 * loud, (1, 0.3), 0.01, 1.2))
            length = 4 * beat / len(motif)
            for i, choice in enumerate(motif):
                add(bar_start + i * length,
                    note(pitch(chord[choice], key + 12), length, 0.17 * loud,
                         (1, 0.2), 0.02, 2.0), 0.55)
            for q in range(4):
                t = np.arange(int(0.25 * RATE)) / RATE
                if q % 2 == 0:
                    phase = 50 * t + 40 * (1 - np.exp(-30 * t)) / 30
                    hit = 0.45 * np.sin(2 * np.pi * phase) * np.exp(-14 * t)
                else:
                    hit = 0.15 * rng.standard_normal(len(t)) * np.exp(-25 * t)
                add(bar_start + q * beat, hit * loud)
            bar_start += 4 * beat
    return mix * (0.89 / np.abs(mix).max())


def save_wav(samples: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
        wav.writeframes((samples * 32767).astype("<i2").tobytes())


def main():
    parser = argparse.ArgumentParser(description="Render an instrumental WAV on the CPU")
    parser.add_argument("song", type=Path, help="JSON with style and lyrics")
    parser.add_argument("-o", "--output", type=Path, default=Path("song.wav"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    song = json.loads(args.song.read_text(encoding="utf-8"))
    if not isinstance(song, dict) or not all(isinstance(song.get(k), str) for k in ("style", "lyrics")):
        raise SystemExit("The JSON needs style and lyrics strings")
    samples = render(song["style"], song["lyrics"], args.seed)
    save_wav(samples, args.output)
    print(f"Saved {args.output} ({len(samples) / RATE:.1f} s)")


if __name__ == "__main__":
    main()
