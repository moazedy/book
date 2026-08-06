#!/usr/bin/env python3
"""
Produce an enhanced Anatolian-folk instrumental from nazani_sample.mp3,
arranged to nazani_vocal.mp3 structure, then mix + master to WAV.
"""

from __future__ import annotations

import math
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from pedalboard import (
    Chorus,
    Compressor,
    Delay,
    Gain,
    HighpassFilter,
    HighShelfFilter,
    Limiter,
    LowpassFilter,
    LowShelfFilter,
    PeakFilter,
    Pedalboard,
    Reverb,
)
from scipy.signal import butter, sosfiltfilt

SR = 44100
OUT_DIR = Path(".")
SAMPLE_PATH = OUT_DIR / "nazani_sample.mp3"
VOCAL_PATH = OUT_DIR / "nazani_vocal.mp3"
INST_OUT = OUT_DIR / "nazani_instrumental_enhanced.wav"
MIX_OUT = OUT_DIR / "nazani_mixed_mastered.wav"
MIX_MP3 = OUT_DIR / "nazani_mixed_mastered.mp3"


def load_stereo(path: Path, sr: int = SR) -> np.ndarray:
    """Return float32 array shaped (channels, samples)."""
    y, _ = librosa.load(str(path), sr=sr, mono=False)
    if y.ndim == 1:
        y = np.stack([y, y], axis=0)
    return y.astype(np.float32)


def to_mono(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return x
    return np.mean(x, axis=0)


def fade(x: np.ndarray, fade_in: int = 0, fade_out: int = 0) -> np.ndarray:
    out = x.copy()
    if fade_in > 0:
        n = min(fade_in, out.shape[-1])
        env = np.linspace(0.0, 1.0, n, dtype=np.float32)
        out[..., :n] *= env
    if fade_out > 0:
        n = min(fade_out, out.shape[-1])
        env = np.linspace(1.0, 0.0, n, dtype=np.float32)
        out[..., -n:] *= env
    return out


def soft_loop(seg: np.ndarray, target_len: int, crossfade: int = 2048) -> np.ndarray:
    """Loop a stereo segment to target_len with crossfades."""
    if seg.shape[-1] == 0:
        return np.zeros((2, target_len), dtype=np.float32)
    if seg.shape[-1] >= target_len:
        return fade(seg[:, :target_len], 0, min(crossfade, target_len // 4))

    cf = min(crossfade, seg.shape[-1] // 4, 4096)
    parts = []
    remaining = target_len
    first = True
    while remaining > 0:
        chunk = seg.copy()
        if not first and cf > 0:
            # overlap-add with previous tail
            prev = parts[-1]
            overlap = min(cf, prev.shape[-1], chunk.shape[-1])
            fade_out = np.linspace(1.0, 0.0, overlap, dtype=np.float32)
            fade_in = 1.0 - fade_out
            prev[:, -overlap:] = prev[:, -overlap:] * fade_out + chunk[:, :overlap] * fade_in
            chunk = chunk[:, overlap:]
        take = min(chunk.shape[-1], remaining)
        parts.append(chunk[:, :take])
        remaining -= take
        first = False
        if take == 0:
            break
    out = np.concatenate(parts, axis=1)
    if out.shape[-1] < target_len:
        pad = np.zeros((2, target_len - out.shape[-1]), dtype=np.float32)
        out = np.concatenate([out, pad], axis=1)
    return out[:, :target_len]


def time_stretch_stereo(y: np.ndarray, rate: float) -> np.ndarray:
    """Time-stretch stereo without changing pitch. rate>1 = faster/shorter."""
    if abs(rate - 1.0) < 0.01:
        return y
    left = librosa.effects.time_stretch(y[0], rate=rate)
    right = librosa.effects.time_stretch(y[1], rate=rate)
    n = min(len(left), len(right))
    return np.stack([left[:n], right[:n]], axis=0).astype(np.float32)


def pitch_shift_stereo(y: np.ndarray, n_steps: float) -> np.ndarray:
    if abs(n_steps) < 0.05:
        return y
    left = librosa.effects.pitch_shift(y[0], sr=SR, n_steps=n_steps)
    right = librosa.effects.pitch_shift(y[1], sr=SR, n_steps=n_steps)
    n = min(len(left), len(right))
    return np.stack([left[:n], right[:n]], axis=0).astype(np.float32)


def apply_board(y: np.ndarray, board: Pedalboard) -> np.ndarray:
    """Pedalboard expects (samples, channels) or mono."""
    x = y.T  # (samples, channels)
    out = board(x, SR)
    return np.asarray(out, dtype=np.float32).T


def band_split_enhance(y: np.ndarray) -> np.ndarray:
    """Gentle multiband enhancement emphasizing duduk air + baglama body."""
    # High shelf air, cut mud, slight mid presence
    board = Pedalboard(
        [
            HighpassFilter(cutoff_frequency_hz=60),
            LowShelfFilter(cutoff_frequency_hz=180, gain_db=-1.5),
            PeakFilter(cutoff_frequency_hz=850, gain_db=1.8, q=0.9),
            PeakFilter(cutoff_frequency_hz=2800, gain_db=2.2, q=1.1),  # duduk presence
            HighShelfFilter(cutoff_frequency_hz=6500, gain_db=1.5),
            Compressor(threshold_db=-18, ratio=2.5, attack_ms=18, release_ms=180),
        ]
    )
    return apply_board(y, board)


def make_drone(n_samples: int, freqs: list[float], amp: float = 0.04) -> np.ndarray:
    """Soft stereo harmonic drone (tanbur/oud-ish bed)."""
    t = np.arange(n_samples, dtype=np.float32) / SR
    left = np.zeros(n_samples, dtype=np.float32)
    right = np.zeros(n_samples, dtype=np.float32)
    for i, f in enumerate(freqs):
        phase = 0.15 * i
        vibrato = 1.0 + 0.002 * np.sin(2 * math.pi * (0.15 + 0.03 * i) * t)
        wave = np.sin(2 * math.pi * f * vibrato * t + phase)
        # add soft 2nd harmonic
        wave += 0.25 * np.sin(2 * math.pi * 2 * f * vibrato * t + phase * 1.3)
        wave *= amp / (1.0 + 0.35 * i)
        pan = -0.35 + 0.2 * i
        left += wave * ((1 - pan) / 2 + 0.5)
        right += wave * ((1 + pan) / 2 + 0.5)
    # slow amplitude breathing
    breath = 0.85 + 0.15 * np.sin(2 * math.pi * 0.05 * t)
    left *= breath
    right *= breath
    # filter drone so it stays under the folk instruments
    sos = butter(2, [80, 1200], btype="band", fs=SR, output="sos")
    left = sosfiltfilt(sos, left).astype(np.float32)
    right = sosfiltfilt(sos, right).astype(np.float32)
    return np.stack([left, right], axis=0)


def make_light_percussion(n_samples: int, bpm: float) -> np.ndarray:
    """Very soft frame-drum-ish pulse for Anatolian feel (sparse)."""
    y = np.zeros((2, n_samples), dtype=np.float32)
    beat = 60.0 / bpm
    # slow ballad: dum _ _ tek | dum tek _ _
    pattern = [1.0, 0.0, 0.0, 0.4, 0.85, 0.35, 0.0, 0.0]
    step = beat / 2.0
    n_steps = int(n_samples / SR / step) + 1
    rng = np.random.default_rng(7)
    for i in range(n_steps):
        vel = pattern[i % len(pattern)]
        if vel <= 0:
            continue
        start = int(i * step * SR)
        if start >= n_samples:
            break
        dur = int(0.14 * SR)
        end = min(n_samples, start + dur)
        t = np.arange(end - start, dtype=np.float32) / SR
        noise = rng.standard_normal(len(t)).astype(np.float32)
        sos = butter(1, 700, btype="low", fs=SR, output="sos")
        noise = sosfiltfilt(sos, noise).astype(np.float32)
        body = np.sin(2 * math.pi * 90 * t) * np.exp(-16 * t)
        hit = (0.75 * body + 0.25 * noise * np.exp(-28 * t)) * (0.028 * vel)
        pan = 0.12 if (i // 2) % 2 == 0 else -0.12
        y[0, start:end] += hit * (0.5 - pan / 2)
        y[1, start:end] += hit * (0.5 + pan / 2)
    return y


def arrangement_gain_envelope(n_samples: int, sections: list[tuple[float, float, float]]) -> np.ndarray:
    """
    sections: list of (start_sec, end_sec, gain)
    Returns shape (n_samples,) smoothed envelope.
    """
    env = np.ones(n_samples, dtype=np.float32) * 0.55
    for start, end, gain in sections:
        a = int(start * SR)
        b = int(min(end * SR, n_samples))
        if b > a:
            env[a:b] = gain
    # smooth ~120ms
    win = max(8, int(0.12 * SR))
    kernel = np.ones(win, dtype=np.float32) / win
    env = np.convolve(env, kernel, mode="same").astype(np.float32)
    return env


def build_instrumental(sample: np.ndarray, target_len: int, bpm: float) -> np.ndarray:
    """
    Rebuild a ~3min arrangement from the short sample.
    Sample regions (approx):
      intro/atmosphere 0-12s
      main baglama bed 12-38s
      fuller / duduk lead 38-62s
    """
    n = sample.shape[-1]
    intro = sample[:, : int(12 * SR)]
    bed = sample[:, int(10 * SR) : int(38 * SR)]
    full = sample[:, int(32 * SR) : n]
    # slight slow-down so instrumental sits under slightly-faster-than-sung feel
    # vocal ~136; keep bed near that, a touch quicker
    bed = time_stretch_stereo(bed, rate=1.03)
    full = time_stretch_stereo(full, rate=1.02)
    intro = time_stretch_stereo(intro, rate=0.98)

    # optional darker cousin of bed for verses (pitch down a touch)
    bed_dark = pitch_shift_stereo(bed, n_steps=-2.0)
    bed_dark = time_stretch_stereo(bed_dark, rate=1.0)

    # Song map (seconds) based on vocal phrasing / energy
    # verse -> chorus (be to donia) -> bridge (ka to arowy) -> chorus -> outro
    sections_material = [
        # (start, end, material, material_gain)
        (0.0, 6.0, intro, 0.7),
        (6.0, 53.0, bed_dark, 0.75),  # verse
        (53.0, 76.0, full, 1.0),  # chorus 1
        (76.0, 120.0, bed, 0.85),  # bridge / next part
        (120.0, 155.0, full, 1.05),  # chorus return / lift
        (155.0, 180.5, intro, 0.65),  # outro dissolve
    ]

    out = np.zeros((2, target_len), dtype=np.float32)
    for start, end, mat, g in sections_material:
        a = int(start * SR)
        b = min(int(end * SR), target_len)
        if b <= a:
            continue
        seg = soft_loop(mat, b - a, crossfade=int(0.08 * SR))
        # micro crossfade into place
        cf = min(int(0.15 * SR), (b - a) // 4)
        placed = seg * g
        if cf > 0 and a > 0:
            fade_in = np.linspace(0.0, 1.0, cf, dtype=np.float32)
            fade_out = 1.0 - fade_in
            out[:, a : a + cf] = out[:, a : a + cf] * fade_out + placed[:, :cf] * fade_in
            out[:, a + cf : b] += placed[:, cf:]
        else:
            out[:, a:b] += placed

    # supporting layers
    # A minor-ish / E-centered Anatolian color from sample chroma (E/A strong)
    drone = make_drone(target_len, freqs=[82.41, 110.0, 164.81], amp=0.028)  # E2 A2 E3
    perc = make_light_percussion(target_len, bpm=bpm)

    # section dynamics for layers
    dyn = arrangement_gain_envelope(
        target_len,
        [
            (0, 6, 0.45),
            (6, 53, 0.7),
            (53, 76, 1.0),
            (76, 120, 0.8),
            (120, 155, 1.05),
            (155, 181, 0.5),
        ],
    )
    out *= dyn
    drone *= dyn * 0.85
    # percussion mostly in chorus / lift
    perc_env = arrangement_gain_envelope(
        target_len,
        [
            (0, 53, 0.15),
            (53, 76, 0.9),
            (76, 120, 0.35),
            (120, 155, 1.0),
            (155, 181, 0.1),
        ],
    )
    perc *= perc_env

    mixed = out + drone + perc
    mixed = band_split_enhance(mixed)

    # space: hall-ish but not wash
    space = Pedalboard(
        [
            Chorus(rate_hz=0.15, depth=0.15, mix=0.12),
            Reverb(room_size=0.45, damping=0.4, wet_level=0.18, dry_level=0.85, width=0.9),
            Delay(delay_seconds=0.28, feedback=0.12, mix=0.08),
        ]
    )
    mixed = apply_board(mixed, space)

    # normalize instrumental peak to ~-3 dBFS before vocal mix
    peak = np.max(np.abs(mixed)) + 1e-9
    mixed = mixed * (10 ** (-3.0 / 20.0) / peak)
    mixed = fade(mixed, fade_in=int(0.02 * SR), fade_out=int(0.8 * SR))
    return mixed.astype(np.float32)


def process_vocal(vocal: np.ndarray) -> np.ndarray:
    """Clean, present vocal chain for folk ballad."""
    # ensure stereo
    if vocal.ndim == 1:
        vocal = np.stack([vocal, vocal], axis=0)
    elif vocal.shape[0] == 1:
        vocal = np.concatenate([vocal, vocal], axis=0)

    board = Pedalboard(
        [
            HighpassFilter(cutoff_frequency_hz=90),
            Compressor(threshold_db=-22, ratio=3.0, attack_ms=10, release_ms=120),
            PeakFilter(cutoff_frequency_hz=3200, gain_db=2.0, q=1.0),
            PeakFilter(cutoff_frequency_hz=250, gain_db=-2.0, q=0.8),
            HighShelfFilter(cutoff_frequency_hz=8000, gain_db=1.5),
            Reverb(room_size=0.35, damping=0.45, wet_level=0.16, dry_level=0.9, width=0.7),
            Delay(delay_seconds=0.22, feedback=0.1, mix=0.07),
            Gain(gain_db=2.5),
        ]
    )
    return apply_board(vocal, board)


def duck_instrumental(inst: np.ndarray, vocal_mono: np.ndarray, amount: float = 0.45) -> np.ndarray:
    """Sidechain-ish ducking so vocal stays clear."""
    # envelope from vocal
    hop = 512
    frame = 2048
    # pad
    n = min(inst.shape[-1], len(vocal_mono))
    v = vocal_mono[:n]
    # RMS envelope
    pad = frame // 2
    vp = np.pad(v, (pad, pad))
    rms = np.array(
        [np.sqrt(np.mean(vp[i : i + frame] ** 2)) for i in range(0, n, hop)],
        dtype=np.float32,
    )
    # upsample envelope
    env = np.repeat(rms, hop)[:n]
    # smooth
    win = int(0.05 * SR)
    kernel = np.ones(win, dtype=np.float32) / win
    env = np.convolve(env, kernel, mode="same")
    env = env / (env.max() + 1e-9)
    gain = 1.0 - amount * env
    gain = np.clip(gain, 0.35, 1.0).astype(np.float32)
    out = inst[:, :n] * gain
    if inst.shape[-1] > n:
        out = np.concatenate([out, inst[:, n:]], axis=1)
    return out


def master(mix: np.ndarray) -> np.ndarray:
    board = Pedalboard(
        [
            HighpassFilter(cutoff_frequency_hz=40),
            LowShelfFilter(cutoff_frequency_hz=120, gain_db=0.8),
            PeakFilter(cutoff_frequency_hz=450, gain_db=-1.0, q=0.7),
            PeakFilter(cutoff_frequency_hz=3000, gain_db=1.2, q=0.9),
            HighShelfFilter(cutoff_frequency_hz=9000, gain_db=1.0),
            Compressor(threshold_db=-14, ratio=2.2, attack_ms=20, release_ms=220),
            Limiter(threshold_db=-1.0, release_ms=100),
        ]
    )
    out = apply_board(mix, board)
    # final safety + loudness target ~ -12 LUFS-ish via peak/rms heuristic
    peak = np.max(np.abs(out)) + 1e-9
    out = out * min(1.0, 0.98 / peak)
    rms = np.sqrt(np.mean(out**2)) + 1e-9
    target_rms = 10 ** (-14.0 / 20.0)
    out = out * min(1.15, target_rms / rms)
    peak = np.max(np.abs(out)) + 1e-9
    if peak > 0.99:
        out = out * (0.99 / peak)
    return out.astype(np.float32)


def main() -> None:
    print("Loading sources…")
    sample = load_stereo(SAMPLE_PATH)
    vocal_raw = load_stereo(VOCAL_PATH)
    vocal_len = vocal_raw.shape[-1]
    # slight trim of leading silence for tighter start, keep full length canvas
    target_len = vocal_len + int(1.5 * SR)  # short instrumental tail after vocal

    # tempo from vocal
    vmono = to_mono(vocal_raw)
    tempo = float(np.atleast_1d(librosa.beat.beat_track(y=vmono, sr=SR)[0])[0])
    # beat tracker often returns double-time on ballads; prefer ~80s pulse
    if tempo > 110:
        tempo = tempo / 2.0
    # user asked a little faster than the sung take
    bpm = tempo * 1.04
    print(f"Vocal pulse≈{tempo:.1f} → arrangement bpm≈{bpm:.1f}")
    print(f"Target length {target_len / SR:.1f}s")

    print("Building enhanced instrumental…")
    instrumental = build_instrumental(sample, target_len, bpm=bpm)
    sf.write(INST_OUT, instrumental.T, SR, subtype="PCM_24")
    print(f"Wrote {INST_OUT}")

    print("Processing vocal…")
    vocal = process_vocal(vocal_raw)
    # pad vocal to target
    if vocal.shape[-1] < target_len:
        pad = np.zeros((2, target_len - vocal.shape[-1]), dtype=np.float32)
        vocal = np.concatenate([vocal, pad], axis=1)
    else:
        vocal = vocal[:, :target_len]

    print("Ducking & mixing…")
    inst_ducked = duck_instrumental(instrumental, to_mono(vocal_raw), amount=0.5)
    # balance: vocal present, music supportive
    vocal_gain = 10 ** (2.0 / 20.0)
    inst_gain = 10 ** (-1.5 / 20.0)
    mix = vocal[:, :target_len] * vocal_gain + inst_ducked[:, :target_len] * inst_gain
    mix = fade(mix, fade_in=int(0.01 * SR), fade_out=int(1.0 * SR))

    print("Mastering…")
    mastered = master(mix)
    sf.write(MIX_OUT, mastered.T, SR, subtype="PCM_24")
    print(f"Wrote {MIX_OUT}")

    # also mp3 for easier preview / smaller download
    try:
        import subprocess

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(MIX_OUT),
                "-codec:a",
                "libmp3lame",
                "-b:a",
                "320k",
                str(MIX_MP3),
            ],
            check=True,
            capture_output=True,
        )
        print(f"Wrote {MIX_MP3}")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(INST_OUT),
                "-codec:a",
                "libmp3lame",
                "-b:a",
                "320k",
                str(OUT_DIR / "nazani_instrumental_enhanced.mp3"),
            ],
            check=True,
            capture_output=True,
        )
        print("Wrote nazani_instrumental_enhanced.mp3")
    except Exception as e:
        print("MP3 export skipped:", e)

    # stats
    def stats(name: str, x: np.ndarray) -> None:
        peak = 20 * np.log10(np.max(np.abs(x)) + 1e-12)
        rms = 20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-12)
        print(f"{name}: peak={peak:.1f} dBFS  rms={rms:.1f} dBFS  dur={x.shape[-1]/SR:.1f}s")

    stats("instrumental", instrumental)
    stats("mixed", mastered)


if __name__ == "__main__":
    main()
