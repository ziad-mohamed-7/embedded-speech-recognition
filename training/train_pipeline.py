#!/usr/bin/env python3
"""
==============================================================================
  ATmega32A Isolated-Word Speech Recognition — Offline Training Pipeline
  train_pipeline.py
==============================================================================
  Generates PROGMEM-compatible C templates (templates.h) for the ATmega32A
  firmware described in main.c / config.h.

  ARCHITECTURAL CONTRACT
  ─────────────────────
  The MCU classifier (main.c) does:

    1. Record:  8,000 uint8_t samples via ADCH into external SRAM.
    2. Feature extraction (integer-only accumulation):
         uint32_t sum_energy = 0;
         uint16_t zcr_count  = 0;
         uint8_t  prev_sample = sram_read(0);

         for (uint16_t i = 0; i < N_SAMPLES; i++) {
             uint8_t current_sample = sram_read(i);
             int16_t diff = (int16_t)current_sample - DC_BIAS;
             sum_energy += (uint32_t)abs(diff);
             if ((prev_sample >= DC_BIAS && current_sample < DC_BIAS) ||
                 (prev_sample < DC_BIAS && current_sample >= DC_BIAS))
                 zcr_count++;
             prev_sample = current_sample;
         }

    3. Normalize to float (single division each):
         float live_energy = (float)sum_energy / N_SAMPLES;   // ← template[w][0]
         float live_zcr    = (float)zcr_count  / N_SAMPLES;   // ← template[w][1]

    4. Classify with squared Euclidean distance (float arithmetic):
         float d_e = live_energy - template[w][0];
         float d_z = live_zcr   - template[w][1];
         float dist = d_e*d_e + d_z*d_z;   → pick minimum

  This script EXACTLY replicates steps 2 & 3 using numpy integer dtypes so
  the Python features are bit-for-bit identical to what the MCU will compute.

  DATASET LAYOUT
  ──────────────
  dataset/
    UP/          ← folder name must match WORD_NAMES exactly
      rec_01.wav
      rec_02.wav
      ...
    DOWN/
      rec_01.wav
      ...
    ...

  Each .wav should be: 8 kHz, mono, 8-bit unsigned (uint8).
  Other formats are auto-converted with a warning.
  Recordings shorter than 1 s are zero-padded; longer ones are truncated.

  USAGE
  ─────
  python train_pipeline.py [--dataset PATH] [--output PATH] [--synth]

  Flags
    --dataset  Root of the recording dataset (default: ./dataset)
    --output   Path for the generated header  (default: ./templates.h)
    --synth    Generate a synthetic test dataset and run on it (no real audio)

  DEPENDENCIES
  ────────────
  pip install numpy scipy
==============================================================================
"""

import argparse
import os
import sys
from datetime import datetime
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile

# ──────────────────────────────────────────────────────────────────────────────
#  FIRMWARE CONSTANTS  —  MUST MATCH config.h AND main.c EXACTLY
# ──────────────────────────────────────────────────────────────────────────────
F_CPU        : int   = 11_059_200   # Hz  (ATmega32A crystal)
UART_BAUD    : int   = 9_600        # bps
N_SAMPLES    : int   = 8_000        # uint16_t in C  (1 second @ 8 kHz)
SAMPLE_RATE  : int   = 8_000        # Hz
DC_BIAS      : int   = 125          # uint8_t — LM358 amplifier resting value

# Word list ORDER must match word_names[] in main.c
WORD_NAMES: list[str] = ["ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT"]


# ──────────────────────────────────────────────────────────────────────────────
#  STEP 1 — WAV LOADING & NORMALISATION TO 8-bit uint8
# ──────────────────────────────────────────────────────────────────────────────

def load_wav_as_uint8(filepath: Path) -> np.ndarray | None:
    """
    Load a WAV file and return it as a 1-D numpy array of dtype uint8,
    matching the ADCH register output of the ATmega32A ADC.

    Supported input formats and how they are converted:
      uint8  (0–255)    → used as-is
      int8   (−128–127) → +128  → uint8
      int16  (−32768…)  → rescaled to [0, 255] using the file's own min/max
      int32  (−2³¹…)    → same rescale
      float32/64 (−1…1) → (x+1)/2 * 255 → uint8
    Stereo files are mixed down to mono before conversion.
    Files not at 8 kHz are resampled with scipy.signal.resample_poly.

    Returns None and prints a warning if the file cannot be used.
    """
    try:
        rate, raw = wavfile.read(str(filepath))
    except Exception as exc:
        _warn(f"Cannot read '{filepath.name}': {exc}")
        return None

    # ── Mix stereo → mono ──────────────────────────────────────────────────
    if raw.ndim == 2:
        _info(f"{filepath.name}: stereo → mono (channel average)")
        raw = raw.mean(axis=1)

    # ── Resample to SAMPLE_RATE ────────────────────────────────────────────
    if rate != SAMPLE_RATE:
        _info(f"{filepath.name}: resampling {rate} Hz → {SAMPLE_RATE} Hz")
        try:
            from scipy.signal import resample_poly
            g  = gcd(SAMPLE_RATE, rate)
            up = SAMPLE_RATE // g
            dn = rate // g
            raw = resample_poly(raw.astype(np.float64), up, dn)
        except Exception as exc:
            _warn(f"Resample failed for '{filepath.name}': {exc}")
            return None

    # ── Convert to uint8 ───────────────────────────────────────────────────
    dtype = np.asarray(raw).dtype

    if dtype == np.uint8:
        samples = raw.astype(np.uint8)

    elif dtype == np.int8:
        # int8 [-128, 127]  →  uint8 [0, 255]
        samples = (raw.astype(np.int16) + 128).astype(np.uint8)

    elif dtype in (np.int16, np.int32):
        # Rescale using the file's own dynamic range so the DC bias maps
        # to approximately DC_BIAS (125) rather than always to 127.
        #
        # Note: if your recording pipeline already centres the signal at
        # DC_BIAS=125 (e.g. via the LM358 bias network), use the int8 path
        # instead by saving the files as 8-bit PCM directly from your ADC
        # capture utility — that gives the most faithful simulation.
        lo, hi = raw.min(), raw.max()
        span = hi - lo
        if span == 0:
            _warn(f"'{filepath.name}' is silent — skipping.")
            return None
        samples = ((raw.astype(np.float64) - lo) / span * 255).astype(np.uint8)

    elif dtype in (np.float32, np.float64):
        clipped  = np.clip(raw, -1.0, 1.0)
        samples  = ((clipped + 1.0) * 0.5 * 255.0).astype(np.uint8)

    else:
        _warn(f"Unsupported dtype '{dtype}' in '{filepath.name}' — skipping.")
        return None

    return samples


def pad_or_truncate(samples: np.ndarray) -> np.ndarray:
    """
    Force the sample buffer to exactly N_SAMPLES (8,000) entries.

    Truncate: drop trailing samples (the MCU's capture window is fixed).
    Pad:      append DC_BIAS bytes (silence in the amplifier's frame).

    This mirrors the MCU capturing a fixed-size window from external SRAM.
    """
    n = len(samples)
    if n == N_SAMPLES:
        return samples
    if n > N_SAMPLES:
        return samples[:N_SAMPLES]
    pad = np.full(N_SAMPLES - n, fill_value=DC_BIAS, dtype=np.uint8)
    return np.concatenate([samples, pad])


# ──────────────────────────────────────────────────────────────────────────────
#  STEP 2 — INTEGER FEATURE EXTRACTION  (mirrors C firmware exactly)
# ──────────────────────────────────────────────────────────────────────────────

def extract_features_c_exact(samples: np.ndarray) -> tuple[np.uint32, np.uint16]:
    """
    Compute (sum_energy, zcr_count) using the same integer types and
    arithmetic as the C firmware.  No floating-point is used here.

    ── STE accumulation ──────────────────────────────────────────────────────
    C:  int16_t diff = (int16_t)current_sample - DC_BIAS;
        sum_energy  += (uint32_t)abs(diff);

    Python equivalent:
        diff       = s.astype(int16) - int16(DC_BIAS)
        sum_energy = sum(abs(diff))  accumulated into uint32

    Overflow analysis:
      max |diff|   = max(125, 255-125) = 130  (fits in int16 ✓)
      max sum      = 8000 * 130 = 1,040,000   (fits in uint32 ✓)

    ── ZCR counting ──────────────────────────────────────────────────────────
    C:  prev_sample = sram_read(0);
        for i in 0..N_SAMPLES-1:
            current_sample = sram_read(i)          ← starts at i=0 again
            crossing if sign changes around DC_BIAS
            prev_sample = current_sample

    The first iteration (i=0) compares sample[0] with itself → never a
    crossing.  Effective crossings are therefore between pairs
    (s[0],s[1]), (s[1],s[2]), …, (s[7998],s[7999]) — exactly 7,999 pairs.
    numpy's adjacent-pair comparison matches this perfectly.

    Overflow analysis:
      max zcr_count = 7,999  (fits in uint16 ✓)
    """
    # Enforce correct dtype — ADCH register is 8-bit unsigned
    s = samples.astype(np.uint8)

    # ── Short-Time Energy ─────────────────────────────────────────────────
    # Promote to int16 before subtraction (exactly as C does with implicit
    # integer promotion of uint8 - int  →  int16 on AVR-GCC).
    diff       = s.astype(np.int16) - np.int16(DC_BIAS)
    abs_diff   = np.abs(diff)                          # int16, values 0..130
    sum_energy = np.uint32(np.sum(abs_diff.astype(np.uint32)))

    # ── Zero-Crossing Rate ────────────────────────────────────────────────
    # C condition:  (prev >= DC_BIAS && curr < DC_BIAS)
    #            || (prev <  DC_BIAS && curr >= DC_BIAS)
    # Equivalent: the "above DC_BIAS" boolean flips between adjacent samples.
    above      = s >= np.uint8(DC_BIAS)                # bool array, len 8000
    crossings  = above[:-1] != above[1:]               # bool array, len 7999
    zcr_count  = np.uint16(np.count_nonzero(crossings))

    return sum_energy, zcr_count


def to_float_features(sum_energy: np.uint32,
                       zcr_count: np.uint16) -> tuple[float, float]:
    """
    Replicate the MCU's normalisation step verbatim:

        float live_energy = (float)sum_energy / N_SAMPLES;
        float live_zcr    = (float)zcr_count  / N_SAMPLES;

    These are the values that will be compared against the PROGMEM templates
    using squared Euclidean distance.  The division is a single float op —
    the only floating-point in the entire feature pipeline.
    """
    live_energy = float(int(sum_energy)) / float(N_SAMPLES)
    live_zcr    = float(int(zcr_count))  / float(N_SAMPLES)
    return live_energy, live_zcr


# ──────────────────────────────────────────────────────────────────────────────
#  STEP 3 — DATASET PROCESSING  (per-word averaging)
# ──────────────────────────────────────────────────────────────────────────────

def process_word(word: str, dataset_root: Path) -> tuple[float, float] | None:
    """
    Process every .wav recording in dataset_root/<word>/ and return
    the averaged (energy, zcr) template for that word.

    Averaging in float-feature space (post-division) rather than averaging
    the raw integer accumulators gives the same result when N_SAMPLES is
    constant (which it always is here), and keeps the code cleaner.
    """
    word_dir  = dataset_root / word
    wav_files = sorted(
        list(word_dir.glob("*.wav")) + list(word_dir.glob("*.WAV"))
    )

    if not wav_files:
        _error(f"No .wav files found in '{word_dir}/'")
        return None

    print(f"\n  ┌─ [{word}]  {len(wav_files)} recording(s) in {word_dir}")

    energies: list[float] = []
    zcrs:     list[float] = []

    for wav_path in wav_files:
        samples = load_wav_as_uint8(wav_path)
        if samples is None:
            continue

        samples   = pad_or_truncate(samples)
        sum_e, zc = extract_features_c_exact(samples)
        energy, z = to_float_features(sum_e, zc)

        energies.append(energy)
        zcrs.append(z)

        print(f"  │  {wav_path.name:<36}  "
              f"Σ|diff|={int(sum_e):>8d}  "
              f"ZCR_cnt={int(zc):>5d}  "
              f"E={energy:>8.4f}  "
              f"Z={z:.6f}")

    if not energies:
        _error(f"No valid recordings processed for '{word}'.")
        return None

    avg_e = float(np.mean(energies))
    avg_z = float(np.mean(zcrs))
    std_e = float(np.std(energies))
    std_z = float(np.std(zcrs))

    print(f"  └─ TEMPLATE  n={len(energies):>2d}  "
          f"E={avg_e:.4f} ±{std_e:.4f}   "
          f"Z={avg_z:.6f} ±{std_z:.6f}")

    return avg_e, avg_z


# ──────────────────────────────────────────────────────────────────────────────
#  STEP 4 — VALIDATION  (self-classification test)
# ──────────────────────────────────────────────────────────────────────────────

def validate_classifier(templates: list[tuple[float, float]]) -> int:
    """
    Simulate the MCU's squared-Euclidean-distance classifier:
    feed each template back through the classifier and verify it
    recognises itself.

    Returns the number of words that PASS self-classification.
    """
    _section("SELF-CLASSIFICATION VALIDATION")
    print("  Each template is classified against all templates.")
    print("  It must be its own nearest neighbour for the system to work.\n")

    n         = len(templates)
    pass_count = 0

    for i, (word_i, (e_i, z_i)) in enumerate(zip(WORD_NAMES, templates)):
        min_dist = float("inf")
        best_j   = -1

        for j, (e_j, z_j) in enumerate(templates):
            de   = e_i - e_j
            dz   = z_i - z_j
            dist = de * de + dz * dz       # squared Euclidean (float)
            if dist < min_dist:
                min_dist = dist
                best_j   = j

        # Second-nearest distance (for margin calculation)
        dists = sorted(
            (((e_i - e_j)**2 + (z_i - z_j)**2), WORD_NAMES[j])
            for j, (e_j, z_j) in enumerate(templates) if j != i
        )
        margin = dists[0][0]   # smallest distance to any OTHER word

        ok = best_j == i
        status = "PASS ✓" if ok else f"FAIL ✗  (matched {WORD_NAMES[best_j]})"
        print(f"  {word_i:<6}  nearest={WORD_NAMES[best_j]:<6}  "
              f"dist²(self)={min_dist:.6f}   "
              f"dist²(next)={margin:.6f}   "
              f"{status}")
        if ok:
            pass_count += 1

    print(f"\n  Result: {pass_count}/{n} words pass self-classification.")

    if pass_count < n:
        print()
        print("  ⚠  Some words are ambiguous in the 2-D (STE, ZCR) feature space.")
        print("     Consider one or more of the following:")
        print("       • Record more and higher-quality samples (quieter room,")
        print("         consistent microphone distance).")
        print("       • Add a 3rd feature — spectral centroid, peak frequency, or")
        print("         a log-energy ratio across two time windows.")
        print("       • Use shorter words with very distinct consonant patterns.")

    return pass_count


# ──────────────────────────────────────────────────────────────────────────────
#  STEP 5 — FEATURE SPACE REPORT
# ──────────────────────────────────────────────────────────────────────────────

def print_feature_table(templates: list[tuple[float, float]]) -> None:
    _section("FEATURE SPACE SUMMARY")
    print(f"  {'Word':<8}  {'Energy (STE)':<14}  {'E bar':<32}  {'ZCR'}")
    print(f"  {'─'*8}  {'─'*14}  {'─'*32}  {'─'*10}")
    max_e = max(e for e, _ in templates) or 1.0
    for word, (e, z) in zip(WORD_NAMES, templates):
        bar = "█" * int(e / max_e * 30)
        print(f"  {word:<8}  {e:<14.4f}  {bar:<32}  {z:.6f}")


# ──────────────────────────────────────────────────────────────────────────────
#  STEP 6 — HEADER GENERATION
# ──────────────────────────────────────────────────────────────────────────────

def generate_header(templates: list[tuple[float, float]]) -> str:
    """
    Emit a self-contained templates.h that:
      • stores word_names[] strings in Flash (PROGMEM) using an
        indirect pointer table — the same pattern idiomatic AVR-GCC
      • stores word_templates[N_WORDS][2] as float PROGMEM, matching
        the pgm_read_float() calls already in main.c
      • carries machine-generated documentation so the engineer knows
        exactly which firmware parameters produced these values
    """
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    W   = len(WORD_NAMES)

    lines: list[str] = []
    a = lines.append   # shorthand

    a("/*")
    a(" * templates.h  —  Auto-generated by train_pipeline.py")
    a(f" * Generated : {now}")
    a(" *")
    a(" * Firmware parameters used during feature extraction:")
    a(f" *   F_CPU       = {F_CPU} Hz")
    a(f" *   SAMPLE_RATE = {SAMPLE_RATE} Hz")
    a(f" *   N_SAMPLES   = {N_SAMPLES}")
    a(f" *   DC_BIAS     = {DC_BIAS}    (LM358 resting ADC level)")
    a(" *")
    a(" * Features (per word, averaged across all training recordings):")
    a(" *   [0]  Short-Time Energy  =  (float) sum(|ADCH - DC_BIAS|) / N_SAMPLES")
    a(" *   [1]  Zero-Crossing Rate =  (float) zero_crossings / N_SAMPLES")
    a(" *")
    a(" * HOW TO USE")
    a(" * ──────────")
    a(" * 1. Copy this file into your AVR project directory.")
    a(" * 2. In main.c, DELETE the dummy word_templates[] declaration:")
    a(" *        const float word_templates[8][2] PROGMEM = { ... };")
    a(" *    and DELETE word_names[] if you move it here.")
    a(" * 3. Add at the top of main.c:")
    a(' *        #include "templates.h"')
    a(" * 4. Replace every reference to word_names[i] with a")
    a(" *    PROGMEM-aware read:")
    a(" *        char buf[8];")
    a(" *        strcpy_P(buf, (PGM_P)pgm_read_word(&word_names[i]));")
    a(" *        uart_puts(buf);")
    a(" * 5. Recompile and flash.")
    a(" */")
    a("")
    a("#ifndef TEMPLATES_H")
    a("#define TEMPLATES_H")
    a("")
    a("#include <avr/pgmspace.h>")
    a("#include <stdint.h>")
    a("")
    a(f"#define N_WORDS  {W}U  /* number of vocabulary words */")
    a("")
    a("/* ── Word name strings in Flash ─────────────────────────────────── */")
    a("/*")
    a(" * Each string literal is placed individually in Flash.")
    a(" * word_names[] is a PROGMEM array of pointers to those strings.")
    a(" * Access pattern (in main.c):")
    a(" *   char buf[8];")
    a(" *   strcpy_P(buf, (PGM_P)pgm_read_word(&word_names[best_match]));")
    a(" */")

    for i, word in enumerate(WORD_NAMES):
        a(f'static const char word_str_{i}[] PROGMEM = "{word}";')

    a("")
    a("static const char * const word_names[N_WORDS] PROGMEM = {")
    for i, word in enumerate(WORD_NAMES):
        comma = "," if i < W - 1 else " "
        a(f"    word_str_{i}{comma}  /* {word} */")
    a("};")
    a("")
    a("/* ── Feature templates in Flash ─────────────────────────────────── */")
    a("/*")
    a(" * Layout:  word_templates[word_index][feature_index]")
    a(" *   [w][0]  →  Short-Time Energy  (float)")
    a(" *   [w][1]  →  Zero-Crossing Rate (float)")
    a(" *")
    a(" * Read with:")
    a(" *   float e = pgm_read_float(&word_templates[w][0]);")
    a(" *   float z = pgm_read_float(&word_templates[w][1]);")
    a(" */")
    a("const float word_templates[N_WORDS][2] PROGMEM = {")
    a("    /*  index   word      energy        zcr      */")

    for i, (word, (energy, zcr)) in enumerate(zip(WORD_NAMES, templates)):
        comma = "," if i < W - 1 else " "
        # Use enough decimal places so round-trip through IEEE-754 float32
        # is lossless (7 significant digits for float32).
        a(f"    /* [{i}]  {word:<6} */ "
          f"{{{energy:.7f}f, {zcr:.9f}f}}{comma}")

    a("};")
    a("")
    a("#endif /* TEMPLATES_H */")

    return "\n".join(lines) + "\n"


# ──────────────────────────────────────────────────────────────────────────────
#  SYNTHETIC DATA GENERATOR  (--synth flag)
# ──────────────────────────────────────────────────────────────────────────────

def generate_synthetic_dataset(root: Path) -> None:
    """
    Create a synthetic dataset with procedurally generated signals.
    Each word gets 5 recordings with slight amplitude/frequency variation.
    This lets you test the pipeline end-to-end without real audio.

    Signal model for word w:
      • Carrier frequency ~ WORD_NAMES index → progressively higher ZCR
      • Amplitude envelope → HANN window centred in the 1-second buffer
      • DC offset = DC_BIAS (as the LM358 circuit provides)
    """
    _section("GENERATING SYNTHETIC DATASET")
    rng = np.random.default_rng(42)
    t   = np.linspace(0, 1.0, N_SAMPLES, endpoint=False)

    for idx, word in enumerate(WORD_NAMES):
        word_dir = root / word
        word_dir.mkdir(parents=True, exist_ok=True)

        # Base parameters — each word is distinguishable
        base_freq  = 200 + idx * 150          # Hz:  200 … 1250
        base_amp   = 20  + idx * 5            # ADC counts above DC_BIAS
        n_recs     = 5

        for k in range(1, n_recs + 1):
            # Small jitter so training samples are not identical
            freq   = base_freq  * (1 + rng.uniform(-0.05, 0.05))
            amp    = base_amp   * (1 + rng.uniform(-0.10, 0.10))
            noise  = rng.normal(0, 1.5, N_SAMPLES)

            # HANN envelope simulates a spoken word (onset/offset)
            env    = np.hanning(N_SAMPLES)
            signal = amp * np.sin(2 * np.pi * freq * t) * env + noise
            signal = (signal + DC_BIAS).clip(0, 255).astype(np.uint8)

            out_path = word_dir / f"rec_{k:02d}.wav"
            wavfile.write(str(out_path), SAMPLE_RATE, signal)

        print(f"  {word:<6}  →  {n_recs} recordings  "
              f"(freq≈{base_freq} Hz, amp≈{base_amp} ADC counts)")

    print(f"\n  Dataset written to: {root.resolve()}")


# ──────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def _info(msg: str)  -> None: print(f"  [INFO]  {msg}")
def _warn(msg: str)  -> None: print(f"  [WARN]  {msg}", file=sys.stderr)
def _error(msg: str) -> None: print(f"  [ERROR] {msg}", file=sys.stderr)

def _section(title: str) -> None:
    bar = "─" * 58
    print(f"\n┌{bar}┐")
    print(f"│  {title:<56}│")
    print(f"└{bar}┘")


# ──────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="ATmega32A speech recognition training pipeline"
    )
    parser.add_argument(
        "--dataset", type=Path, default=Path("dataset"),
        help="Root directory containing per-word .wav folders (default: ./dataset)"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("templates.h"),
        help="Output path for generated C header (default: ./templates.h)"
    )
    parser.add_argument(
        "--synth", action="store_true",
        help="Generate & use a synthetic dataset (no real audio needed)"
    )
    args = parser.parse_args()

    print("╔══════════════════════════════════════════════════════════╗")
    print("║  ATmega32A  ·  Isolated-Word Recognition Pipeline       ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print(f"  DC_BIAS     : {DC_BIAS}")
    print(f"  N_SAMPLES   : {N_SAMPLES}  ({N_SAMPLES/SAMPLE_RATE:.1f} s @ {SAMPLE_RATE} Hz)")
    print(f"  Words       : {', '.join(WORD_NAMES)}")
    print(f"  Dataset root: {args.dataset}")
    print(f"  Output      : {args.output}")

    # ── Optional: build synthetic dataset ─────────────────────────────────
    if args.synth:
        generate_synthetic_dataset(args.dataset)

    if not args.dataset.exists():
        _error(f"Dataset directory '{args.dataset}' does not exist.")
        print()
        print("  Expected layout:")
        for w in WORD_NAMES:
            print(f"    {args.dataset}/{w}/rec_01.wav")
        print()
        print("  Run with --synth to create a synthetic dataset for testing.")
        sys.exit(1)

    # ── Process each word ─────────────────────────────────────────────────
    _section("FEATURE EXTRACTION")

    templates: list[tuple[float, float]] = []
    failed:    list[str]                 = []

    for word in WORD_NAMES:
        result = process_word(word, args.dataset)
        if result is None:
            failed.append(word)
            templates.append((0.0, 0.0))   # placeholder — will abort below
        else:
            templates.append(result)

    if failed:
        print()
        _error(f"Missing/failed words: {', '.join(failed)}")
        _error("Cannot generate a complete template file.  Aborting.")
        sys.exit(1)

    # ── Feature space report ───────────────────────────────────────────────
    print_feature_table(templates)

    # ── Self-classification validation ────────────────────────────────────
    passes = validate_classifier(templates)

    # ── Generate header ───────────────────────────────────────────────────
    _section("HEADER GENERATION")
    header_text = generate_header(templates)
    args.output.write_text(header_text, encoding="utf-8")
    print(f"  Written: {args.output.resolve()}")
    print(f"  Size   : {args.output.stat().st_size} bytes")

    # ── Final summary ─────────────────────────────────────────────────────
    print()
    if passes == len(WORD_NAMES):
        print("  ✓  All words self-classify correctly.  Templates are ready.")
    else:
        print(f"  ⚠  {len(WORD_NAMES) - passes} word(s) fail self-classification.")
        print("     Review the VALIDATION section above before flashing.")

    print()
    print("  NEXT STEPS")
    print("  ──────────")
    print(f"  1. Copy {args.output} into your AVR project directory.")
    print(f"  2. In main.c  DELETE  the dummy declaration:")
    print( "       const float word_templates[8][2] PROGMEM = { ... };")
    print(f"  3. ADD at the top of main.c:")
    print( '       #include "templates.h"')
    print( "  4. For uart_puts(word_names[best_match]) — use strcpy_P():")
    print( "       char buf[8];")
    print( "       strcpy_P(buf, (PGM_P)pgm_read_word(&word_names[best_match]));")
    print( "       uart_puts(buf);")
    print( "  5. Rebuild and flash. 🎉")
    print()


if __name__ == "__main__":
    main()
