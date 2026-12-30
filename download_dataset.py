"""
Dataset download helper for AudioSeal FYP.

Run this script ONCE before training to download a real music dataset.
Choose ONE option below by setting DATASET below.

Supported:
  "gtzan"  — 1,000 music clips × 30s, 10 genres (1.2 GB)
             Sturm 2013, standard ML music benchmark
  "fma"    — 8,000 music tracks, diverse genres (~8 GB)
             Defferrard et al. 2017 (ISMIR), arXiv:1612.01840
             Used in WavMark (Chen et al. 2023) paper

Usage:
    python download_dataset.py
"""

import os
import shutil
import urllib.request
import zipfile

# ── Choose your dataset ───────────────────────────────────────────────────────
DATASET = "gtzan"   # "gtzan" or "fma"
OUTPUT_DIR = "./data/audio"
# ─────────────────────────────────────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)


def download_gtzan():
    """
    GTZAN Music Genre Dataset
    Source: https://marsyas.info/downloads/data_sets.html
    Alternatively available on Kaggle: kaggle datasets download -d andradaolteanu/gtzan-dataset-music-genre-classification
    1,000 clips × 30s × 10 genres = 1,000 WAV files at 22,050 Hz
    """
    print("=" * 60)
    print("GTZAN Dataset Setup")
    print("=" * 60)
    print("\nGTZAN is freely available from two sources:")
    print()
    print("Option A — Kaggle (easiest):")
    print("  1. Install kaggle CLI:  pip install kaggle")
    print("  2. Set up API key from https://www.kaggle.com/settings")
    print("  3. Run:")
    print("     kaggle datasets download andradaolteanu/gtzan-dataset-music-genre-classification")
    print("     unzip gtzan-dataset-music-genre-classification.zip -d ./data/gtzan")
    print("  4. Copy WAV files to ./data/audio/")
    print()
    print("Option B — Direct (marsyas.info):")
    print("  Download from: http://opihi.cs.uvic.ca/sound/genres.tar.gz")
    print("  Then: tar -xzf genres.tar.gz && mv genres ./data/gtzan")
    print()
    print("After downloading, run: python download_dataset.py --convert-gtzan")
    print("to copy all WAV files into ./data/audio/ for training.")


def download_fma():
    """
    FMA Small Dataset
    Defferrard et al. 2017, arXiv:1612.01840
    8,000 tracks × 30s, diverse genres
    Download from: https://github.com/mdeff/fma
    """
    print("=" * 60)
    print("FMA Small Dataset Setup")
    print("=" * 60)
    print("\nFMA (Free Music Archive) is the dataset used in WavMark (Chen 2023).")
    print()
    print("Download steps:")
    print("  1. Visit: https://github.com/mdeff/fma#data")
    print("  2. Download fma_small.zip (~8 GB)")
    print("     Direct link: https://os.unil.cloud.switch.ch/fma/fma_small.zip")
    print("  3. Unzip: unzip fma_small.zip -d ./data/fma_small")
    print("  4. Run: python download_dataset.py --convert-fma")
    print("     to copy the MP3 files and convert to WAV for training.")
    print()
    print("Citation:")
    print("  Defferrard M., Benzi K., Vandergheynst P., Bresson X.")
    print("  FMA: A Dataset for Music Analysis.")
    print("  18th ISMIR, 2017. arXiv:1612.01840")


def convert_gtzan(gtzan_root="./data/gtzan/genres"):
    """Copy all WAV files from GTZAN genre folders into OUTPUT_DIR."""
    import glob
    copied = 0
    for wav_path in glob.glob(os.path.join(gtzan_root, "**", "*.wav"), recursive=True):
        genre = os.path.basename(os.path.dirname(wav_path))
        fname = f"gtzan_{genre}_{os.path.basename(wav_path)}"
        dest  = os.path.join(OUTPUT_DIR, fname)
        shutil.copy2(wav_path, dest)
        copied += 1
    print(f"✅ Copied {copied} WAV files → {OUTPUT_DIR}")


def convert_fma(fma_root="./data/fma_small"):
    """Convert FMA MP3 files to WAV and copy to OUTPUT_DIR."""
    try:
        import librosa
        import soundfile as sf
    except ImportError:
        print("Install librosa and soundfile:  pip install librosa soundfile")
        return
    import glob
    converted = 0
    for mp3_path in glob.glob(os.path.join(fma_root, "**", "*.mp3"), recursive=True):
        fname = os.path.splitext(os.path.basename(mp3_path))[0]
        dest  = os.path.join(OUTPUT_DIR, f"fma_{fname}.wav")
        try:
            y, sr = librosa.load(mp3_path, sr=16000, mono=True)
            sf.write(dest, y, sr)
            converted += 1
            if converted % 100 == 0:
                print(f"  Converted {converted} files...")
        except Exception as e:
            print(f"  Skipped {mp3_path}: {e}")
    print(f"✅ Converted {converted} FMA tracks → {OUTPUT_DIR}")


if __name__ == "__main__":
    import sys
    if "--convert-gtzan" in sys.argv:
        convert_gtzan()
    elif "--convert-fma" in sys.argv:
        convert_fma()
    elif DATASET == "gtzan":
        download_gtzan()
    elif DATASET == "fma":
        download_fma()
    else:
        print(f"Unknown DATASET value: {DATASET}. Set to 'gtzan' or 'fma'.")
