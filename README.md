# Machine Learning-Based Audio Watermarking for Digital Copyright Protection

Final Year Project 2 (FYP2), UniKL MIIT, BIT (Hons) Computer System Security

- **Student:** Muhamad Firdaus Bin Mohd Azam (52215224395)
- **Supervisor:** Dr. Delina Beh Mei Yin

This project hides an invisible **Owner ID** (16 bits) inside music so the owner can prove
the song is theirs later, even after MP3/AAC compression or cropping. It uses a small
encoder/decoder neural network plus a secret-key carrier pattern, and a Streamlit dashboard
to try everything.

## IMPORTANT: the secret key is NOT in this repository

The watermark is tied to a private key file called `audioseal.key`. It is **deliberately not
uploaded**, because anyone holding it can read and write valid watermarks.

- If `audioseal.key` is missing, the app creates a **new** random key the first time it runs
  (`load_key()` in `model_v3.py`). The app works normally with the new key.
- Audio watermarked with the author's original key will **not** be detected with a new key.
  This is by design (it is the "wrong key finds nothing" result in the report). To check the
  original files, ask the author for the demo key at the presentation.
- You can also give the key through the environment variable `AUDIOSEAL_KEY`.

## Requirements

Python 3.11 and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

FFmpeg is only needed for MP3/AAC export and for the MP3 tests. Install it and add it to PATH.

## Run the dashboard

```
python -m streamlit run app_v3.py --server.port 8501
```

Then open http://localhost:8501. Pages: Home, Embed Watermark, Detect / Verify, Training
Metrics, Robustness Test, Spectrogram Analysis. There is also a Protected mode switch.

Quick try: **Embed Watermark** -> upload a song -> type an Owner ID (or pick a logo) ->
Embed -> download. Then **Detect / Verify** -> upload the downloaded file -> the Owner ID
is read back.

## Main files

| File | What it is |
|------|------------|
| `app_v3.py` | Streamlit dashboard (final version) |
| `model_v3.py` | Encoder, decoder, secret-key carriers, embed and detect functions |
| `train_v3.py` | Training script |
| `protect.py` | Protected mode (per-second scrambling of a 12-bit ID) |
| `checkpoints/best_model.pt` | Trained weights (epoch 12) |
| `mp3_test.py`, `crop_test.py`, `false_alarm_test.py`, `key_test.py`, `speed_test.py`, `protect_test.py`, `baseline_test.py` | Test scripts behind the report results |
| `results/` | Result figures and JSON from the tests |
| `app.py`, `model.py`, `model_v2.py`, `train_v2.py` | Earlier versions, kept for the project history |

## Training data

GTZAN music genre dataset (not included, it is about 1.3 GB). Run `python download_dataset.py`
or download it from Kaggle yourself and place it in `data/`.

## Results (150 unseen GTZAN test songs)

- Average SNR about 28.7 dB (the watermark is quiet)
- Exact Owner ID after MP3 320/192/128/64 kbps and AAC 128: 150/150
- False alarms on 150 clean songs: 0
- Crops with sync search: 100% (no crop, trim, 10 s), 99.3% (5 s), 93.3% (3 s)
- Right key 150/150, wrong key 0 found

## Limitations

- Time-stretch and pitch-shift are **not** survived (BER about 0.49).
- Protected mode cannot read a very short excerpt (3 s excerpt: 0/30 readable).
- The visible spectrogram picture is only a visible signature. It can be filtered out and is
  not part of the protection.
- Tested on GTZAN (30 s music clips) only. Larger tests and legal review would be needed
  before real commercial use.
