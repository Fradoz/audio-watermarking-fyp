"""
baseline_test.py - classical spread-spectrum baseline for the evaluation plan (Section 3.6).

The baseline uses the SAME keyed carriers as the final system but none of the learned parts:
  * embedding: every bit adds +/- its carrier at a FIXED strength to every one-second segment,
    scaled per song so that the SNR equals the final model's mean SNR (28.7 dB), so the two
    systems are compared at the same distortion;
  * detection: plain correlation with the 16 carriers, averaged over the segments, sign decision.
    No learned filter, no presence score, no synchronisation search, no speed search.
Same 150 GTZAN test songs and the same ffmpeg codecs as mp3_test.py.
Results: results/baseline_test.json and results/baseline_test.csv
"""
import csv, glob, json, os, random, subprocess, sys, tempfile
import numpy as np, soundfile as sf, torch
from model_v3 import Config, make_carriers, load_key
from mp3_test import find_ffmpeg, test_split

SNR_DB = 28.7
CASES = {
    'wav (no codec)': None,
    'mp3 128 kbps': ['-c:a', 'libmp3lame', '-b:a', '128k'],
    'mp3 64 kbps': ['-c:a', 'libmp3lame', '-b:a', '64k'],
    'aac 128 kbps': ['-c:a', 'aac', '-b:a', '128k'],
    '10 s excerpt (random start, wav)': 'crop10',
}

def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode: raise RuntimeError(r.stderr[-300:])

def read_mono(path, sr):
    x, s = sf.read(path, dtype='float32')
    if x.ndim > 1: x = x.mean(1)
    if s != sr:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(sr, s); x = resample_poly(x, sr // g, s // g).astype('float32')
    return x

def decode(x, C):
    L = C.shape[1]; n = len(x) // L
    if n == 0: return None
    seg = x[:n * L].reshape(n, L)
    score = (seg @ C.T) / (C ** 2).sum(1)          # n x 16 correlation per segment
    return score.mean(0) > 0

def main():
    cfg = Config(); sr = cfg.SAMPLE_RATE; L = cfg.SEGMENT_LEN
    C = make_carriers(cfg.NUM_BITS, L, sr, key=load_key()).numpy().astype(np.float64)
    ff = find_ffmpeg(None)
    files = test_split('./data/audio')
    rng = random.Random(7); rows = []
    with tempfile.TemporaryDirectory() as w:
        for k, p in enumerate(files, 1):
            x = read_mono(p, sr).astype(np.float64)
            x = x[:(len(x) // L) * L]
            owner = rng.randrange(0, 2 ** cfg.NUM_BITS)
            bits = np.array([(owner >> i) & 1 for i in range(cfg.NUM_BITS)])
            wm = (2 * bits - 1) @ C                      # 16 -> L, same pattern every second
            wm = np.tile(wm, len(x) // L)
            a = np.sqrt((x ** 2).mean() / (10 ** (SNR_DB / 10)) / (wm ** 2).mean())
            y = (x + a * wm).astype(np.float32)
            src = os.path.join(w, 'wm.wav'); sf.write(src, y, sr)
            for name, args in CASES.items():
                if args is None: z = y
                elif args == 'crop10':
                    s0 = rng.randrange(0, len(y) - 10 * sr); z = y[s0:s0 + 10 * sr]
                else:
                    enc = os.path.join(w, 'e' + ('.mp3' if 'libmp3lame' in args else '.m4a')); dec = os.path.join(w, 'd.wav')
                    run([ff, '-y', '-loglevel', 'error', '-i', src, *args, enc])
                    run([ff, '-y', '-loglevel', 'error', '-i', enc, '-ac', '1', '-ar', str(sr), dec])
                    z = read_mono(dec, sr)
                    if len(z) > len(y): z = z[:len(y)]
                pred = decode(z.astype(np.float64), C)
                err = int((pred != bits.astype(bool)).sum()) if pred is not None else 16
                rows.append({'file': os.path.basename(p), 'case': name, 'bit_errors': err, 'exact': err == 0})
            if k % 25 == 0: print(k, '/', len(files), flush=True)
    os.makedirs('results', exist_ok=True)
    with open('results/baseline_test.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    summ = {}
    for name in CASES:
        rs = [r for r in rows if r['case'] == name]
        summ[name] = {'songs': len(rs), 'exact_id': sum(r['exact'] for r in rs),
                      'mean_bit_error_rate': round(float(np.mean([r['bit_errors'] for r in rs])) / cfg.NUM_BITS, 4)}
        print(f"{name:36s} exact {summ[name]['exact_id']:3d}/{len(rs)}  BER {summ[name]['mean_bit_error_rate']:.4f}")
    json.dump(summ, open('results/baseline_test.json', 'w'), indent=2)

if __name__ == '__main__':
    main()
