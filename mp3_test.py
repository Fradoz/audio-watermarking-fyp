"""
mp3_test.py - real compression robustness test for the AudioSeal watermark (model_v3).

For every song in the GTZAN *test* split (the same split train_v3.py uses, so the
model has never seen these songs):
  1. embed an Owner ID (a different random ID per song),
  2. encode the watermarked file with a REAL codec (MP3 via libmp3lame, AAC) using ffmpeg,
  3. decode it back to WAV and run the detector on the whole file.
The clean (unwatermarked) song goes through the same codec, to measure false alarms.

Results: results/mp3_test.json, results/mp3_test.csv and a table printed at the end.

Usage (from the project folder, with the 3.11 Python that has torch):
    py -3.11 mp3_test.py                    # all test-set songs, default codecs
    py -3.11 mp3_test.py --max-files 20     # quicker run
    py -3.11 mp3_test.py --ffmpeg "C:\\path\\to\\ffmpeg.exe"
"""
import argparse, csv, glob, json, os, random, shutil, subprocess, sys, tempfile, time

import numpy as np
import soundfile as sf

from model_v3 import load_system

CODECS = {                      # name: ffmpeg output arguments
    'wav (no codec)': None,
    'mp3 320 kbps': ['-c:a', 'libmp3lame', '-b:a', '320k'],
    'mp3 192 kbps': ['-c:a', 'libmp3lame', '-b:a', '192k'],
    'mp3 128 kbps': ['-c:a', 'libmp3lame', '-b:a', '128k'],
    'mp3 64 kbps':  ['-c:a', 'libmp3lame', '-b:a', '64k'],
    'aac 128 kbps': ['-c:a', 'aac', '-b:a', '128k'],
}


def find_ffmpeg(user_path):
    cands = [user_path] if user_path else []
    cands += glob.glob(os.path.join('ffmpeg-*', 'bin', 'ffmpeg.exe'))
    cands += glob.glob(os.path.join('ffmpeg-*', '*', 'bin', 'ffmpeg.exe'))   # zip extracted into its own folder
    cands += glob.glob(os.path.join('ffmpeg-*', 'bin', 'ffmpeg'))
    cands += [shutil.which('ffmpeg')]
    for c in cands:
        if c and os.path.exists(c):
            return c
    sys.exit('ffmpeg not found. Pass --ffmpeg "path\\to\\ffmpeg.exe".')


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-400:])


def codec_roundtrip(ffmpeg, wav_in, args, workdir, tag):
    """WAV -> codec -> WAV (16 kHz mono). Returns path of the decoded WAV."""
    if args is None:
        return wav_in
    ext = '.mp3' if 'libmp3lame' in args else '.m4a'
    enc = os.path.join(workdir, tag + ext)
    dec = os.path.join(workdir, tag + '_dec.wav')
    run([ffmpeg, '-y', '-loglevel', 'error', '-i', wav_in, *args, enc])
    run([ffmpeg, '-y', '-loglevel', 'error', '-i', enc, '-ac', '1', '-ar', '16000', dec])
    return dec


def test_split(data_dir, seed=42):
    """Exactly the split used by train_v3.py (sorted, shuffled with seed 42, 70/15/15)."""
    paths = sorted(glob.glob(os.path.join(data_dir, '*.wav')))
    random.Random(seed).shuffle(paths)
    n_tr, n_va = int(0.70 * len(paths)), int(0.15 * len(paths))
    return paths[n_tr + n_va:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ffmpeg', default=None)
    ap.add_argument('--max-files', type=int, default=0)
    ap.add_argument('--data-dir', default='./data/audio')
    ap.add_argument('--use-all', action='store_true',
                    help='use every WAV in --data-dir instead of recomputing the test split')
    args = ap.parse_args()

    ffmpeg = find_ffmpeg(args.ffmpeg)
    system, cfg, device, meta = load_system()
    if not meta['loaded']:
        sys.exit('No trained model in checkpoints/best_model.pt - run train_v3.py first.')
    files = sorted(glob.glob(os.path.join(args.data_dir, '*.wav'))) if args.use_all else test_split(args.data_dir)
    if args.max_files:
        files = files[:args.max_files]
    print(f'ffmpeg: {ffmpeg}\nmodel: epoch {meta["epoch"]}\ntest songs: {len(files)}\n')

    rng = random.Random(7)
    rows = []
    t0 = time.time()
    with tempfile.TemporaryDirectory() as work:
        for k, path in enumerate(files, 1):
            name = os.path.basename(path)
            owner = rng.randrange(0, 2 ** cfg.NUM_BITS)
            wm_path = os.path.join(work, 'wm.wav')
            clean_path = os.path.join(work, 'clean.wav')
            try:
                wm, orig = system.embed(path, owner, output_path=wm_path)
                sf.write(clean_path, orig.squeeze(0).numpy(), cfg.SAMPLE_RATE)
            except Exception as e:
                print(f'  skipped {name}: {e}')
                continue
            noise = (wm - orig).pow(2).mean().item()
            snr = 10 * np.log10(orig.pow(2).mean().item() / (noise + 1e-12))
            expected = [(owner >> i) & 1 for i in range(cfg.NUM_BITS)]

            for codec, cargs in CODECS.items():
                tag = codec.replace(' ', '_')
                dec_wm = codec_roundtrip(ffmpeg, wm_path, cargs, work, 'wm_' + tag)
                dec_clean = codec_roundtrip(ffmpeg, clean_path, cargs, work, 'clean_' + tag)
                r_wm = system.detect(dec_wm)
                r_clean = system.detect(dec_clean)
                found = bool(r_wm.get('detected'))
                bit_err = sum(a != b for a, b in zip(r_wm.get('pred_bits', []), expected)) if found else None
                rows.append({
                    'file': name, 'codec': codec, 'owner_id': owner, 'snr_db': round(snr, 2),
                    'found': found, 'presence': round(r_wm.get('presence', 0.0), 4),
                    'decoded_id': r_wm.get('owner_id') if found else None,
                    'exact_id': bool(found and r_wm.get('owner_id') == owner),
                    'bit_errors': bit_err,
                    'clean_false_alarm': bool(r_clean.get('detected')),
                    'clean_presence': round(r_clean.get('presence', 0.0), 4),
                })
            if k % 10 == 0 or k == len(files):
                print(f'  {k}/{len(files)} songs done ({(time.time() - t0) / 60:.1f} min)', flush=True)

    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(cfg.RESULTS_DIR, 'mp3_test.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    summary = {}
    print(f'\n{"codec":16s} {"songs":>5s} {"exact ID":>9s} {"detected":>9s} {"mean bit err":>13s} {"false alarm":>12s}')
    for codec in CODECS:
        rs = [r for r in rows if r['codec'] == codec]
        n = len(rs)
        found_errs = [r['bit_errors'] for r in rs if r['found']]
        s = {
            'songs': n,
            'exact_id_rate': sum(r['exact_id'] for r in rs) / n,
            'detection_rate': sum(r['found'] for r in rs) / n,
            'mean_bit_errors_when_found': float(np.mean(found_errs)) if found_errs else None,
            'clean_false_alarm_rate': sum(r['clean_false_alarm'] for r in rs) / n,
        }
        summary[codec] = s
        mbe = f'{s["mean_bit_errors_when_found"]:.2f}' if s['mean_bit_errors_when_found'] is not None else '-'
        print(f'{codec:16s} {n:5d} {100 * s["exact_id_rate"]:8.1f}% {100 * s["detection_rate"]:8.1f}% '
              f'{mbe:>13s} {100 * s["clean_false_alarm_rate"]:11.1f}%')
    mean_snr = float(np.mean([r['snr_db'] for r in rows if r['codec'] == 'wav (no codec)']))
    print(f'\nmean SNR of the watermarked songs: {mean_snr:.2f} dB')
    with open(os.path.join(cfg.RESULTS_DIR, 'mp3_test.json'), 'w') as f:
        json.dump({'model_epoch': meta['epoch'], 'mean_snr_db': mean_snr, 'summary': summary}, f, indent=2)
    print('saved results/mp3_test.json and results/mp3_test.csv')


if __name__ == '__main__':
    main()
