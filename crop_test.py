"""
crop_test.py - does the watermark survive CROPPING (trimming / cutting an excerpt)?

The decoder correlates each 1-second segment with the carriers, so it only works when the
segments start exactly where the encoder's segments started. Cutting even one sample from
the start breaks that alignment. detect() now runs a synchronisation search (find_offset)
before decoding; this script measures the effect with and without it.

For every song in the GTZAN *test* split (same split as train_v3.py / mp3_test.py):
  1. embed a random Owner ID,
  2. crop the watermarked song in several ways (also the clean song, to count false alarms),
  3. run detect(sync=False)  (old behaviour) and detect(sync=True)  (new behaviour).

Results: results/crop_test.json, results/crop_test.csv and a table printed at the end.

Usage (from the project folder):
    py -3.11 crop_test.py                   # all 150 test songs
    py -3.11 crop_test.py --max-files 20    # quicker run
"""
import argparse, csv, json, os, random, sys, tempfile, time

import numpy as np
import soundfile as sf

from model_v3 import load_system, find_ffmpeg
from mp3_test import codec_roundtrip, test_split, CODECS


def make_scenarios(n_samples, sr, rng):
    """name -> (start, end) sample range to keep. Random cuts are drawn once per song."""
    L = sr
    trim = rng.randrange(1, L)                         # 1 .. 15,999 samples (< 1 s)
    out = {
        'no crop':              (0, n_samples),
        'trim start (<1 s)':    (trim, n_samples),
        'trim start and end':   (trim, n_samples - rng.randrange(1, L)),
    }
    for secs in (10, 5, 3):
        if n_samples > secs * sr + 1:
            s = rng.randrange(1, n_samples - secs * sr)
            out[f'{secs} s excerpt'] = (s, s + secs * sr)
    out['trim start + MP3 128 kbps'] = (trim, n_samples)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-files', type=int, default=0)
    ap.add_argument('--data-dir', default='./data/audio')
    args = ap.parse_args()

    system, cfg, device, meta = load_system()
    if not meta['loaded']:
        sys.exit('No trained model in checkpoints/best_model.pt - run train_v3.py first.')
    ffmpeg = find_ffmpeg()
    files = test_split(args.data_dir)
    if args.max_files:
        files = files[:args.max_files]
    print(f'model: epoch {meta["epoch"]} | test songs: {len(files)} | ffmpeg: {ffmpeg}\n')

    rng, rows, t0 = random.Random(11), [], time.time()
    with tempfile.TemporaryDirectory() as work:
        for k, path in enumerate(files, 1):
            name = os.path.basename(path)
            owner = rng.randrange(0, 2 ** cfg.NUM_BITS)
            try:
                wm, orig = system.embed(path, owner)
            except Exception as e:
                print(f'  skipped {name}: {e}')
                continue
            wm, orig = wm.squeeze(0).numpy(), orig.squeeze(0).numpy()
            for scen, (a, b) in make_scenarios(len(wm), cfg.SAMPLE_RATE, rng).items():
                if 'MP3' in scen and ffmpeg is None:
                    continue
                res = {}
                for kind, sig in (('wm', wm), ('clean', orig)):
                    p = os.path.join(work, f'{kind}.wav')
                    sf.write(p, sig[a:b], cfg.SAMPLE_RATE)
                    if 'MP3' in scen:
                        p = codec_roundtrip(ffmpeg, p, CODECS['mp3 128 kbps'], work, kind + '_mp3')
                    for sync in (False, True):
                        res[(kind, sync)] = system.detect(p, sync=sync)
                for sync in (False, True):
                    r_wm, r_cl = res[('wm', sync)], res[('clean', sync)]
                    rows.append({
                        'file': name, 'scenario': scen, 'sync': sync, 'owner_id': owner,
                        'kept_seconds': round((b - a) / cfg.SAMPLE_RATE, 2),
                        'found': bool(r_wm.get('detected')),
                        'exact_id': bool(r_wm.get('detected') and r_wm.get('owner_id') == owner),
                        'presence': round(r_wm.get('presence', 0.0), 4),
                        'clean_false_alarm': bool(r_cl.get('detected')),
                        'clean_presence': round(r_cl.get('presence', 0.0), 4),
                    })
            if k % 10 == 0 or k == len(files):
                print(f'  {k}/{len(files)} songs done ({(time.time() - t0) / 60:.1f} min)', flush=True)

    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(cfg.RESULTS_DIR, 'crop_test.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    summary = {}
    print(f'\n{"scenario":28s} {"songs":>5s} {"exact ID (no sync)":>19s} {"exact ID (sync)":>16s} '
          f'{"false alarm (sync)":>19s} {"min wm pres":>12s} {"max clean pres":>15s}')
    for scen in dict.fromkeys(r['scenario'] for r in rows):
        old = [r for r in rows if r['scenario'] == scen and not r['sync']]
        new = [r for r in rows if r['scenario'] == scen and r['sync']]
        s = {
            'songs': len(new),
            'exact_id_rate_without_sync': sum(r['exact_id'] for r in old) / len(old),
            'exact_id_rate_with_sync': sum(r['exact_id'] for r in new) / len(new),
            'detection_rate_with_sync': sum(r['found'] for r in new) / len(new),
            'false_alarm_rate_without_sync': sum(r['clean_false_alarm'] for r in old) / len(old),
            'false_alarm_rate_with_sync': sum(r['clean_false_alarm'] for r in new) / len(new),
            'min_watermarked_presence_with_sync': min(r['presence'] for r in new),
            'max_clean_presence_with_sync': max(r['clean_presence'] for r in new),
        }
        summary[scen] = s
        print(f'{scen:28s} {s["songs"]:5d} {100 * s["exact_id_rate_without_sync"]:18.1f}% '
              f'{100 * s["exact_id_rate_with_sync"]:15.1f}% {100 * s["false_alarm_rate_with_sync"]:18.1f}% '
              f'{s["min_watermarked_presence_with_sync"]:12.2f} {s["max_clean_presence_with_sync"]:15.2f}')
    with open(os.path.join(cfg.RESULTS_DIR, 'crop_test.json'), 'w') as f:
        json.dump({'model_epoch': meta['epoch'], 'summary': summary}, f, indent=2)
    print('\nsaved results/crop_test.json and results/crop_test.csv')


if __name__ == '__main__':
    main()
