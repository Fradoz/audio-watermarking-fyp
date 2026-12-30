"""
false_alarm_test.py - does the full detector (sync search + speed search) report a watermark in CLEAN music?

The cropping and codec tests were run before the speed search was added, and their thresholds were set on
test songs. This script checks the final detector on the GTZAN *validation* split instead:
every clean song is read as a full 30 s clip, as 10 s, 5 s and 3 s excerpts, and after a +-5% speed change.
For each file it records whether a watermark was reported and the two search scores, so the margin to the
thresholds (sync peak_z 9, speed peak_z 12) can be reported.

Results: results/false_alarm_test.json and results/false_alarm_test.csv

Usage (from the project folder):
    py -3.11 false_alarm_test.py
"""
import argparse, csv, glob, json, os, random, subprocess, tempfile, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf
import torch

from model_v3 import load_system, find_ffmpeg, undo_speed

system = cfg = ffmpeg = None


def val_split(data_dir, seed=42):
    """The validation split used by train_v3.py (sorted, shuffled with seed 42, 70/15/15)."""
    paths = sorted(glob.glob(os.path.join(data_dir, '*.wav')))
    random.Random(seed).shuffle(paths)
    n_tr, n_va = int(0.70 * len(paths)), int(0.15 * len(paths))
    return paths[n_tr:n_tr + n_va]


def init_worker():
    global system, cfg, ffmpeg
    torch.set_num_threads(2)
    system, cfg, _, _ = load_system()
    ffmpeg = find_ffmpeg()


def read_with_scores(path):
    """Same decision as AudioWatermarkSystem.detect, but also returns the sync and speed scores."""
    wav = system._load_wav(path)
    res = system._read(wav, 0.5, True)
    out = {'found': bool(res.get('detected')), 'presence': res.get('presence'),
           'sync_peak_z': res.get('sync_peak_z'), 'speed_peak_z': None, 'speed_used': None}
    if out['found']:
        return out
    speed, z = system.find_speed(wav)
    out['speed_peak_z'] = z
    if speed is not None:
        fixed = system._read(undo_speed(wav, speed), 0.5, True)
        if fixed.get('detected'):
            out.update(found=True, presence=fixed.get('presence'), speed_used=speed)
    return out


def run_song(job):
    k, path, seed = job
    rng = random.Random(seed)
    SR = cfg.SAMPLE_RATE
    wav = system._load_wav(path).squeeze(0).numpy()
    rows = []
    with tempfile.TemporaryDirectory() as work:
        def save(data, name):
            p = os.path.join(work, name)
            sf.write(p, data, SR)
            return p

        cases = [('full song', save(wav, 'full.wav'))]
        for secs in (10, 5, 3):
            a = rng.randrange(0, max(1, len(wav) - secs * SR))
            cases.append((f'{secs} s excerpt', save(wav[a:a + secs * SR], f'e{secs}.wav')))
        s = 1 + rng.choice((-1, 1)) * 0.05
        dst = os.path.join(work, 'speed.wav')
        subprocess.run([ffmpeg, '-y', '-loglevel', 'error', '-i', cases[0][1], '-af',
                        f'asetrate={int(round(SR * s))},aresample={SR}', '-ac', '1', '-ar', str(SR), dst], check=True)
        cases.append(('speed changed by 5%', dst))
        for scen, p in cases:
            t0 = time.time()
            r = read_with_scores(p)
            rows.append({'file': os.path.basename(path), 'scenario': scen, **r, 'seconds': round(time.time() - t0, 2)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-files', type=int, default=0)
    ap.add_argument('--data-dir', default='./data/audio')
    ap.add_argument('--workers', type=int, default=2)
    args = ap.parse_args()

    _, conf, _, meta = load_system()
    files = val_split(args.data_dir)
    if args.max_files:
        files = files[:args.max_files]
    print(f'model: epoch {meta["epoch"]} | key id: {meta["key_id"]} | clean validation songs: {len(files)}\n', flush=True)

    rows, t0 = [], time.time()
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
        for k, r in enumerate(pool.map(run_song, [(k, p, 2000 + k) for k, p in enumerate(files)]), 1):
            rows += r
            if k % 10 == 0 or k == len(files):
                print(f'  {k}/{len(files)} songs done ({(time.time() - t0) / 60:.1f} min)', flush=True)

    os.makedirs(conf.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(conf.RESULTS_DIR, 'false_alarm_test.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    def mx(v):
        v = [x for x in v if x is not None]
        return round(float(np.max(v)), 2) if v else None

    summary = {}
    for scen in dict.fromkeys(r['scenario'] for r in rows):
        rs = [r for r in rows if r['scenario'] == scen]
        summary[scen] = {
            'songs': len(rs),
            'false_alarms': sum(r['found'] for r in rs),
            'max_presence': mx([r['presence'] for r in rs]),
            'max_sync_peak_z': mx([r['sync_peak_z'] for r in rs]),
            'max_speed_peak_z': mx([r['speed_peak_z'] for r in rs]),
            'mean_seconds': round(float(np.mean([r['seconds'] for r in rs])), 2),
        }
        print(scen, summary[scen])
    with open(os.path.join(conf.RESULTS_DIR, 'false_alarm_test.json'), 'w') as f:
        json.dump({'model_epoch': meta['epoch'], 'key_id': meta['key_id'], 'split': 'validation',
                   'summary': summary}, f, indent=2)
    print('\nsaved results/false_alarm_test.json and results/false_alarm_test.csv')


if __name__ == '__main__':
    main()
