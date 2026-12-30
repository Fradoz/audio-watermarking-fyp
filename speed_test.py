"""
speed_test.py - does the watermark survive speed changes, and where does the speed search stop?

For every song in the GTZAN *test* split (same split as train_v3.py / mp3_test.py):
  1. embed a random Owner ID,
  2. change the speed with a REAL tool (FFmpeg asetrate: speed and pitch change together),
     alone and combined with an excerpt or MP3, with a random direction per song,
  3. try tempo-only and pitch-only changes, which the speed search is not expected to undo,
  4. try removing the watermark WITHOUT the key by averaging the repeating 1-second blocks,
  5. process the clean song the same way, to count false alarms.
Every file is read with the speed search on and off.

Results: results/speed_test.json, results/speed_test.csv and a table printed at the end.

Usage (from the project folder):
    py -3.11 speed_test.py                  # all 150 test songs
    py -3.11 speed_test.py --max-files 20   # quicker run
"""
import argparse, csv, json, math, os, random, subprocess, tempfile, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from model_v3 import load_system, find_ffmpeg
from mp3_test import codec_roundtrip, test_split, CODECS

SPEEDS = (0.05, 0.1, 0.5, 1, 2, 5, 10, 14)        # percent
system = cfg = ffmpeg = None


def init_worker():
    global system, cfg, ffmpeg
    torch.set_num_threads(2)
    system, cfg, _, _ = load_system()
    ffmpeg = find_ffmpeg()


def filter_audio(src, dst, chain):
    subprocess.run([ffmpeg, '-y', '-loglevel', 'error', '-i', src, '-af', chain,
                    '-ac', '1', '-ar', str(cfg.SAMPLE_RATE), dst], check=True)
    return dst


def speed_chain(speed):
    return f'asetrate={int(round(cfg.SAMPLE_RATE * speed))},aresample={cfg.SAMPLE_RATE}'


def average_out(wav, strength):
    """Removal attempt that needs no key: the watermark repeats every second, so the mean of
    all 1-second blocks (in the carrier band, divided by loudness) estimates it. Subtract it."""
    L = cfg.SEGMENT_LEN
    x = wav.squeeze()
    n = x.shape[-1] // L
    f = torch.fft.rfftfreq(x.shape[-1], 1.0 / cfg.SAMPLE_RATE)
    band = torch.fft.irfft(torch.fft.rfft(x) * ((f >= 150) & (f <= 3800)), n=x.shape[-1])
    env = torch.sqrt(F.avg_pool1d(x.pow(2)[None, None], 1025, stride=1, padding=512,
                                  count_include_pad=False).squeeze() + 1e-5)
    template = (band / env)[:n * L].reshape(n, L).mean(0)
    y = x.clone()
    y[:n * L] -= strength * template.repeat(n) * env[:n * L]
    return y.clamp(-1.0, 1.0).unsqueeze(0)


def run_song(job):
    k, path, seed = job
    rng = random.Random(seed)
    SR, L = cfg.SAMPLE_RATE, cfg.SEGMENT_LEN
    owner = rng.randrange(0, 2 ** cfg.NUM_BITS)
    wm, orig = system.embed(path, owner)
    rows = []
    with tempfile.TemporaryDirectory() as work:
        def save(t, name):
            p = os.path.join(work, name)
            sf.write(p, t.squeeze(0).numpy(), SR)
            return p

        def excerpt(p, secs, name):
            data, _ = sf.read(p, dtype='float32')
            a = rng.randrange(0, max(1, len(data) - secs * SR))
            q = os.path.join(work, name)
            sf.write(q, data[a:a + secs * SR], SR)
            return q

        def record(scenario, group, wm_file, clean_file=None, speed=None, attack_snr=None):
            t0 = time.time()
            on = system.detect(wm_file)
            sec = time.time() - t0
            off = system.detect(wm_file, speed_search=False)
            found_speed = on.get('speed')
            clean = system.detect(clean_file) if clean_file else None
            rows.append({
                'file': os.path.basename(path), 'scenario': scenario, 'group': group, 'owner_id': owner,
                'speed': speed, 'found_speed': found_speed,
                'speed_error_pct': round(abs(found_speed / speed - 1) * 100, 5) if found_speed and speed else None,
                'found': bool(on.get('detected')), 'exact_id': bool(on.get('owner_id') == owner),
                'wrong_id': bool(on.get('detected') and on.get('owner_id') != owner),
                'found_no_search': bool(off.get('detected')), 'exact_id_no_search': bool(off.get('owner_id') == owner),
                'clean_false_alarm': bool(clean.get('detected')) if clean else None,
                'clean_tested': clean is not None, 'attack_snr_db': attack_snr, 'seconds': round(sec, 2),
            })

        wm_p, clean_p = save(wm, 'wm.wav'), save(orig, 'clean.wav')
        for pct in SPEEDS:
            s = 1 + rng.choice((-1, 1)) * pct / 100
            s = round(SR * s) / SR
            a, b = os.path.join(work, 's_w.wav'), os.path.join(work, 's_c.wav')
            record(f'speed {pct:g}%', 'speed', filter_audio(wm_p, a, speed_chain(s)),
                   filter_audio(clean_p, b, speed_chain(s)), speed=s)

        s = round(SR * (1 + rng.choice((-1, 1)) * 0.02)) / SR
        a = filter_audio(wm_p, os.path.join(work, 'c_w.wav'), speed_chain(s))
        b = filter_audio(clean_p, os.path.join(work, 'c_c.wav'), speed_chain(s))
        for secs in (10, 5):
            record(f'speed 2% + {secs} s excerpt', 'combined', excerpt(a, secs, 'e_w.wav'),
                   excerpt(b, secs, 'e_c.wav'), speed=s)
        record('speed 2% + MP3 128 kbps', 'combined',
               codec_roundtrip(ffmpeg, a, CODECS['mp3 128 kbps'], work, 'm_w'),
               codec_roundtrip(ffmpeg, b, CODECS['mp3 128 kbps'], work, 'm_c'), speed=s)

        record('tempo only +2%', 'limit', filter_audio(wm_p, os.path.join(work, 't.wav'), 'atempo=1.02'))
        p = 2 ** (1 / 12)
        record('pitch only +1 semitone', 'limit',
               filter_audio(wm_p, os.path.join(work, 'p.wav'), f'{speed_chain(p)},atempo={1 / p:.6f}'))

        for strength in (0.5, 1.0, 2.0):
            y = average_out(wm, strength)
            snr = 10 * math.log10(wm.pow(2).mean().item() / ((y - wm).pow(2).mean().item() + 1e-12))
            record(f'averaging attack x{strength:g}', 'attack', save(y, 'avg.wav'), attack_snr=round(snr, 1))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-files', type=int, default=0)
    ap.add_argument('--data-dir', default='./data/audio')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    _, conf, _, meta = load_system()
    files = test_split(args.data_dir)
    if args.max_files:
        files = files[:args.max_files]
    print(f'model: epoch {meta["epoch"]} | key id: {meta["key_id"]} | test songs: {len(files)}\n')

    rows, t0 = [], time.time()
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
        jobs = [(k, p, 1000 + k) for k, p in enumerate(files)]
        for k, r in enumerate(pool.map(run_song, jobs), 1):
            rows += r
            if k % 10 == 0 or k == len(files):
                print(f'  {k}/{len(files)} songs done ({(time.time() - t0) / 60:.1f} min)', flush=True)

    os.makedirs(conf.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(conf.RESULTS_DIR, 'speed_test.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    summary = {}
    print(f'\n{"scenario":28s} {"songs":>5s} {"exact, no search":>17s} {"exact, search":>14s} {"wrong ID":>9s} '
          f'{"false alarm":>12s} {"sec":>5s}')
    for scen in dict.fromkeys(r['scenario'] for r in rows):
        rs = [r for r in rows if r['scenario'] == scen]
        n = len(rs)
        tested = [r for r in rs if r['clean_tested']]
        errs = [r['speed_error_pct'] for r in rs if r['speed_error_pct'] is not None]
        snrs = [r['attack_snr_db'] for r in rs if r['attack_snr_db'] is not None]
        s = {
            'songs': n,
            'exact_id_rate_without_search': sum(r['exact_id_no_search'] for r in rs) / n,
            'exact_id_rate': sum(r['exact_id'] for r in rs) / n,
            'detection_rate': sum(r['found'] for r in rs) / n,
            'wrong_id_rate': sum(r['wrong_id'] for r in rs) / n,
            'false_alarm_rate': sum(r['clean_false_alarm'] for r in tested) / len(tested) if tested else None,
            'mean_seconds': float(np.mean([r['seconds'] for r in rs])),
            'median_speed_error_pct': float(np.median(errs)) if errs else None,
            'mean_attack_snr_db': float(np.mean(snrs)) if snrs else None,
        }
        summary[scen] = s
        fa = f'{100 * s["false_alarm_rate"]:.1f}%' if s['false_alarm_rate'] is not None else '-'
        print(f'{scen:28s} {n:5d} {100 * s["exact_id_rate_without_search"]:16.1f}% {100 * s["exact_id_rate"]:13.1f}% '
              f'{100 * s["wrong_id_rate"]:8.1f}% {fa:>12s} {s["mean_seconds"]:5.1f}')
    with open(os.path.join(conf.RESULTS_DIR, 'speed_test.json'), 'w') as f:
        json.dump({'model_epoch': meta['epoch'], 'key_id': meta['key_id'], 'summary': summary}, f, indent=2)
    print('\nsaved results/speed_test.json and results/speed_test.csv')


if __name__ == '__main__':
    main()
