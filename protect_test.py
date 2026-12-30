"""
protect_test.py - compare the original detector (v3) with protected mode (protect.py).

For each song: embed a random Owner ID, apply the attacks, read it back.
Scenarios: no attack, MP3 128/64 kbps, trimmed start, 10/5/3 s excerpts, speed changes,
speed + excerpt, and the key-free block-averaging removal attack. Clean songs are read too,
to count false alarms.

Usage (from the project folder):
    python protect_test.py --split val --max-files 20 --modes v3 p2 p4
    python protect_test.py --split test --modes v3 p4          # final check on test songs
"""
import argparse, csv, json, math, os, random, tempfile, time
from concurrent.futures import ProcessPoolExecutor

import soundfile as sf
import torch

from model_v3 import load_system, load_key, find_ffmpeg
from protect import ProtectedSystem
from mp3_test import codec_roundtrip, test_split, CODECS
from false_alarm_test import val_split
import speed_test as st

systems = {}
cfg = ffmpeg = None


def init_worker(modes):
    global cfg, ffmpeg
    torch.set_num_threads(2)
    key = load_key()
    base, cfg, _, _ = load_system(key=key)
    for m in modes:
        systems[m] = base if m == 'v3' else ProtectedSystem(base, key, int(m[1:]))
        if os.environ.get('PROTECT_CALIBRATE') and m != 'v3':
            systems[m].MIN_ID_SECS, systems[m].PILOT_MAX_ERRORS, systems[m].MIN_MARGIN_Z = 0.0, 99, -1e9
    ffmpeg = find_ffmpeg()
    st.cfg, st.ffmpeg = cfg, ffmpeg


def run_song(job):
    path, seed, modes = job
    SR = cfg.SAMPLE_RATE
    rows = []
    for mode in modes:
        sysm = systems[mode]
        rng = random.Random(seed)
        top = 2 ** cfg.NUM_BITS - 1 if mode == 'v3' else sysm.max_owner_id
        owner = rng.randrange(0, top + 1)
        wm, orig = sysm.embed(path, owner)
        snr = 10 * math.log10(orig.pow(2).mean().item() / ((wm - orig).pow(2).mean().item() + 1e-12))
        with tempfile.TemporaryDirectory() as work:
            def save(t, name):
                p = os.path.join(work, name); sf.write(p, t.squeeze(0).numpy(), SR); return p

            def excerpt(p, secs, name):
                data, _ = sf.read(p, dtype='float32')
                a = rng.randrange(0, max(1, len(data) - secs * SR))
                q = os.path.join(work, name); sf.write(q, data[a:a + secs * SR], SR); return q

            def record(scen, f, clean=None):
                t0 = time.time(); r = sysm.detect(f); sec = time.time() - t0
                c = sysm.detect(clean) if clean else None
                rows.append({'file': os.path.basename(path), 'mode': mode, 'scenario': scen, 'owner': owner,
                             'snr_db': round(snr, 2), 'detected': bool(r.get('detected')),
                             'exact_id': r.get('owner_id') == owner,
                             'wrong_id': r.get('owner_id') is not None and r.get('owner_id') != owner,
                             'no_id': bool(r.get('detected')) and r.get('owner_id') is None,
                             'clean_false_alarm': (bool(c.get('detected')) if c else None),
                             'presence': r.get('presence'), 'margin_z': r.get('index_margin_z'), 'pilot_errors': r.get('pilot_errors'),
                             'raw_id_ok': r.get('raw_owner_id') == owner if 'raw_owner_id' in r else None,
                             'clean_margin_z': (c.get('index_margin_z') if c else None),
                             'clean_detected': (bool(c.get('detected')) if c else None),
                             'seconds': round(sec, 2)})

            w, c = save(wm, 'w.wav'), save(orig, 'c.wav')
            record('no attack', w, c)
            for name in ('mp3 128 kbps', 'mp3 64 kbps'):
                record(name, codec_roundtrip(ffmpeg, w, CODECS[name], work, 'mw'),
                       codec_roundtrip(ffmpeg, c, CODECS[name], work, 'mc'))
            data, _ = sf.read(w, dtype='float32'); cut = rng.randrange(1, SR)
            record('trim start', save(torch.tensor(data[cut:]).unsqueeze(0), 't.wav'))
            for secs in (10, 5, 3):
                record(f'{secs} s excerpt', excerpt(w, secs, 'e.wav'), excerpt(c, secs, 'ec.wav'))
            for pct in (1, 5, 10):
                s = round(SR * (1 + rng.choice((-1, 1)) * pct / 100)) / SR
                record(f'speed {pct}%', st.filter_audio(w, os.path.join(work, 'sw.wav'), st.speed_chain(s)),
                       st.filter_audio(c, os.path.join(work, 'sc.wav'), st.speed_chain(s)))
            s = round(SR * (1 + rng.choice((-1, 1)) * 0.02)) / SR
            a = st.filter_audio(w, os.path.join(work, 'cw.wav'), st.speed_chain(s))
            record('speed 2% + 10 s excerpt', excerpt(a, 10, 'ce.wav'))
            for strength in (0.5, 1.0, 2.0):
                record(f'averaging x{strength:g}', save(st.average_out(wm, strength), 'avg.wav'))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=('val', 'test'), default='val')
    ap.add_argument('--max-files', type=int, default=20)
    ap.add_argument('--modes', nargs='+', default=['v3', 'p2', 'p4'])
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--data-dir', default='./data/audio')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    files = (val_split(args.data_dir) if args.split == 'val' else test_split(args.data_dir))
    files = files[:args.max_files] if args.max_files else files
    jobs = [(p, 1000 + i, args.modes) for i, p in enumerate(files)]
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(args.modes,)) as ex:
        for i, r in enumerate(ex.map(run_song, jobs), 1):
            rows += r
            print(f'{i}/{len(jobs)} songs  {time.time() - t0:.0f} s', flush=True)
    out = args.out or f'results/protect_test_{args.split}'
    with open(out + '.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    summary = {}
    for r in rows:
        s = summary.setdefault(r['mode'], {}).setdefault(r['scenario'], {'n': 0, 'exact': 0, 'wrong': 0, 'no_id': 0,
                                                                         'missed': 0, 'fa': 0, 'fa_n': 0, 'snr': 0.0})
        s['n'] += 1; s['exact'] += r['exact_id']; s['wrong'] += r['wrong_id']; s['no_id'] += r['no_id']
        s['missed'] += not r['detected']; s['snr'] += r['snr_db']
        if r['clean_false_alarm'] is not None:
            s['fa_n'] += 1; s['fa'] += r['clean_false_alarm']
    for m in summary.values():
        for s in m.values():
            s['snr'] = round(s['snr'] / s['n'], 2)
    json.dump(summary, open(out + '.json', 'w'), indent=1)
    scen = list(dict.fromkeys(r['scenario'] for r in rows))
    print(f"\n{'scenario':26}" + ''.join(f'{m:>22}' for m in args.modes))
    print(' ' * 26 + ''.join(f'{"exact/wrong/noID/miss":>22}' for _ in args.modes))
    for sc in scen:
        line = f'{sc:26}'
        for m in args.modes:
            s = summary[m][sc]
            line += f"{s['exact']:>7}/{s['wrong']}/{s['no_id']}/{s['missed']}" + ' ' * 6
        print(line)
    for m in args.modes:
        fa = sum(s['fa'] for s in summary[m].values()); fn = sum(s['fa_n'] for s in summary[m].values())
        print(f'{m}: false alarms {fa}/{fn}, mean SNR {summary[m]["no attack"]["snr"]} dB')


if __name__ == '__main__':
    main()
