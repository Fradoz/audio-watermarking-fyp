"""
key_test.py - what does the secret key protect against, and what does it not?

For every song in the GTZAN *test* split (same split as train_v3.py / mp3_test.py):
  1. embed a random Owner ID with the owner's key,
  2. read it with the right key and with a wrong key (also the clean song, for false alarms),
  3. let an attacker without the key re-embed their own ID 1, 2 and 3 times with their own key,
     and check which ID the owner's key reads afterwards,
  4. repeat the overwrite with the old public carriers (what the fixed seed allowed),
  5. change the speed of the whole file slightly (the key is not expected to help here).

Results: results/key_test.json and a table printed at the end.

Usage (from the project folder):
    py -3.11 key_test.py                    # all 150 test songs
    py -3.11 key_test.py --max-files 20     # quicker run
"""
import argparse, json, os, random, sys, tempfile, time

import soundfile as sf
import torch
import torch.nn.functional as F

from model_v3 import load_system, make_carriers
from mp3_test import test_split

ATTACKER_KEY = b'key-test-attacker'
SPEEDS = (0.0005, 0.001, 0.01)


def speed_change(wav, amount):
    """Play the whole file (1 + amount) times faster by resampling it."""
    n = int(wav.shape[-1] / (1 + amount))
    return F.interpolate(wav.unsqueeze(0), size=n, mode='linear', align_corners=False).squeeze(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-files', type=int, default=0)
    ap.add_argument('--data-dir', default='./data/audio')
    args = ap.parse_args()

    system, cfg, device, meta = load_system()
    if not meta['loaded']:
        sys.exit('No trained model in checkpoints/best_model.pt - run train_v3.py first.')
    attacker = load_system(key=ATTACKER_KEY)[0]
    public = load_system(key=ATTACKER_KEY)[0]              # same weights, carriers from the public seed
    carriers = make_carriers(cfg.NUM_BITS, cfg.SEGMENT_LEN, cfg.SAMPLE_RATE).to(device)
    public.encoder.carriers.copy_(carriers)
    public.decoder.carriers.copy_(carriers)
    files = test_split(args.data_dir)
    if args.max_files:
        files = files[:args.max_files]
    print(f'model: epoch {meta["epoch"]} | key id: {meta["key_id"]} | test songs: {len(files)}\n')

    def save(wav, name):
        p = os.path.join(work, name)
        sf.write(p, wav.squeeze().numpy(), cfg.SAMPLE_RATE)
        return p

    def overwrite(reader, thief, path, owner, fake, label):
        """Re-embed the attacker's ID 1..3 times; count what the reader finds each time."""
        for times in (1, 2, 3):
            wav, _ = thief.embed(path, fake)
            path = save(wav, 'over.wav')
            r = reader.detect(path)
            c = counts[f'{label}, {times}x']
            c['owner_id_read'] += r.get('owner_id') == owner
            c['attacker_id_read'] += r.get('owner_id') == fake
            c['other_id_read'] += bool(r.get('detected')) and r.get('owner_id') not in (owner, fake)
            c['nothing_read'] += not r.get('detected')

    rng, t0, done = random.Random(23), time.time(), 0
    counts = {f'{label}, {t}x': {'owner_id_read': 0, 'attacker_id_read': 0, 'other_id_read': 0, 'nothing_read': 0}
              for label in ('old public carriers', 'secret key') for t in (1, 2, 3)}
    basic = dict.fromkeys(['right_key_exact', 'clean_false_alarm', 'wrong_key_found',
                           'wrong_key_exact', 'wrong_key_clean_false_alarm'], 0)
    speed = {a: {'found': 0, 'exact': 0} for a in SPEEDS}

    with tempfile.TemporaryDirectory() as work:
        for k, path in enumerate(files, 1):
            owner, fake = rng.sample(range(2 ** cfg.NUM_BITS), 2)
            try:
                wm, orig = system.embed(path, owner)
                pub_wm, _ = public.embed(path, owner)
            except Exception as e:
                print(f'  skipped {os.path.basename(path)}: {e}')
                continue
            done += 1
            wm_path, clean_path = save(wm, 'wm.wav'), save(orig, 'clean.wav')
            r = system.detect(wm_path)
            basic['right_key_exact'] += r.get('owner_id') == owner
            basic['clean_false_alarm'] += bool(system.detect(clean_path).get('detected'))
            r = attacker.detect(wm_path)
            basic['wrong_key_found'] += bool(r.get('detected'))
            basic['wrong_key_exact'] += r.get('owner_id') == owner
            basic['wrong_key_clean_false_alarm'] += bool(attacker.detect(clean_path).get('detected'))

            overwrite(public, public, save(pub_wm, 'pub.wav'), owner, fake, 'old public carriers')
            overwrite(system, attacker, wm_path, owner, fake, 'secret key')

            for a in SPEEDS:
                r = system.detect(save(speed_change(wm, a), 'speed.wav'))
                speed[a]['found'] += bool(r.get('detected'))
                speed[a]['exact'] += r.get('owner_id') == owner
            if k % 10 == 0 or k == len(files):
                print(f'  {k}/{len(files)} songs done ({(time.time() - t0) / 60:.1f} min)', flush=True)

    print(f'\nsongs: {done}')
    for name, v in basic.items():
        print(f'{name:30s} {v:4d}/{done}')
    print(f'\n{"overwrite":26s} {"owner ID":>9s} {"attacker ID":>12s} {"other ID":>9s} {"nothing":>8s}')
    for name, c in counts.items():
        print(f'{name:26s} {c["owner_id_read"]:9d} {c["attacker_id_read"]:12d} '
              f'{c["other_id_read"]:9d} {c["nothing_read"]:8d}')
    print(f'\n{"speed change":14s} {"detected":>9s} {"exact ID":>9s}')
    for a, c in speed.items():
        print(f'{100 * a:12.2f}% {c["found"]:9d} {c["exact"]:9d}')

    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(cfg.RESULTS_DIR, 'key_test.json'), 'w') as f:
        json.dump({'model_epoch': meta['epoch'], 'key_id': meta['key_id'], 'songs': done, 'basic': basic,
                   'overwrite': counts, 'speed': {str(a): c for a, c in speed.items()}}, f, indent=2)
    print('\nsaved results/key_test.json')


if __name__ == '__main__':
    main()
