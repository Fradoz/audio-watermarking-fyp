"""
train_v3.py - retrain the watermark with fixed carriers (spread spectrum) + learned decoder.

What is different from the notebook training loop
  1. Real data: reads every .wav in ./data/audio (GTZAN). Stops if the folder is empty
     (the notebook silently trains on sine waves instead).
  2. Presence detector: half of every batch is CLEAN audio. The decoder must say
     "watermark present / not present" AND decode the bits.
  3. Curriculum (fixes the "bits loss stuck at ln2" collapse):
       phase A  identity channel only, no imperceptibility penalty -> decoder learns to read
       phase B  all attacks on, SNR hinge ramps in                  -> robustness
       phase C  discriminator switched on                           -> imperceptibility polish
  4. SNR hinge: no penalty while SNR >= --snr-target dB, so the watermark can be strong
     enough to be learnable first and is squeezed afterwards.

Usage (run from the project folder, next to model_v2.py):
    python train_v3.py --quick      # 4-epoch smoke test, a few minutes
    python train_v3.py              # full run
"""
import os, json, math, random, time, argparse, glob
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.functional as AF
import soundfile as sf

from model_v3 import Config, WatermarkEncoder, WatermarkDecoder, Discriminator, AttackLayer

# ── Arguments ────────────────────────────────────────────────────────────────
ap = argparse.ArgumentParser()
ap.add_argument('--epochs', type=int, default=20)
ap.add_argument('--batch', type=int, default=32)
ap.add_argument('--channels', type=int, default=32,
                help='network width; cost grows with its square (64 is ~4x slower than 32)')
ap.add_argument('--steps-per-epoch', type=int, default=200)
ap.add_argument('--max-files', type=int, default=0, help='0 = use all files')
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--snr-target', type=float, default=30.0)
ap.add_argument('--all-attacks', action='store_true',
                help='also train on time_stretch / pitch_shift (this design cannot survive them)')
ap.add_argument('--adv', action='store_true',
                help='also train the discriminator (about 4x slower per epoch)')
ap.add_argument('--min-snr', type=float, default=26.0,
                help='an epoch can only become best_model.pt if its val SNR is at least this (dB)')
ap.add_argument('--lambda-snr', type=float, default=0.05,
                help='weight of the quality (SNR) penalty')
ap.add_argument('--quick', action='store_true')
args = ap.parse_args()
if args.quick:
    args.epochs, args.steps_per_epoch, args.max_files = 4, 60, 100
    args.batch = 16

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
cfg = Config()
cfg.CHANNELS = args.channels
L   = cfg.SEGMENT_LEN
HARD = ('time_stretch', 'pitch_shift')
TRAIN_ATTACKS = list(AttackLayer.ATTACKS) if args.all_attacks else [a for a in AttackLayer.ATTACKS if a not in HARD]
print('Training attacks:', TRAIN_ATTACKS)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {dev} | channels {args.channels} | batch {args.batch}')

# ── Data ─────────────────────────────────────────────────────────────────────
paths = sorted(glob.glob(os.path.join(cfg.DATA_DIR, '*.wav')))
if not paths:
    raise SystemExit(f'No .wav files in {cfg.DATA_DIR}. Copy GTZAN there first.')
random.Random(SEED).shuffle(paths)
if args.max_files:
    paths = paths[:args.max_files]

n_tr, n_va = int(0.70 * len(paths)), int(0.15 * len(paths))
split = {'train': paths[:n_tr], 'val': paths[n_tr:n_tr + n_va], 'test': paths[n_tr + n_va:]}


def load_segments(file_list):
    """Return (N, L) float16 tensor of 1-second segments. Same normalisation as _load_wav()."""
    chunks = []
    for pth in file_list:
        try:
            data, sr = sf.read(pth, dtype='float32')
            if data.ndim > 1:
                data = data.mean(axis=1)
            w = torch.from_numpy(np.ascontiguousarray(data))
            if sr != cfg.SAMPLE_RATE:
                w = AF.resample(w, sr, cfg.SAMPLE_RATE)
            w = w / (w.abs().max() + 1e-8)
            n = w.numel() // L
            if n:
                chunks.append(w[:n * L].reshape(n, L).to(torch.float16))
        except Exception as e:
            print(f'  skipped {os.path.basename(pth)}: {e}')
    if not chunks:
        raise SystemExit('No usable audio found.')
    return torch.cat(chunks)


print('Loading audio ...')
pool = {k: load_segments(v) for k, v in split.items()}
print({k: tuple(v.shape) for k, v in pool.items()}, '(segments x samples)')
if pool['train'].shape[0] < 2000 and not args.quick:
    print('WARNING: fewer than 2000 training segments - is data/audio really GTZAN?')

# ── Models ───────────────────────────────────────────────────────────────────
enc  = WatermarkEncoder(cfg.NUM_BITS, cfg.CHANNELS).to(dev)
dec  = WatermarkDecoder(cfg.NUM_BITS, cfg.CHANNELS).to(dev)
disc = Discriminator().to(dev)
attack = AttackLayer(cfg.SAMPLE_RATE)
opt_g = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=args.lr)
opt_d = torch.optim.Adam(disc.parameters(), lr=1e-4)

LAMBDA_SNR = args.lambda_snr


def get_batch(split_name, B):
    idx = torch.randint(0, pool[split_name].shape[0], (B,))
    return pool[split_name][idx].float().unsqueeze(1).to(dev)          # (B, 1, L)


def attack_batch(x, mode):
    """mode: 'identity' | 'mixed' | one attack name. Items are passed as (1, L)."""
    if mode == 'identity':
        return x
    outs = []
    for b in range(x.shape[0]):
        name = random.choice(TRAIN_ATTACKS) if mode == 'mixed' else mode
        outs.append(attack.apply_attack(x[b], name))
    return torch.stack(outs)


def snr_per_item(x, wm):
    n = wm - x
    return 10 * torch.log10((x.pow(2).mean((1, 2)) + 1e-8) / (n.pow(2).mean((1, 2)) + 1e-8))


def phase_weights(epoch):
    frac = (epoch - 1) / args.epochs
    use_attacks = frac >= 0.10
    w_snr = 0.0 if frac < 0.10 else min(1.0, (frac - 0.10) / 0.20)
    w_adv = 0.05 if (args.adv and frac >= 0.30) else 0.0
    return use_attacks, w_snr, w_adv


@torch.no_grad()
def evaluate(split_name, mode, n=640, bs=64):
    enc.eval(); dec.eval()
    ber, tpr, tnr, snr, loss = [], [], [], [], []
    for _ in range(max(1, n // bs)):
        x = get_batch(split_name, bs)
        payload = torch.randint(0, 2, (bs, cfg.NUM_BITS), device=dev).float()
        wm = enc(x, payload)
        bl_w, pl_w = dec.forward_full(attack_batch(wm, mode))
        bl_c, pl_c = dec.forward_full(attack_batch(x, mode))
        ber.append(((bl_w > 0).float() != payload).float().mean().item())
        tpr.append((pl_w > 0).float().mean().item())
        tnr.append((pl_c < 0).float().mean().item())
        snr.append(snr_per_item(x, wm).mean().item())
        loss.append((F.binary_cross_entropy_with_logits(bl_w, payload)
                     + F.binary_cross_entropy_with_logits(pl_w, torch.ones_like(pl_w))
                     + F.binary_cross_entropy_with_logits(pl_c, torch.zeros_like(pl_c))).item())
    m = lambda v: float(np.mean(v))
    return {'ber': m(ber), 'detect_rate': m(tpr), 'clean_reject_rate': m(tnr),
            'snr': m(snr), 'loss': m(loss)}


# ── Training ─────────────────────────────────────────────────────────────────
os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
hist = {k: [] for k in ['train_loss', 'val_loss', 'train_ber', 'val_ber', 'train_snr', 'val_snr',
                        'loss_recon', 'loss_bits', 'loss_adv', 'disc_loss', 'val_presence_acc']}
best_score, t0 = 1e9, time.time()

for epoch in range(1, args.epochs + 1):
    use_attacks, w_snr, w_adv = phase_weights(epoch)
    enc.train(); dec.train(); disc.train()
    acc = {k: [] for k in ['loss', 'ber', 'snr', 'snr_pen', 'bits', 'adv', 'd']}

    for step in range(args.steps_per_epoch):
        x = get_batch('train', args.batch)
        B = x.shape[0]
        payload = torch.randint(0, 2, (B, cfg.NUM_BITS), device=dev).float()
        wm = enc(x, payload)

        is_wm = torch.rand(B, device=dev) < 0.5
        is_wm[0] = True                                   # never an empty batch
        x_in  = torch.where(is_wm.view(-1, 1, 1), wm, x)  # clean items stay clean
        x_att = attack_batch(x_in, 'mixed' if use_attacks else 'identity')

        bit_logits, pres_logit = dec.forward_full(x_att)
        loss_bits = F.binary_cross_entropy_with_logits(bit_logits[is_wm], payload[is_wm])
        loss_pres = F.binary_cross_entropy_with_logits(pres_logit, is_wm.float())
        snr       = snr_per_item(x, wm)
        loss_snr  = F.relu(args.snr_target - snr).mean()

        loss_d_val = 0.0
        loss_adv = torch.zeros((), device=dev)
        if w_adv > 0:
            d_real = disc(x)
            d_fake = disc(wm.detach())
            loss_d = F.relu(1 - d_real).mean() + F.relu(1 + d_fake).mean()
            opt_d.zero_grad(); loss_d.backward(); opt_d.step()
            loss_d_val = loss_d.item()
            loss_adv = -disc(wm).mean()

        loss = loss_bits + loss_pres + LAMBDA_SNR * w_snr * loss_snr + w_adv * loss_adv
        opt_g.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(dec.parameters()), 5.0)
        opt_g.step()

        with torch.no_grad():
            ber = ((bit_logits[is_wm] > 0).float() != payload[is_wm]).float().mean().item()
        acc['loss'].append(loss.item()); acc['ber'].append(ber); acc['snr'].append(snr.mean().item())
        acc['snr_pen'].append(loss_snr.item()); acc['bits'].append(loss_bits.item())
        acc['adv'].append(float(loss_adv.item())); acc['d'].append(loss_d_val)
        if step % 5 == 0:
            print(f'   epoch {epoch} step {step + 1}/{args.steps_per_epoch} '
                  f'({(time.time() - t0) / 60:.1f} min elapsed)', end='\r', flush=True)

    v_id  = evaluate('val', 'identity')
    v_mix = evaluate('val', 'mixed')
    pres_acc = 0.5 * (v_mix['detect_rate'] + v_mix['clean_reject_rate'])

    mean = lambda k: float(np.mean(acc[k]))
    hist['train_loss'].append(mean('loss')); hist['val_loss'].append(v_mix['loss'])
    hist['train_ber'].append(mean('ber'));   hist['val_ber'].append(v_mix['ber'])
    hist['train_snr'].append(mean('snr'));   hist['val_snr'].append(v_mix['snr'])
    hist['loss_recon'].append(mean('snr_pen')); hist['loss_bits'].append(mean('bits'))
    hist['loss_adv'].append(mean('adv'));    hist['disc_loss'].append(mean('d'))
    hist['val_presence_acc'].append(pres_acc)

    print(f'ep {epoch:02d}/{args.epochs} | attacks={"on " if use_attacks else "off"} '
          f'| train BER {mean("ber"):.3f} SNR {mean("snr"):5.1f} '
          f'| val BER identity {v_id["ber"]:.3f} mixed {v_mix["ber"]:.3f} '
          f'| presence acc {pres_acc:.2f} | val SNR {v_mix["snr"]:5.1f} dB '
          f'| {(time.time() - t0) / 60:.1f} min', flush=True)

    def save_ckpt(name):
        torch.save({'encoder': enc.state_dict(), 'decoder': dec.state_dict(),
                    'epoch': epoch, 'channels': cfg.CHANNELS, 'val_ber': float(v_mix['ber']),
                    'presence_acc': float(pres_acc), 'val_snr': float(v_mix['snr'])},
                   os.path.join(cfg.CHECKPOINT_DIR, name))

    save_ckpt('last_model.pt')                                  # always keep the newest weights
    # "best" needs the full pipeline active AND an acceptable (quiet enough) watermark
    if use_attacks and w_snr > 0 and v_mix['snr'] >= args.min_snr:
        score = v_mix['ber'] + (1 - pres_acc)
        if score < best_score:
            best_score = score
            save_ckpt('best_model.pt')
            print(f'   saved best_model.pt (SNR {v_mix["snr"]:.1f} dB)', flush=True)

    with open(os.path.join(cfg.RESULTS_DIR, 'training_history.json'), 'w') as f:
        json.dump(hist, f)

# ── Final test-set report ────────────────────────────────────────────────────
if best_score == 1e9:
    print(f'\nNo epoch reached val SNR >= {args.min_snr} dB. Using the LAST epoch as best_model.pt.')
    print('Try a longer run or a larger --lambda-snr.')
    import shutil
    shutil.copy(os.path.join(cfg.CHECKPOINT_DIR, 'last_model.pt'),
                os.path.join(cfg.CHECKPOINT_DIR, 'best_model.pt'))
ck_path = os.path.join(cfg.CHECKPOINT_DIR, 'best_model.pt')
if os.path.exists(ck_path):
    ck = torch.load(ck_path, map_location=dev, weights_only=True)
    enc.load_state_dict(ck['encoder']); dec.load_state_dict(ck['decoder'])
    print(f'\nTEST SET (best epoch {ck["epoch"]})')
else:
    print('\nTEST SET (no checkpoint reached phase B; using last weights)')
report = {}
print(f'{"attack":18s} {"BER":>6s} {"detect":>7s} {"clean-rej":>10s} {"SNR dB":>7s}')
for name in AttackLayer.ATTACKS:
    r = evaluate('test', name, n=320)
    report[name] = r
    print(f'{name:18s} {r["ber"]:6.3f} {r["detect_rate"]:7.2f} {r["clean_reject_rate"]:10.2f} {r["snr"]:7.1f}')
with open(os.path.join(cfg.RESULTS_DIR, 'final_eval.json'), 'w') as f:
    json.dump(report, f, indent=2)
print('\nSaved results/final_eval.json and results/training_history.json')
