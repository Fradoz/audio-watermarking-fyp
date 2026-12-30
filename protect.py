"""
protect.py - "protected mode" for AudioSeal: same trained model, harder to remove.

Problem (Chapter 5): the same 16-bit watermark is embedded in every 1-second segment, so an
attacker WITHOUT the key can average the segments of a song, which cancels the music and leaves
an estimate of the watermark, and subtract it.

Fix, without retraining:
  * ID bits are SCRAMBLED differently in every segment: segment s carries  ID_bits XOR mask(s),
    where mask(s) = HMAC(key, s). Averaging segments now averages random signs, so the
    watermark cancels together with the music. The detector knows the masks (it has the key),
    so it unscrambles each segment before averaging. Encoder and decoder are unchanged: the
    scrambling only changes WHICH bits are fed to them.
  * PILOT bits (a few carriers with a keyed, fixed value) stay identical in every segment.
    They keep the 1-second repetition the speed search needs, and they double as a check:
    if the decoded pilot bits are not the expected ones, the ID is reported as unreadable
    instead of a possibly wrong ID.
  * In an excerpt the detector does not know which segment number it starts at, so it tries
    every start index and keeps the one that unscrambles most cleanly.

The sync search and the presence score only use the size of each carrier correlation, not its
sign, so they work unchanged.

Usage:
    from protect import load_protected
    ps, cfg = load_protected()                     # PILOT_BITS pilot carriers, rest = Owner ID
    wm, orig = ps.embed('song.wav', owner_id=123, output_path='song_wm.wav')
    print(ps.detect('song_wm.wav'))
"""
import hashlib
import hmac

import numpy as np
import torch

from model_v3 import AudioWatermarkSystem, load_system, load_key, undo_speed

MAX_SEGMENTS = 3600          # songs up to one hour; start-index search covers this range


class ProtectedSystem(AudioWatermarkSystem):
    PILOT_BITS = 4
    MIN_ID_SECS = 4.0          # below this, report "watermark present" but no ID
    PILOT_MAX_ERRORS = 0       # decoded pilot bits must match exactly ...
    MIN_MARGIN_Z = 4.0         # start-index winner must stand out (calibrated on validation songs)
    STRONG_MARGIN_Z = 15.0     # ... unless the unscrambling itself is this convincing (pilots can be
                               #     removed by the averaging attack while the ID bits survive)

    def __init__(self, base: AudioWatermarkSystem, key: bytes, pilot_bits: int = None):
        super().__init__(base.encoder, base.decoder, base.cfg, base.device)
        if pilot_bits is not None:
            self.PILOT_BITS = pilot_bits
        K = self.cfg.NUM_BITS
        P = self.PILOT_BITS
        self.id_bits = K - P
        # which carriers are pilots, and their fixed values: both derived from the key
        rng = np.random.default_rng(int.from_bytes(
            hmac.new(key, b'audioseal-pilot-v1', hashlib.sha256).digest(), 'big'))
        perm = rng.permutation(K)
        self.pilot_idx = np.sort(perm[:P])
        self.data_idx = np.sort(perm[P:])
        self.pilot_val = rng.integers(0, 2, P)
        # per-segment scrambling masks for the ID bits
        d = hmac.new(key, b'audioseal-scramble-v1', hashlib.sha256).digest()
        self.masks = np.random.default_rng(int.from_bytes(d, 'big')).integers(
            0, 2, (MAX_SEGMENTS, self.id_bits)).astype(np.int64)
        self.max_owner_id = 2 ** self.id_bits - 1

    # ------------------------------------------------------------------ embedding
    def _segment_payload(self, owner_id: int, s: int) -> torch.Tensor:
        idb = np.array([(owner_id >> i) & 1 for i in range(self.id_bits)], dtype=np.int64)
        bits = np.zeros(self.cfg.NUM_BITS, dtype=np.float32)
        bits[self.data_idx] = idb ^ self.masks[s % MAX_SEGMENTS]
        bits[self.pilot_idx] = self.pilot_val
        return torch.from_numpy(bits)

    def embed(self, audio_path: str, owner_id: int, output_path: str = None):
        if not 0 <= owner_id <= self.max_owner_id:
            raise ValueError(f'Owner ID must be 0..{self.max_owner_id} in protected mode')
        wav = self._load_wav(audio_path)
        L = self.cfg.SEGMENT_LEN
        n = wav.shape[-1] // L
        out = wav.clone()
        with torch.no_grad():
            for s in range(n):
                seg = wav[:, s * L:(s + 1) * L].unsqueeze(0).to(self.device)
                pay = self._segment_payload(owner_id, s).unsqueeze(0).to(self.device)
                out[:, s * L:(s + 1) * L] = self.encoder(seg, pay).squeeze(0).cpu()
        if output_path:
            import soundfile as sf
            sf.write(output_path, out.squeeze(0).numpy(), self.cfg.SAMPLE_RATE)
        return out, wav

    # ------------------------------------------------------------------ speed search
    SPEED_TOP_K = 15
    SPEED_POOL = 100           # repetition candidates screened with the quick check
    SPEED_QUICK_SECS = 6.0     # length of the excerpt the quick check reads
    SPEED_CONFIRM = 6          # best quick-check candidates confirmed on the whole file

    def speed_candidates(self, wav: torch.Tensor, top_k: int = None) -> list:
        """Like the v3 version, but the coarse stage already uses EVERY repeat in the file
        (on a grid fine enough for the highest one). Only the pilot carriers repeat now, so
        the periodic signal is weaker and needs all the averaging it can get."""
        import torch.nn.functional as F
        L, N = self.cfg.SEGMENT_LEN, wav.shape[-1]
        if N < 2 * L:
            return []
        with torch.no_grad():
            x = wav.unsqueeze(0).to(self.device)
            z = (x + self.decoder.front(x)).squeeze().cpu()
            env = torch.sqrt(F.avg_pool1d(z.pow(2)[None, None], 1025, stride=1, padding=512,
                                          count_include_pad=False).squeeze() + 1e-8)
            n_fft = 2 * N
            Z = torch.fft.rfft(z / env, n=n_fft)
            smooth = F.avg_pool1d(Z.abs()[None, None], 801, stride=1, padding=400,
                                  count_include_pad=False).squeeze()
            f = torch.fft.rfftfreq(n_fft, 1.0 / self.cfg.SAMPLE_RATE)
            Z = Z / (smooth + 1e-8) * ((f >= 150.0) & (f <= 3800.0))
            r = torch.fft.irfft(Z.abs().pow(2), n=n_fft)[:N]
            r = r / (r[0] + 1e-12)

            lo, hi = L / self.SPEED_MAX, L / self.SPEED_MIN
            H = max(2, int(N / lo))
            harm = torch.arange(1, H + 1, dtype=torch.float64)
            step = min(0.25, 0.5 / H)
            grid = torch.arange(lo, hi, step, dtype=torch.float64)
            scores = torch.empty(len(grid), dtype=torch.float64)
            for a in range(0, len(grid), 20000):                    # chunks to bound memory
                g = grid[a:a + 20000]
                idx = (g.unsqueeze(1) * harm).round().long()
                v = r[idx.clamp_max(N - 1)].double().where(idx < N, torch.zeros((), dtype=torch.float64))
                # each repeat counts once; normalise by how many repeats fit in the file
                scores[a:a + 20000] = v.sum(1) / (idx < N).sum(1).clamp_min(1).sqrt()
            med = scores.median()
            mad = (scores - med).abs().median() * 1.4826 + 1e-12
            zs = (scores - med) / mad
            top_k = top_k or self.SPEED_TOP_K
            out, used = [], []
            for i in zs.argsort(descending=True).tolist():
                p = float(grid[i])
                if any(abs(p - u) < 3.0 for u in used):
                    continue
                used.append(p)
                out.append((L / p, float(zs[i])))
                if len(out) == top_k:
                    break
        return out

    def find_speed(self, wav: torch.Tensor):
        """Like the v3 version, but screens many more candidates. With only the pilots repeating,
        the true speed often ranks well below the top 15 in loud songs (metal, rock), while the
        keyed carrier check still finds it easily. Checking a short excerpt is cheap, so every
        candidate gets that first and only the best few are checked on the whole file."""
        SR = self.cfg.SAMPLE_RATE
        if wav.shape[-1] < self.SPEED_MIN_SECS * SR:
            return None, None
        cands = self.speed_candidates(wav, top_k=self.SPEED_POOL)
        if not cands:
            return None, None
        q = int(self.SPEED_QUICK_SECS * SR)
        w = int(q / self.SPEED_MIN) + 1                      # long enough after slowing back down
        a = max(0, (wav.shape[-1] - w) // 2)
        ex = wav[:, a:a + w]
        quick = [self.find_offset(undo_speed(ex, s)[:, :q], return_peak_z=True)[1] or 0.0 for s, _ in cands]
        best = sorted(range(len(cands)), key=lambda i: -quick[i])[:self.SPEED_CONFIRM]
        best_speed, best_z = None, -1e9
        for i in best:
            _, peak_z = self.find_offset(undo_speed(wav, cands[i][0]), return_peak_z=True)
            if peak_z is not None and peak_z > best_z:
                best_speed, best_z = cands[i][0], peak_z
        if best_speed is None:
            return None, None
        return (best_speed if best_z >= self.SPEED_MIN_PEAK_Z else None), best_z

    # ------------------------------------------------------------------ detection
    def _read(self, wav: torch.Tensor, presence_threshold: float, sync: bool) -> dict:
        L = self.cfg.SEGMENT_LEN
        offset, peak_z = self.sync_offset(wav) if sync else (0, None)
        wav = wav[:, offset:]
        logits, pres = [], []
        with torch.no_grad():
            for i in range(wav.shape[-1] // L):
                seg = wav[:, i * L:(i + 1) * L].unsqueeze(0).to(self.device)
                bl, pl = self.decoder.forward_full(seg)
                logits.append((bl - self.decoder.bit_bias).squeeze(0).cpu())
                pres.append(torch.sigmoid(pl).cpu())
        if not logits:
            return {'detected': False, 'reason': 'Audio too short'}
        presence = float(torch.cat(pres).mean())
        base = {'presence': presence, 'offset': offset, 'sync_peak_z': peak_z}
        if presence < presence_threshold:
            return {'detected': False, **base, 'reason': f'No watermark found (presence score {presence:.2f})'}

        lg = torch.stack(logits).numpy().astype(np.float64)          # (n, K)
        n = lg.shape[0]
        # pilot bits: identical in every segment
        pilot_mean = lg[:, self.pilot_idx].mean(0)
        pilot_bits = (pilot_mean >= 0).astype(np.int64)
        pilot_err = int((pilot_bits != self.pilot_val).sum())
        # ID bits: try every start index j, unscramble, keep the cleanest
        data = lg[:, self.data_idx]                                  # (n, D)
        sgn = 1.0 - 2.0 * self.masks.astype(np.float64)              # +1 keeps, -1 flips
        J = MAX_SEGMENTS - n + 1
        # windows[j] = sgn[j:j+n]  -> mean over segments of sgn * data
        from numpy.lib.stride_tricks import sliding_window_view
        win = sliding_window_view(sgn, (n, sgn.shape[1]))[:J, 0]    # (J, n, D)
        m = np.einsum('jnd,nd->jd', win, data) / n                  # (J, D)
        score = np.abs(m).mean(1)
        j = int(score.argmax())
        srt = np.sort(score)
        margin = float((srt[-1] - np.median(srt)) / (np.median(np.abs(srt - np.median(srt))) * 1.4826 + 1e-12))
        avg = 1.0 / (1.0 + np.exp(-m[j]))
        id_bits = (avg >= 0.5).astype(np.int64)
        owner = int(sum(int(b) << i for i, b in enumerate(id_bits)))
        secs = n * L / self.cfg.SAMPLE_RATE
        out = {**base, 'segments': n, 'start_index': j, 'index_margin_z': margin, 'pilot_errors': pilot_err,
               'confidence': float(np.abs(avg - 0.5).mean() * 2), 'raw_owner_id': owner}
        if secs < self.MIN_ID_SECS:
            return {'detected': True, 'owner_id': None, **out,
                    'reason': f'Watermark present, but {secs:.0f} s is too short to read the Owner ID reliably'}
        # The correct start index unscrambles every segment the same way, so it stands far above
        # the other 3,600 candidates; a weak winner means the ID cannot be trusted.
        if margin < self.MIN_MARGIN_Z:
            return {'detected': True, 'owner_id': None, **out,
                    'reason': 'Watermark present, but the Owner ID could not be unscrambled reliably'}
        if pilot_err > self.PILOT_MAX_ERRORS and margin < self.STRONG_MARGIN_Z:
            return {'detected': True, 'owner_id': None, **out,
                    'reason': 'Watermark present, but the check bits do not match: Owner ID unreadable'}
        return {'detected': True, 'owner_id': owner, 'bit_probs': avg.tolist(), 'pred_bits': id_bits.tolist(), **out}

    def detect(self, audio_path: str, presence_threshold: float = 0.5, sync: bool = True,
               speed_search: bool = True) -> dict:
        wav = self._load_wav(audio_path)
        res = self._read(wav, presence_threshold, sync)
        if res.get('owner_id') is not None or not (sync and speed_search):
            return res
        speed, _ = self.find_speed(wav)
        if speed is None:
            return res
        fixed = self._read(undo_speed(wav, speed), presence_threshold, True)
        if fixed.get('owner_id') is not None or (fixed.get('detected') and not res.get('detected')):
            fixed['speed'] = speed
            return fixed
        return res

    def verify(self, audio_path: str, expected_owner_id: int, hamming_threshold: int = 0) -> dict:
        r = self.detect(audio_path)
        ok = r.get('owner_id') is not None and r['owner_id'] == expected_owner_id
        return {'verified': ok, 'owner_id_detected': r.get('owner_id'),
                'owner_id_expected': expected_owner_id, **r}


def load_protected(pilot_bits: int = None, key: bytes = None):
    key = key or load_key()
    base, cfg, device, meta = load_system(key=key)
    return ProtectedSystem(base, key, pilot_bits), cfg
