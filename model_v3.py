import os, math, random, hashlib, hmac, secrets
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T


KEY_ENV  = 'AUDIOSEAL_KEY'
KEY_FILE = 'audioseal.key'


class Config:
    SAMPLE_RATE    = 16_000
    SEGMENT_SECS   = 1.0
    SEGMENT_LEN    = int(SAMPLE_RATE * SEGMENT_SECS)
    NUM_BITS       = 16
    CHANNELS       = 64
    NUM_LAYERS     = 4
    BATCH_SIZE     = 8
    EPOCHS         = 30
    LR             = 1e-4
    LAMBDA_RECON   = 1.0
    LAMBDA_BITS    = 5.0
    LAMBDA_ADV     = 0.1
    DATA_DIR       = './data/audio'
    CHECKPOINT_DIR = './checkpoints'
    RESULTS_DIR    = './results'

    # ── Logo watermark config (FYP2 / extension) ──────────────────────────────
    # 8×8 binary image → 64 bits payload when LOGO_MODE = True
    # Set to False to keep the original 16-bit owner-ID mode
    LOGO_MODE      = False
    LOGO_BITS      = 64   # 8×8 pixels


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=15, dilation=1):
        super().__init__()
        pad = (kernel - 1) * dilation // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel, padding=pad,
                      dilation=dilation, padding_mode='reflect'),
            nn.BatchNorm1d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.net(x)


def load_key(key_path: str = None) -> bytes:
    """The secret key: $AUDIOSEAL_KEY if set, else the key file next to this script.

    The key file is created on first use. Whoever holds the key can read and write valid
    watermarks; losing it makes every watermark made with it unreadable."""
    env = os.environ.get(KEY_ENV)
    if env:
        return env.encode()
    path = key_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), KEY_FILE)
    if not os.path.exists(path):
        with open(path, 'x') as f:
            f.write(secrets.token_hex(32))
        print(f'Created a new secret key in {path}. Back it up and keep it private.')
    with open(path) as f:
        key = f.read().strip()
    if not key:
        raise RuntimeError(f'The key file {path} is empty.')
    return key.encode()


def key_id(key: bytes) -> str:
    """Short public fingerprint: tells keys apart without revealing them."""
    return hmac.new(key, b'audioseal-key-id-v1', hashlib.sha256).hexdigest()[:8]


def make_carriers(num_bits: int, seg_len: int, sample_rate: int = 16_000,
                  lo_hz: float = 150.0, hi_hz: float = 3800.0, seed: int = 1234,
                  key: bytes = None):
    """One pseudo-random noise sequence per payload bit, band-limited to lo..hi Hz.

    Staying below ~4 kHz keeps the watermark alive through the low-pass and MP3-style
    attacks. Encoder and decoder build the SAME carriers from the same key.

    With key=None the public seed is used: training only, because anyone can rebuild
    those carriers. The learned weights do not depend on the carriers, so load_system()
    swaps in the keyed ones for real use."""
    if key is None:
        w = torch.randn(num_bits, seg_len, generator=torch.Generator().manual_seed(seed))
    else:
        import numpy as np
        digest = hmac.new(key, b'audioseal-carriers-v1', hashlib.sha256).digest()
        rng = np.random.default_rng(int.from_bytes(digest, 'big'))     # full 256-bit seed
        w = torch.from_numpy(rng.standard_normal((num_bits, seg_len), dtype=np.float32))
    W = torch.fft.rfft(w, dim=-1)
    f = torch.fft.rfftfreq(seg_len, d=1.0 / sample_rate)
    W = W * ((f >= lo_hz) & (f <= hi_hz)).float()
    c = torch.fft.irfft(W, n=seg_len, dim=-1)
    return c / (c.pow(2).mean(-1, keepdim=True).sqrt() + 1e-8)


class WatermarkEncoder(nn.Module):
    """Hybrid spread-spectrum encoder.

    watermark signal = sum_k (+/-1 per bit) * carrier_k          (fixed, shared with decoder)
    delta            = alpha * loudness_envelope(audio) * learned_gain(audio) * signal
    The network learns WHERE and HOW LOUD to hide the signal; the carriers make reading it easy.
    """
    def __init__(self, num_bits: int, channels: int = 64, seg_len: int = 16_000):
        super().__init__()
        self.num_bits = num_bits
        ch = max(8, channels // 2)
        self.register_buffer('carriers', make_carriers(num_bits, seg_len))
        self.alpha_raw = nn.Parameter(torch.tensor(-3.0))          # softplus(-3) ~ 0.05  (~26 dB)
        self.gain_net = nn.Sequential(
            nn.Conv1d(1, ch, 31, padding=15), nn.LeakyReLU(0.2),
            nn.Conv1d(ch, ch, 31, padding=15), nn.LeakyReLU(0.2),
            nn.Conv1d(ch, 1, 31, padding=15),
        )
        nn.init.zeros_(self.gain_net[-1].weight); nn.init.zeros_(self.gain_net[-1].bias)

    def forward(self, audio, payload):
        sign   = payload * 2.0 - 1.0                                   # (B, K)  in {-1, +1}
        signal = (sign @ self.carriers) / math.sqrt(self.num_bits)     # (B, L)
        env    = torch.sqrt(F.avg_pool1d(audio.pow(2), 1025, stride=1, padding=512,
                                         count_include_pad=False) + 1e-5)   # (B, 1, L)
        gain   = 0.5 + torch.sigmoid(self.gain_net(audio))             # 1.0 at start
        delta  = F.softplus(self.alpha_raw) * env * gain * signal.unsqueeze(1)
        return torch.clamp(audio + delta, -1.0, 1.0)


class WatermarkDecoder(nn.Module):
    """Learned clean-up filter -> correlate with the carriers -> bit logits + presence score.

    forward()       -> bit probabilities (same interface as before)
    forward_full()  -> (bit_logits, presence_logit)
    """
    def __init__(self, num_bits: int, channels: int = 64, seg_len: int = 16_000):
        super().__init__()
        ch = max(8, channels // 2)
        self.seg_len = seg_len
        self.register_buffer('carriers', make_carriers(num_bits, seg_len))
        self.front = nn.Sequential(
            nn.Conv1d(1, ch, 31, padding=15), nn.LeakyReLU(0.2),
            nn.Conv1d(ch, ch, 31, padding=15), nn.LeakyReLU(0.2),
            nn.Conv1d(ch, 1, 31, padding=15),
        )
        nn.init.zeros_(self.front[-1].weight); nn.init.zeros_(self.front[-1].bias)   # starts as identity
        self.bit_scale = nn.Parameter(torch.ones(1))
        self.bit_bias  = nn.Parameter(torch.zeros(num_bits))
        self.presence_net = nn.Sequential(nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward_full(self, audio):
        z  = (audio + self.front(audio)).squeeze(1)                    # (B, L)
        z  = z / (z.std(dim=-1, keepdim=True) + 1e-6)
        corr = (z @ self.carriers.t()) / math.sqrt(z.shape[-1])        # (B, K), ~N(0,1) if no watermark
        bit_logits = self.bit_scale * corr + self.bit_bias
        a = corr.abs()
        stats = torch.stack([a.mean(-1) - 0.8, corr.pow(2).mean(-1).sqrt() - 1.0,
                             a.max(-1).values - 2.2], dim=-1)
        return bit_logits, self.presence_net(stats).squeeze(-1)

    def forward(self, audio):
        bit_logits, _ = self.forward_full(audio)
        return torch.sigmoid(bit_logits)


class Discriminator(nn.Module):
    def __init__(self, channels: int = 32):
        super().__init__()
        C = channels
        self.net = nn.Sequential(
            ConvBlock(1,   C,   kernel=15),
            ConvBlock(C,   C*2, kernel=9,  dilation=2),
            ConvBlock(C*2, C*4, kernel=5,  dilation=4),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(C * 4, 1))

    def forward(self, audio):
        return self.head(self.net(audio))


class AttackLayer(nn.Module):
    # Original 5 attacks + 3 new ones (time-stretch, pitch shift, re-recording)
    ATTACKS = [
        'identity',
        'gaussian_noise',
        'lowpass_filter',
        'volume_change',
        'mp3_approx',
        'time_stretch',       # NEW — tempo change without pitch shift
        'pitch_shift',        # NEW — pitch change without tempo change
        'rerecording_sim',    # NEW — simulates room echo / re-recording
    ]

    def __init__(self, sample_rate: int = 16_000):
        super().__init__()
        self.sr = sample_rate

    def _gaussian_noise(self, x, snr_db=20):
        signal_power = x.pow(2).mean()
        snr_db_r     = snr_db + random.uniform(-5, 5)
        noise_power  = signal_power / (10 ** (snr_db_r / 10) + 1e-8)
        return torch.clamp(x + torch.randn_like(x) * noise_power.sqrt(), -1.0, 1.0)

    def _lowpass_filter(self, x, cutoff_ratio=0.5):
        X   = torch.fft.rfft(x, dim=-1)
        cut = int(X.shape[-1] * cutoff_ratio)
        X[..., cut:] = 0
        return torch.fft.irfft(X, n=x.shape[-1], dim=-1)

    def _volume_change(self, x, min_db=-6, max_db=6):
        gain_lin = 10 ** (random.uniform(min_db, max_db) / 20)
        return torch.clamp(x * gain_lin, -1.0, 1.0)

    def _mp3_approx(self, x):
        return self._gaussian_noise(self._lowpass_filter(x, cutoff_ratio=0.8), snr_db=30)

    def _time_stretch(self, x, rate_range=(0.85, 1.15)):
        """Approximate time-stretch via resampling + crop/pad to original length."""
        rate   = random.uniform(*rate_range)
        orig_len = x.shape[-1]
        # Resample to simulate speed change
        new_len  = int(orig_len * rate)
        stretched = torch.nn.functional.interpolate(
            x.unsqueeze(0), size=new_len, mode='linear', align_corners=False
        ).squeeze(0)
        if stretched.shape[-1] >= orig_len:
            return stretched[..., :orig_len]
        # Pad with silence
        pad_size = orig_len - stretched.shape[-1]
        return torch.nn.functional.pad(stretched, (0, pad_size))

    def _pitch_shift(self, x, semitones_range=(-2, 2)):
        """Approximate pitch shift: resample at different rate then trim/pad."""
        semitones = random.uniform(*semitones_range)
        rate      = 2 ** (semitones / 12.0)
        orig_len  = x.shape[-1]
        new_len   = int(orig_len / rate)
        shifted   = torch.nn.functional.interpolate(
            x.unsqueeze(0), size=new_len, mode='linear', align_corners=False
        ).squeeze(0)
        if shifted.shape[-1] >= orig_len:
            return shifted[..., :orig_len]
        pad_size = orig_len - shifted.shape[-1]
        return torch.nn.functional.pad(shifted, (0, pad_size))

    def _rerecording_sim(self, x):
        """Simulate a room recording: add short echo + mild noise."""
        delay_samples = int(self.sr * random.uniform(0.01, 0.05))  # 10–50 ms echo
        decay         = random.uniform(0.1, 0.3)
        echo          = torch.zeros_like(x)
        if delay_samples < x.shape[-1]:
            echo[..., delay_samples:] = x[..., :-delay_samples] * decay
        room = torch.clamp(x + echo, -1.0, 1.0)
        return self._gaussian_noise(room, snr_db=25)

    def apply_attack(self, x, attack_name):
        """Accepts (1, L) or (B=1, 1, L). The stretch/pitch attacks need (1, L)."""
        three_d = x.dim() == 3
        if three_d:
            x = x.squeeze(0)
        y = self._apply_attack_2d(x, attack_name)
        return y.unsqueeze(0) if three_d else y

    def _apply_attack_2d(self, x, attack_name):
        if attack_name == 'gaussian_noise':  return self._gaussian_noise(x)
        if attack_name == 'lowpass_filter':  return self._lowpass_filter(x)
        if attack_name == 'volume_change':   return self._volume_change(x)
        if attack_name == 'mp3_approx':      return self._mp3_approx(x)
        if attack_name == 'time_stretch':    return self._time_stretch(x)
        if attack_name == 'pitch_shift':     return self._pitch_shift(x)
        if attack_name == 'rerecording_sim': return self._rerecording_sim(x)
        return x  # identity

    def forward(self, x):
        if not self.training:
            return x
        attacked = torch.zeros_like(x)
        for b in range(x.shape[0]):
            attacked[b] = self.apply_attack(x[b:b+1], random.choice(self.ATTACKS))
        return attacked


# ── Logo watermark helpers ─────────────────────────────────────────────────────

def image_to_bits(img_array) -> torch.Tensor:
    """
    Convert an 8×8 numpy grayscale image array to a 64-bit binary tensor.
    Threshold: pixel >= 128 → 1, else → 0.
    """
    import numpy as np
    img = img_array if isinstance(img_array, __import__('numpy').ndarray) else __import__('numpy').array(img_array)
    flat = img.flatten()[:64]
    bits = (flat >= 128).astype(float)
    return torch.tensor(bits, dtype=torch.float32)


def bits_to_image(bits: torch.Tensor):
    """
    Reconstruct an 8×8 numpy array from a 64-element bit tensor.
    Returns a uint8 array suitable for display.
    """
    import numpy as np
    b = (bits.detach().cpu() >= 0.5).float().numpy()[:64]
    return (b.reshape(8, 8) * 255).astype('uint8')


# ── Compressed audio input (MP3 / AAC / M4A / OGG ...) ─────────────────────────

def find_ffmpeg():
    """FFmpeg bundled in the project folder first, then the one on PATH. None if missing."""
    import glob, shutil
    here = os.path.dirname(os.path.abspath(__file__))
    cands  = glob.glob(os.path.join(here, 'ffmpeg-*', 'bin', 'ffmpeg.exe'))
    cands += glob.glob(os.path.join(here, 'ffmpeg-*', '*', 'bin', 'ffmpeg.exe'))
    cands += glob.glob(os.path.join(here, 'ffmpeg-*', 'bin', 'ffmpeg'))
    cands += [shutil.which('ffmpeg')]
    return next((c for c in cands if c and os.path.exists(c)), None)


def decode_with_ffmpeg(path: str, sample_rate: int = 16_000):
    """Decode any audio file FFmpeg understands to mono float32 at sample_rate."""
    import subprocess
    import numpy as np
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError('This file is not WAV/FLAC/OGG and FFmpeg was not found, '
                           'so it cannot be decoded. Convert it to WAV first.')
    r = subprocess.run([ffmpeg, '-loglevel', 'error', '-i', path, '-ac', '1',
                        '-ar', str(sample_rate), '-f', 'f32le', '-'], capture_output=True)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError('Could not decode the audio file: ' + r.stderr.decode(errors='ignore')[-300:])
    return np.frombuffer(r.stdout, dtype=np.float32).copy(), sample_rate


def undo_speed(wav: torch.Tensor, speed: float) -> torch.Tensor:
    """Stretch a file that was played `speed` times faster back to its original length.

    Resampling in the frequency domain keeps the full carrier band and can hit any length."""
    N = wav.shape[-1]
    n = int(round(N * speed))
    X = torch.fft.rfft(wav, dim=-1)
    bins = n // 2 + 1
    if bins <= X.shape[-1]:
        X = X[..., :bins]
    else:
        X = F.pad(X, (0, bins - X.shape[-1]))
    return torch.fft.irfft(X, n=n, dim=-1) * (n / N)


# ── System ─────────────────────────────────────────────────────────────────────

class AudioWatermarkSystem:
    def __init__(self, encoder, decoder, config, device):
        self.encoder = encoder.eval()
        self.decoder = decoder.eval()
        self.cfg     = config
        self.device  = device
        self.attack  = AttackLayer(config.SAMPLE_RATE)

    def _id_to_bits(self, owner_id: int) -> torch.Tensor:
        return torch.tensor(
            [(owner_id >> i) & 1 for i in range(self.cfg.NUM_BITS)],
            dtype=torch.float32
        )

    def _bits_to_id(self, bits: torch.Tensor) -> int:
        return sum(int(b) << i for i, b in enumerate(bits))

    def _load_wav(self, audio_path: str) -> torch.Tensor:
        import soundfile as sf
        try:
            data, sr = sf.read(str(audio_path))
        except Exception:
            # Not a format soundfile can read (e.g. MP3 / M4A / AAC): decode it with FFmpeg
            data, sr = decode_with_ffmpeg(str(audio_path), self.cfg.SAMPLE_RATE)
        if data.ndim > 1:
            data = data.mean(axis=1)
        wav = torch.tensor(data, dtype=torch.float32).unsqueeze(0)
        if sr != self.cfg.SAMPLE_RATE:
            wav = T.Resample(sr, self.cfg.SAMPLE_RATE)(wav)
        return wav / (wav.abs().max() + 1e-8)

    def embed(self, audio_path: str, owner_id: int, output_path: str = None):
        wav     = self._load_wav(audio_path)
        payload = self._id_to_bits(owner_id).to(self.device)
        seg_len = self.cfg.SEGMENT_LEN
        n_segs  = wav.shape[-1] // seg_len
        watermarked = torch.zeros_like(wav)

        with torch.no_grad():
            for i in range(n_segs):
                seg = wav[:, i*seg_len:(i+1)*seg_len].unsqueeze(0).to(self.device)
                watermarked[:, i*seg_len:(i+1)*seg_len] = self.encoder(seg, payload.unsqueeze(0)).squeeze(0).cpu()
            if n_segs * seg_len < wav.shape[-1]:
                watermarked[:, n_segs*seg_len:] = wav[:, n_segs*seg_len:]

        if output_path:
            import soundfile as sf
            sf.write(output_path, watermarked.squeeze(0).numpy(), self.cfg.SAMPLE_RATE)
        return watermarked, wav

    def embed_logo(self, audio_path: str, logo_bits: torch.Tensor, output_path: str = None):
        """Embed a 64-bit logo payload (from an 8x8 binary image) into audio."""
        wav     = self._load_wav(audio_path)
        payload = logo_bits.to(self.device)
        # Pad/trim to match model NUM_BITS (if model was trained on 16 bits,
        # logo mode requires retraining on 64-bit payload — shown as demo here)
        if payload.shape[0] != self.cfg.NUM_BITS:
            # Tile or trim to fit current model's bit width
            payload = payload[:self.cfg.NUM_BITS] if payload.shape[0] >= self.cfg.NUM_BITS \
                      else payload.repeat(self.cfg.NUM_BITS // payload.shape[0] + 1)[:self.cfg.NUM_BITS]

        seg_len     = self.cfg.SEGMENT_LEN
        n_segs      = wav.shape[-1] // seg_len
        watermarked = torch.zeros_like(wav)

        with torch.no_grad():
            for i in range(n_segs):
                seg = wav[:, i*seg_len:(i+1)*seg_len].unsqueeze(0).to(self.device)
                watermarked[:, i*seg_len:(i+1)*seg_len] = self.encoder(seg, payload.unsqueeze(0)).squeeze(0).cpu()
            if n_segs * seg_len < wav.shape[-1]:
                watermarked[:, n_segs*seg_len:] = wav[:, n_segs*seg_len:]

        if output_path:
            import soundfile as sf
            sf.write(output_path, watermarked.squeeze(0).numpy(), self.cfg.SAMPLE_RATE)
        return watermarked, wav

    def find_offset(self, wav: torch.Tensor, return_peak_z: bool = False):
        """Sync search: find where the 1-second watermark segments start.

        If the file was trimmed, the segments no longer begin at sample 0 and the carriers
        no longer line up. Correlate the whole file with every carrier at EVERY start
        position (one FFT), then pick the offset in [0, SEGMENT_LEN) whose segments carry
        the most carrier energy on average. Returns 0 for audio shorter than one segment.

        With return_peak_z=True it returns (offset, peak_z): how far the best score stands
        above all the other offsets, in robust standard deviations (median / MAD). A real
        watermark gives one sharp peak (peak_z well above 10); clean music only gives the
        largest of 16,000 random values (peak_z about 4-8).
        """
        L = self.cfg.SEGMENT_LEN
        N = wav.shape[-1]
        if N <= L:
            return (0, None) if return_peak_z else 0
        with torch.no_grad():
            x = wav.unsqueeze(0).to(self.device)                       # (1, 1, N)
            z = (x + self.decoder.front(x)).squeeze().double()         # same clean-up as forward_full
            carriers = self.decoder.carriers.double()                  # (K, L)
            n_fft = N + L
            # corr_k(t) = sum_j z[t+j] * carrier_k[j]  for every start t (cross-correlation)
            c = torch.fft.irfft(torch.fft.rfft(z, n=n_fft).unsqueeze(0)
                                * torch.fft.rfft(carriers.flip(-1), n=n_fft), n=n_fft)
            M = N - L + 1
            c = c[:, L - 1:L - 1 + M]                                  # (K, M)
            # normalise like forward_full: divide by each window's std * sqrt(L)
            cs  = F.pad(torch.cumsum(z, 0), (1, 0))
            cs2 = F.pad(torch.cumsum(z * z, 0), (1, 0))
            mean = (cs[L:] - cs[:-L]) / L
            var  = ((cs2[L:] - cs2[:-L]) / L - mean.pow(2)).clamp_min(0)
            energy = (c / ((var.sqrt() + 1e-6) * math.sqrt(L))).pow(2).sum(0)   # (M,)
            # average the energy of all segments that share the same offset (t mod L)
            n_rows = -(-M // L)
            pad = n_rows * L - M
            e = F.pad(energy, (0, pad)).view(n_rows, L)
            cnt = F.pad(torch.ones(M, dtype=e.dtype, device=e.device), (0, pad)).view(n_rows, L)
            n = cnt.sum(0)
            score = torch.where(n > 0, e.sum(0) / n.clamp_min(1), torch.full_like(n, -1.0))
            best = int(score.argmax())
            if not return_peak_z:
                return best
            valid = score[n > 0]
            med = valid.median()
            mad = (valid - med).abs().median() * 1.4826 + 1e-12
            return best, float((score[best] - med) / mad)

    # Sync is only trusted when the peak is clearly real; otherwise the original grid
    # (offset 0) is used. Calibrated on GTZAN test songs: clean clips gave peak_z <= 8.0,
    # watermarked clips of 3 s or more gave peak_z >= 6.8 (>= 9.8 from 5 s).
    SYNC_MIN_Z    = 9.0
    SYNC_MIN_SECS = 3.0

    # Speed search: range covered, how many candidates are checked, and when one is believed.
    # Calibrated on 60 GTZAN validation songs: clean clips never passed peak_z 7.5, and the
    # lowest correct speed scored well above 12.
    SPEED_MIN        = 0.85
    SPEED_MAX        = 1.15
    SPEED_TOP_K      = 5
    SPEED_MIN_SECS   = 5.0
    SPEED_MIN_PEAK_Z = 12.0

    def sync_offset(self, wav: torch.Tensor):
        """(offset to use, peak_z). Falls back to offset 0 when the sync peak is not convincing."""
        if wav.shape[-1] < self.SYNC_MIN_SECS * self.cfg.SAMPLE_RATE:
            return 0, None
        offset, peak_z = self.find_offset(wav, return_peak_z=True)
        if peak_z is None or peak_z < self.SYNC_MIN_Z:
            return 0, peak_z
        return offset, peak_z

    def speed_candidates(self, wav: torch.Tensor, top_k: int = None) -> list:
        """Likely speed changes of a file, best first, as [(speed, comb_z), ...].

        The same watermark repeats every SEGMENT_LEN samples, so a file played s times faster
        repeats every SEGMENT_LEN / s samples. That shows up as peaks in the autocorrelation
        of the whitened audio at multiples of the period. Needs neither the key nor a search
        over thousands of speeds; find_speed() then checks each candidate with the carriers."""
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

            def comb(periods, harmonics):
                idx = (periods.unsqueeze(1) * harmonics).round().long()
                return r[idx.clamp_max(N - 1)].where(idx < N, torch.zeros(())).sum(1)

            # Coarse: a fine grid of periods, using only the first few repeats
            lo, hi = L / self.SPEED_MAX, L / self.SPEED_MIN
            grid = torch.arange(lo, hi, 0.25, dtype=torch.float64)
            s = comb(grid, torch.arange(1, 5, dtype=torch.float64))
            med = s.median()
            mad = (s - med).abs().median() * 1.4826 + 1e-12
            scores = (s - med) / mad

            # Refine each distinct peak using every repeat the file contains
            top_k = top_k or self.SPEED_TOP_K
            harmonics = torch.arange(1, max(2, int(N / lo)) + 1, dtype=torch.float64)
            step = 0.5 / harmonics[-1]
            out, used = [], []
            for i in scores.argsort(descending=True).tolist():
                p = float(grid[i])
                if any(abs(p - u) < 3.0 for u in used):
                    continue
                used.append(p)
                fine = torch.arange(p - 0.5, p + 0.5 + step, step, dtype=torch.float64)
                p = float(fine[int(comb(fine, harmonics).argmax())])
                out.append((L / p, float(scores[i])))
                if len(out) == top_k:
                    break
        return out

    def find_speed(self, wav: torch.Tensor):
        """(speed, peak_z) of the best candidate confirmed by the carriers, or (None, best_z)."""
        if wav.shape[-1] < self.SPEED_MIN_SECS * self.cfg.SAMPLE_RATE:
            return None, None
        best_speed, best_z = None, -1e9
        for speed, _ in self.speed_candidates(wav):
            _, peak_z = self.find_offset(undo_speed(wav, speed), return_peak_z=True)
            if peak_z is not None and peak_z > best_z:
                best_speed, best_z = speed, peak_z
        if best_speed is None:
            return None, None
        return (best_speed if best_z >= self.SPEED_MIN_PEAK_Z else None), best_z

    def detect(self, audio_path: str, presence_threshold: float = 0.5, sync: bool = True,
               speed_search: bool = True) -> dict:
        """sync=False skips the offset search (the original behaviour, kept for comparison).

        If nothing is found, the speed search looks for a watermark in a sped-up or slowed-down
        file. Files read normally never reach it, so it costs nothing on them."""
        wav    = self._load_wav(audio_path)
        result = self._read(wav, presence_threshold, sync)
        if result.get('detected') or not (sync and speed_search):
            return result
        speed, _ = self.find_speed(wav)
        if speed is None:
            return result
        fixed = self._read(undo_speed(wav, speed), presence_threshold, True)
        if fixed.get('detected'):
            fixed['speed'] = speed
            return fixed
        return result

    def _read(self, wav: torch.Tensor, presence_threshold: float, sync: bool) -> dict:
        seg_len = self.cfg.SEGMENT_LEN
        offset, peak_z = self.sync_offset(wav) if sync else (0, None)
        wav     = wav[:, offset:]
        all_probs, all_pres = [], []

        with torch.no_grad():
            for i in range(wav.shape[-1] // seg_len):
                seg = wav[:, i*seg_len:(i+1)*seg_len].unsqueeze(0).to(self.device)
                bit_logits, pres_logit = self.decoder.forward_full(seg)
                all_probs.append(torch.sigmoid(bit_logits).cpu())
                all_pres.append(torch.sigmoid(pres_logit).cpu())

        if not all_probs:
            return {'detected': False, 'reason': 'Audio too short'}

        presence = float(torch.cat(all_pres).mean())
        if presence < presence_threshold:
            return {
                'detected': False,
                'presence': presence,
                'offset':   offset,
                'sync_peak_z': peak_z,
                'reason':   f'No watermark found (presence score {presence:.2f})',
            }

        avg_probs = torch.stack(all_probs).mean(0).squeeze()
        pred_bits = (avg_probs >= 0.5).int()
        return {
            'detected':   True,
            'presence':   presence,
            'offset':     offset,
            'sync_peak_z': peak_z,
            'owner_id':   self._bits_to_id(pred_bits),
            'bit_probs':  avg_probs.tolist(),
            'pred_bits':  pred_bits.tolist(),
            'confidence': float(torch.abs(avg_probs - 0.5).mean() * 2),
        }

    def verify(self, audio_path: str, expected_owner_id: int, hamming_threshold: int = 3) -> dict:
        result = self.detect(audio_path)
        if not result.get('detected'):
            return {'verified': False, **result}
        expected_bits = self._id_to_bits(expected_owner_id).int().tolist()
        hamming = sum(a != b for a, b in zip(result['pred_bits'], expected_bits))
        return {
            'verified':             hamming <= hamming_threshold,
            'hamming_dist':         hamming,
            'ber':                  hamming / self.cfg.NUM_BITS,
            'owner_id_detected':    result['owner_id'],
            'owner_id_expected':    expected_owner_id,
            'confidence':           result['confidence'],
            'bit_probs':            result['bit_probs'],
            'offset':               result['offset'],
            'sync_peak_z':          result['sync_peak_z'],
            'speed':                result.get('speed'),
        }

    def attack_and_detect(self, audio_path: str, expected_owner_id: int, attacks=None,
                          presence_threshold: float = 0.5, hamming_threshold: int = 3) -> dict:
        """Attack the uploaded file AS IT IS (no new watermark is embedded), then run the detector.

        Answers: does this file carry a watermark, whose is it, and does it survive each attack?
        Returns {attack_name: {...}}, or {} if the audio is shorter than one segment."""
        wav     = self._load_wav(audio_path)
        wav     = wav[:, self.sync_offset(wav)[0]:]                    # re-sync if the file was trimmed
        seg_len = self.cfg.SEGMENT_LEN
        n_segs  = wav.shape[-1] // seg_len
        if n_segs == 0:
            return {}
        expected = self._id_to_bits(expected_owner_id).int()
        results  = {}
        with torch.no_grad():
            for attack_name in (attacks or AttackLayer.ATTACKS):
                probs, pres = [], []
                for i in range(n_segs):
                    seg = wav[:, i*seg_len:(i+1)*seg_len].unsqueeze(0).to(self.device)
                    attacked = self.attack.apply_attack(seg, attack_name)
                    bit_logits, pres_logit = self.decoder.forward_full(attacked)
                    probs.append(torch.sigmoid(bit_logits).cpu())
                    pres.append(torch.sigmoid(pres_logit).cpu())
                presence  = float(torch.cat(pres).mean())
                avg_probs = torch.cat(probs).mean(0)
                pred_bits = (avg_probs >= 0.5).int()
                found     = presence >= presence_threshold
                hamming   = int((pred_bits != expected).sum())
                results[attack_name] = {
                    'presence':           presence,
                    'watermark_found':    bool(found),
                    'owner_id_detected':  self._bits_to_id(pred_bits) if found else None,
                    'hamming_dist':       hamming if found else None,
                    'ownership_verified': bool(found and hamming <= hamming_threshold),
                }
        return results

    def robustness_test(self, audio_path: str, owner_id: int) -> dict:
        wav     = self._load_wav(audio_path)
        payload = self._id_to_bits(owner_id).to(self.device)
        seg_len = self.cfg.SEGMENT_LEN
        results = {}

        with torch.no_grad():
            segments_wm = []
            for i in range(wav.shape[-1] // seg_len):
                seg = wav[:, i*seg_len:(i+1)*seg_len].unsqueeze(0).to(self.device)
                segments_wm.append(self.encoder(seg, payload.unsqueeze(0)))

            if not segments_wm:
                return {}

            for attack_name in AttackLayer.ATTACKS:
                bit_errors, snrs = [], []
                for j, seg_wm in enumerate(segments_wm):
                    orig_seg  = wav[:, j*seg_len:(j+1)*seg_len].unsqueeze(0).to(self.device)
                    attacked  = self.attack.apply_attack(seg_wm, attack_name)
                    decoded   = self.decoder(attacked)
                    pred_bits = (decoded >= 0.5).float()
                    ber       = (pred_bits != payload.unsqueeze(0)).float().mean().item()
                    noise     = seg_wm - orig_seg
                    s_pow     = orig_seg.pow(2).mean() + 1e-8
                    n_pow     = noise.pow(2).mean()    + 1e-8
                    snr       = 10 * math.log10((s_pow / n_pow).item())
                    bit_errors.append(ber)
                    snrs.append(snr)
                results[attack_name] = {
                    'ber': float(sum(bit_errors) / len(bit_errors)),
                    'snr': float(sum(snrs) / len(snrs)),
                    'acc': float(1 - sum(bit_errors) / len(bit_errors)),
                }
        return results


def load_system(checkpoint_path: str = None, key: bytes = None) -> tuple:
    """key=None uses load_key(). Pass bytes to run with a specific key."""
    cfg     = Config()
    device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    meta    = {'loaded': False, 'epoch': None, 'val_ber': None}

    ckpt_path = checkpoint_path or os.path.join(cfg.CHECKPOINT_DIR, 'best_model.pt')
    ckpt = None
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        cfg.CHANNELS = int(ckpt.get('channels', cfg.CHANNELS))   # width used at training time

    encoder = WatermarkEncoder(cfg.NUM_BITS, cfg.CHANNELS).to(device)
    decoder = WatermarkDecoder(cfg.NUM_BITS, cfg.CHANNELS).to(device)
    if ckpt is not None:
        encoder.load_state_dict(ckpt['encoder'])
        decoder.load_state_dict(ckpt['decoder'])
        meta = {'loaded': True, 'epoch': ckpt.get('epoch'), 'val_ber': ckpt.get('val_ber')}

    # Replace the public training carriers. This must stay after load_state_dict,
    # which would otherwise put the public ones back.
    key = key or load_key()
    carriers = make_carriers(cfg.NUM_BITS, cfg.SEGMENT_LEN, cfg.SAMPLE_RATE, key=key).to(device)
    encoder.carriers.copy_(carriers)
    decoder.carriers.copy_(carriers)
    meta['key_id'] = key_id(key)

    system = AudioWatermarkSystem(encoder, decoder, cfg, device)
    return system, cfg, device, meta
