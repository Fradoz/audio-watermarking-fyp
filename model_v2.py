import os, math, random
import torch
import torch.nn as nn
import torchaudio.transforms as T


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


class WatermarkEncoder(nn.Module):
    def __init__(self, num_bits: int, channels: int = 64):
        super().__init__()
        self.num_bits = num_bits
        C = channels
        self.enc1 = ConvBlock(1,   C,   kernel=15)
        self.enc2 = ConvBlock(C,   C*2, kernel=9,  dilation=2)
        self.enc3 = ConvBlock(C*2, C*4, kernel=5,  dilation=4)
        self.enc4 = ConvBlock(C*4, C*8, kernel=3,  dilation=8)
        self.payload_proj = nn.Linear(num_bits, C * 8)
        self.dec4 = ConvBlock(C*8, C*4, kernel=3)
        self.dec3 = ConvBlock(C*8, C*2, kernel=5)
        self.dec2 = ConvBlock(C*4, C,   kernel=9)
        self.dec1 = ConvBlock(C*2, C,   kernel=15)
        self.out_conv  = nn.Conv1d(C, 1, kernel_size=1)
        self.out_scale = 0.1

    def forward(self, audio, payload):
        e1 = self.enc1(audio)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        p  = self.payload_proj(payload).unsqueeze(-1)
        latent = e4 + p
        d4 = self.dec4(latent)
        d3 = self.dec3(torch.cat([d4, e3], dim=1))
        d2 = self.dec2(torch.cat([d3, e2], dim=1))
        d1 = self.dec1(torch.cat([d2, e1], dim=1))
        delta = torch.tanh(self.out_conv(d1)) * self.out_scale
        return torch.clamp(audio + delta, -1.0, 1.0)


class WatermarkDecoder(nn.Module):
    """Reads the payload bits AND says whether a watermark is present at all.

    forward()       -> bit probabilities (same as the old decoder, so old code works)
    forward_full()  -> (bit_logits, presence_logit)   used by training and detect()
    """
    def __init__(self, num_bits: int, channels: int = 64):
        super().__init__()
        C = channels
        self.feature_net = nn.Sequential(
            ConvBlock(1,   C,   kernel=15, dilation=1),
            ConvBlock(C,   C,   kernel=9,  dilation=2),
            ConvBlock(C,   C*2, kernel=5,  dilation=4),
            ConvBlock(C*2, C*2, kernel=3,  dilation=8),
            ConvBlock(C*2, C*4, kernel=3,  dilation=16),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.body = nn.Sequential(
            nn.Flatten(),
            nn.Linear(C * 4, C * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )
        self.bit_head      = nn.Linear(C * 2, num_bits)
        self.presence_head = nn.Linear(C * 2, 1)

    def forward_full(self, audio):
        h = self.body(self.pool(self.feature_net(audio)))
        return self.bit_head(h), self.presence_head(h).squeeze(-1)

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
        data, sr = sf.read(str(audio_path))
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

    def detect(self, audio_path: str, presence_threshold: float = 0.5) -> dict:
        wav     = self._load_wav(audio_path)
        seg_len = self.cfg.SEGMENT_LEN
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
                'reason':   f'No watermark found (presence score {presence:.2f})',
            }

        avg_probs = torch.stack(all_probs).mean(0).squeeze()
        pred_bits = (avg_probs >= 0.5).int()
        return {
            'detected':   True,
            'presence':   presence,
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
        }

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


def load_system(checkpoint_path: str = None) -> tuple:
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

    system = AudioWatermarkSystem(encoder, decoder, cfg, device)
    return system, cfg, device, meta
