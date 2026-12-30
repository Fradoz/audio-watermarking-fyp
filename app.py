import os
import io
import json
import math
import tempfile
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch
import torchaudio

from model import load_system, AttackLayer, Config, image_to_bits, bits_to_image

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AudioSeal Dashboard",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  [data-testid="stSidebar"] { background: #1A2744; }
  [data-testid="stSidebar"] * { color: #E8EEF7 !important; }
  .metric-card {
    background: #f0f4ff; border-radius: 12px; padding: 16px 20px;
    border-left: 4px solid #1A5276; margin-bottom: 8px;
  }
  .status-ok  { color: #1E8449; font-weight: 700; }
  .status-bad { color: #C0392B; font-weight: 700; }
  .status-warn{ color: #D68910; font-weight: 700; }
  h1, h2, h3 { color: #1A2744; }
  .stAlert { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


# ── Cached model loader ────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model...")
def get_system():
    return load_system()


# ── Helpers ────────────────────────────────────────────────────────────────────
def wav_bytes(tensor: torch.Tensor, sr: int) -> bytes:
    import soundfile as sf
    import io as _io
    buf = _io.BytesIO()
    data = tensor.squeeze(0).numpy()
    sf.write(buf, data, sr, format='WAV', subtype='PCM_16')
    buf.seek(0)
    return buf.read()


def waveform_fig(original: torch.Tensor, watermarked: torch.Tensor = None, sr: int = 16000):
    fig, axes = plt.subplots(1 if watermarked is None else 2, 1, figsize=(10, 3 if watermarked is None else 5))
    if watermarked is None:
        axes = [axes]
    t = np.arange(original.shape[-1]) / sr
    axes[0].plot(t, original.squeeze().numpy(), color="#1A5276", lw=0.6)
    axes[0].set_title("Original Audio", fontsize=10)
    axes[0].set_xlabel("Time (s)"); axes[0].set_ylabel("Amplitude")
    axes[0].set_facecolor("#F4F6F7")
    if watermarked is not None:
        axes[1].plot(t, watermarked.squeeze().numpy(), color="#1E8449", lw=0.6)
        axes[1].set_title("Watermarked Audio", fontsize=10)
        axes[1].set_xlabel("Time (s)"); axes[1].set_ylabel("Amplitude")
        axes[1].set_facecolor("#F4F6F7")
    plt.tight_layout()
    return fig


def snr_db(original: torch.Tensor, watermarked: torch.Tensor) -> float:
    noise = watermarked - original
    s_pow = original.pow(2).mean() + 1e-8
    n_pow = noise.pow(2).mean()    + 1e-8
    return 10 * math.log10((s_pow / n_pow).item())


def load_history() -> dict | None:
    path = os.path.join("./results", "training_history.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


# ── NEW: Spectrogram helpers ───────────────────────────────────────────────────
def compute_mel_spectrogram(waveform: torch.Tensor, sr: int = 16000):
    """Return a mel-spectrogram in dB as a numpy array."""
    transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr, n_fft=512, hop_length=128, n_mels=64
    )
    mel = transform(waveform.unsqueeze(0) if waveform.dim() == 1 else waveform)
    mel_db = torchaudio.transforms.AmplitudeToDB()(mel)
    return mel_db.squeeze().numpy()


def spectrogram_comparison_fig(orig: torch.Tensor, wm: torch.Tensor, sr: int = 16000):
    """Three-panel figure: original / watermarked / difference spectrogram."""
    orig_1ch = orig.squeeze()
    wm_1ch   = wm.squeeze()
    diff_1ch = (wm_1ch - orig_1ch)

    S_orig = compute_mel_spectrogram(orig_1ch, sr)
    S_wm   = compute_mel_spectrogram(wm_1ch,  sr)
    S_diff = compute_mel_spectrogram(diff_1ch, sr)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Mel-Spectrogram Analysis", fontsize=13, fontweight="bold")

    vmin = min(S_orig.min(), S_wm.min())
    vmax = max(S_orig.max(), S_wm.max())

    im0 = axes[0].imshow(S_orig, aspect="auto", origin="lower", cmap="magma",
                         vmin=vmin, vmax=vmax)
    axes[0].set_title("Original", fontsize=11)
    axes[0].set_xlabel("Time frame"); axes[0].set_ylabel("Mel bin")
    plt.colorbar(im0, ax=axes[0], label="dB")

    im1 = axes[1].imshow(S_wm, aspect="auto", origin="lower", cmap="magma",
                         vmin=vmin, vmax=vmax)
    axes[1].set_title("Watermarked", fontsize=11)
    axes[1].set_xlabel("Time frame"); axes[1].set_ylabel("Mel bin")
    plt.colorbar(im1, ax=axes[1], label="dB")

    # Difference — use diverging colormap centred at 0
    abs_max = max(abs(S_diff.min()), abs(S_diff.max())) + 1e-6
    im2 = axes[2].imshow(S_diff, aspect="auto", origin="lower", cmap="RdBu_r",
                         vmin=-abs_max, vmax=abs_max)
    axes[2].set_title("Difference (watermark pattern)", fontsize=11)
    axes[2].set_xlabel("Time frame"); axes[2].set_ylabel("Mel bin")
    plt.colorbar(im2, ax=axes[2], label="ΔdB")

    plt.tight_layout()
    return fig, S_diff


# ── Sidebar navigation ─────────────────────────────────────────────────────────
st.sidebar.markdown("""
<div style="text-align:center; padding:16px 0 8px">
  <span style="font-size:36px">🎵</span>
  <h2 style="margin:4px 0; font-size:18px; color:#A9DFBF">AudioSeal</h2>
  <p style="margin:0; font-size:12px; color:#AED6F1">Digital Copyright Protection</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "🔒 Embed Watermark",
        "🔍 Detect / Verify",
        "📊 Training Metrics",
        "⚔️ Robustness Test",
        "🔬 Spectrogram Analysis",   # NEW PAGE 6
        "🖼️ Logo Watermark",          # NEW PAGE 7
    ],
    label_visibility="collapsed",
)

st.sidebar.divider()

# Model status
system, cfg, device, meta = get_system()
if meta["loaded"]:
    st.sidebar.success(f"✅ Model loaded\nEpoch {meta['epoch']} · BER {meta['val_ber']:.4f}")
else:
    st.sidebar.warning("⚠️ No checkpoint found\nRun the notebook to train first.")

st.sidebar.caption(f"Device: `{device}` · Bits: `{cfg.NUM_BITS}`")


# ══════════════════════════════════════════════════════════════════════════════
# HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown("""
    <div style="background:#1A5276;padding:28px;border-radius:14px;margin-bottom:20px">
      <h1 style="color:white;margin:0;font-size:28px">🎵 AudioSeal — Audio Watermarking Dashboard</h1>
      <p style="color:#AED6F1;margin:8px 0 0">Machine Learning Based Audio Watermarking for Digital Copyright Protection &nbsp;|&nbsp; FYP Project</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Sample Rate", f"{cfg.SAMPLE_RATE // 1000}k Hz")
    with col2:
        st.metric("Payload Bits", cfg.NUM_BITS)
    with col3:
        st.metric("Segment Length", f"{cfg.SEGMENT_SECS}s")
    with col4:
        model_status = "Ready" if meta["loaded"] else "Not Trained"
        st.metric("Model Status", model_status)

    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("🏗️ Architecture")
        st.markdown("""
| Component | Role |
|-----------|------|
| **Encoder** (Generator) | Embeds invisible watermark into audio using U-Net CNN |
| **Decoder** (Detector) | Extracts watermark bits from audio (even after attacks) |
| **Discriminator** | Adversarial training — keeps watermark imperceptible |
| **Attack Layer** | Simulates 8 real-world degradations for robustness |
        """)

    with c2:
        st.subheader("🚀 How to Use")
        st.markdown("""
1. **Train the model** by running the Jupyter notebook (`audioseal_ml_pipeline.ipynb`)
2. **Embed** — upload a `.wav` file and assign an Owner ID
3. **Detect/Verify** — upload any audio to check for watermarks
4. **Robustness** — simulate 8 attacks and measure detection accuracy
5. **Spectrogram** — visually inspect WHERE the watermark sits in frequency space
6. **Logo Watermark** — embed an 8×8 binary logo image as the watermark payload
        """)

    st.divider()
    st.subheader("⚙️ Current Configuration")
    cfg_data = {
        "Sample Rate": cfg.SAMPLE_RATE,
        "Segment Length (samples)": cfg.SEGMENT_LEN,
        "Payload Bits": cfg.NUM_BITS,
        "CNN Channels": cfg.CHANNELS,
        "λ Reconstruction": cfg.LAMBDA_RECON,
        "λ Bit Accuracy": cfg.LAMBDA_BITS,
        "λ Adversarial": cfg.LAMBDA_ADV,
        "Checkpoint Dir": cfg.CHECKPOINT_DIR,
        "Results Dir": cfg.RESULTS_DIR,
    }
    st.table(cfg_data)


# ══════════════════════════════════════════════════════════════════════════════
# EMBED WATERMARK
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔒 Embed Watermark":
    st.title("🔒 Embed Watermark")
    st.caption("Upload an audio file and embed an invisible ownership watermark.")

    if not meta["loaded"]:
        st.error("No trained model found. Train the model first by running the notebook.")
        st.stop()

    col_upload, col_settings = st.columns([2, 1])

    with col_upload:
        uploaded = st.file_uploader("Upload Audio File", type=["wav"], key="embed_upload")

    with col_settings:
        owner_id = st.number_input("Owner ID", min_value=0, max_value=2**cfg.NUM_BITS - 1,
                                   value=2024, step=1,
                                   help=f"Integer 0–{2**cfg.NUM_BITS - 1} encoded as {cfg.NUM_BITS} bits")
        st.caption(f"Binary: `{format(int(owner_id), f'0{cfg.NUM_BITS}b')}`")

    if uploaded:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        st.audio(uploaded, format="audio/wav")

        if st.button("🔒 Embed Watermark", type="primary", use_container_width=True):
            with st.spinner("Embedding watermark..."):
                try:
                    wm_tensor, orig_tensor = system.embed(tmp_path, int(owner_id))

                    snr = snr_db(orig_tensor, wm_tensor)
                    delta = (wm_tensor - orig_tensor).abs().max().item()

                    st.success("Watermark embedded successfully!")

                    m1, m2, m3 = st.columns(3)
                    m1.metric("SNR", f"{snr:.2f} dB", delta=f"{'✅ Good' if snr > 25 else '⚠️ Low'}")
                    m2.metric("Max Perturbation", f"{delta:.5f}")
                    m3.metric("Owner ID", int(owner_id))

                    st.subheader("Waveform Comparison")
                    fig = waveform_fig(orig_tensor, wm_tensor, cfg.SAMPLE_RATE)
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

                    st.subheader("Watermarked Audio")
                    wm_bytes = wav_bytes(wm_tensor, cfg.SAMPLE_RATE)
                    st.audio(wm_bytes, format="audio/wav")
                    st.download_button(
                        "⬇️ Download Watermarked Audio",
                        data=wm_bytes,
                        file_name=f"watermarked_{uploaded.name}",
                        mime="audio/wav",
                        use_container_width=True,
                    )
                except Exception as e:
                    st.error(f"Error during embedding: {e}")
                finally:
                    os.unlink(tmp_path)


# ══════════════════════════════════════════════════════════════════════════════
# DETECT / VERIFY
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Detect / Verify":
    st.title("🔍 Detect / Verify Watermark")
    st.caption("Upload audio to detect watermarks or verify ownership.")

    if not meta["loaded"]:
        st.error("No trained model found. Train the model first by running the notebook.")
        st.stop()

    tab_detect, tab_verify = st.tabs(["🔎 Auto Detect", "✅ Verify Ownership"])

    with tab_detect:
        uploaded_d = st.file_uploader("Upload Audio to Detect", type=["wav"], key="detect_upload")
        if uploaded_d:
            st.audio(uploaded_d, format="audio/wav")
            if st.button("🔎 Run Detection", type="primary", use_container_width=True):
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp.write(uploaded_d.getvalue())
                    tmp_path = tmp.name
                try:
                    with st.spinner("Detecting watermark..."):
                        result = system.detect(tmp_path)

                    if result.get("detected"):
                        st.success("Watermark detected!")
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Detected Owner ID", result["owner_id"])
                        c2.metric("Confidence", f"{result['confidence']*100:.1f}%")
                        c3.metric("Segments Processed", len(result["bit_probs"]) if isinstance(result["bit_probs"], list) else "—")

                        st.subheader("Bit Probabilities")
                        probs = np.array(result["bit_probs"])
                        bits  = np.array(result["pred_bits"])
                        fig, ax = plt.subplots(figsize=(12, 3))
                        colors  = ["#2ECC71" if p >= 0.5 else "#E74C3C" for p in probs]
                        ax.bar(range(cfg.NUM_BITS), probs, color=colors, edgecolor="white")
                        ax.axhline(0.5, color="#1A5276", ls="--", lw=1.5, label="Decision boundary (0.5)")
                        ax.set_xlabel("Bit Index"); ax.set_ylabel("P(bit = 1)")
                        ax.set_title(f"Decoded Payload  ·  Owner ID = {result['owner_id']}")
                        ax.set_facecolor("#F8F9FA"); ax.legend(); ax.set_ylim(0, 1)
                        for i, (p, b) in enumerate(zip(probs, bits)):
                            ax.text(i, p + 0.03, str(b), ha="center", fontsize=8, fontweight="bold")
                        plt.tight_layout()
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                    else:
                        st.warning(f"Could not detect watermark: {result.get('reason', 'Unknown error')}")
                except Exception as e:
                    st.error(f"Detection error: {e}")
                finally:
                    os.unlink(tmp_path)

    with tab_verify:
        col_v1, col_v2 = st.columns([2, 1])
        with col_v1:
            uploaded_v = st.file_uploader("Upload Audio to Verify", type=["wav"], key="verify_upload")
        with col_v2:
            expected_id = st.number_input("Claimed Owner ID", min_value=0,
                                          max_value=2**cfg.NUM_BITS - 1, value=2024, step=1)
            hamming_thr = st.slider("Hamming Threshold", 0, cfg.NUM_BITS, 3,
                                    help="Max bit errors allowed to confirm ownership")

        if uploaded_v:
            st.audio(uploaded_v, format="audio/wav")
            if st.button("✅ Verify Ownership", type="primary", use_container_width=True):
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp.write(uploaded_v.getvalue())
                    tmp_path = tmp.name
                try:
                    with st.spinner("Verifying..."):
                        result = system.verify(tmp_path, int(expected_id), hamming_thr)

                    verdict = result.get("verified", False)
                    if verdict:
                        st.success(f"✅ Ownership VERIFIED — Owner ID {expected_id} matches!")
                    else:
                        st.error(f"❌ Ownership NOT VERIFIED — detected ID {result.get('owner_id_detected', '?')}")

                    if "hamming_dist" in result:
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Expected ID", result["owner_id_expected"])
                        c2.metric("Detected ID",  result["owner_id_detected"])
                        c3.metric("Hamming Distance", result["hamming_dist"],
                                  delta=f"{'✅' if result['hamming_dist'] <= hamming_thr else '❌'}")
                        c4.metric("BER", f"{result['ber']:.4f}")

                        probs    = np.array(result["bit_probs"])
                        expected = [(int(expected_id) >> i) & 1 for i in range(cfg.NUM_BITS)]
                        pred     = (probs >= 0.5).astype(int)
                        match    = (pred == expected)

                        fig, ax = plt.subplots(figsize=(12, 3))
                        bar_colors = ["#2ECC71" if m else "#E74C3C" for m in match]
                        ax.bar(range(cfg.NUM_BITS), probs, color=bar_colors, edgecolor="white", alpha=0.8)
                        ax.plot(range(cfg.NUM_BITS), expected, "s--", color="#1A5276",
                                label="Expected bits", ms=7, lw=1.5)
                        ax.axhline(0.5, color="gray", ls=":", lw=1)
                        ax.set_xlabel("Bit Index"); ax.set_ylabel("P(bit=1)")
                        ax.set_title("Bit-level Comparison  (green = match, red = mismatch)")
                        ax.set_facecolor("#F8F9FA"); ax.legend(); ax.set_ylim(-0.1, 1.15)
                        plt.tight_layout()
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                except Exception as e:
                    st.error(f"Verification error: {e}")
                finally:
                    os.unlink(tmp_path)


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING METRICS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Training Metrics":
    st.title("📊 Training Metrics")
    st.caption("Training history — run the notebook and save `results/training_history.json` to view charts here.")

    history = load_history()

    if history is None:
        st.warning(
            "No `results/training_history.json` found. "
            "Add the following snippet at the end of your training loop in the notebook to export history:"
        )
        st.code("""
import json, os
with open(os.path.join(cfg.RESULTS_DIR, 'training_history.json'), 'w') as f:
    json.dump(history, f)
print('✅  Training history saved → results/training_history.json')
        """, language="python")

        results_dir = "./results"
        if os.path.exists(os.path.join(results_dir, "training_curves.png")):
            st.subheader("Training Curves (from last run)")
            st.image(os.path.join(results_dir, "training_curves.png"), use_container_width=True)
        if os.path.exists(os.path.join(results_dir, "robustness_eval.png")):
            st.subheader("Robustness Evaluation (from last run)")
            st.image(os.path.join(results_dir, "robustness_eval.png"), use_container_width=True)
        if os.path.exists(os.path.join(results_dir, "final_results.png")):
            st.subheader("Final Results (from last run)")
            st.image(os.path.join(results_dir, "final_results.png"), use_container_width=True)
        st.stop()

    epochs = list(range(1, len(history["train_loss"]) + 1))
    best_ep = int(np.argmin(history["val_ber"])) + 1

    final_ber = history["val_ber"][-1]
    best_ber  = min(history["val_ber"])
    final_snr = history["val_snr"][-1] if "val_snr" in history else None

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Epochs", len(epochs))
    c2.metric("Best Val BER", f"{best_ber:.4f}", delta=f"Epoch {best_ep}")
    c3.metric("Final Val BER", f"{final_ber:.4f}")
    if final_snr:
        c4.metric("Final SNR", f"{final_snr:.2f} dB")

    st.divider()

    BLUE  = "#1A5276"; GREEN = "#1E8449"; RED = "#C0392B"
    AMBER = "#D68910"; PURPLE= "#7D3C98"; TEAL = "#0E6655"

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("AudioSeal Training Curves", fontsize=15, fontweight="bold")
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    def styled_ax(ax, title, ylabel):
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=9); ax.set_ylabel(ylabel, fontsize=9)
        ax.set_facecolor("#F8F9FA"); ax.grid(True, ls="--", alpha=0.4); ax.legend(fontsize=8)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(epochs, history["train_loss"], color=BLUE, lw=2, label="Train")
    ax1.plot(epochs, history["val_loss"],   color=RED,  lw=2, ls="--", label="Val")
    ax1.axvline(best_ep, color="gray", ls=":", alpha=0.7, label=f"Best (ep {best_ep})")
    styled_ax(ax1, "1. Total Loss", "Loss")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(epochs, history["train_ber"], color=BLUE, lw=2, label="Train BER")
    ax2.plot(epochs, history["val_ber"],   color=RED,  lw=2, ls="--", label="Val BER")
    ax2.axhline(0.05, color="gray", ls=":", alpha=0.6, label="Target 5% BER")
    styled_ax(ax2, "2. Bit Error Rate", "BER")

    if "val_snr" in history:
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.plot(epochs, history["train_snr"], color=GREEN, lw=2, label="Train SNR")
        ax3.plot(epochs, history["val_snr"],   color=TEAL,  lw=2, ls="--", label="Val SNR")
        ax3.axhline(30, color="gray", ls=":", alpha=0.6, label="Target 30 dB")
        styled_ax(ax3, "3. SNR (dB)", "SNR dB")

    if "loss_recon" in history:
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.plot(epochs, history["loss_recon"], color=BLUE,  lw=2, label="Reconstruction")
        ax4.plot(epochs, history["loss_bits"],  color=GREEN, lw=2, label="Bit accuracy")
        ax4.plot(epochs, history["loss_adv"],   color=AMBER, lw=2, label="Adversarial")
        styled_ax(ax4, "4. Loss Components", "Component Loss")

    if "disc_loss" in history:
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.plot(epochs, history["disc_loss"], color=PURPLE, lw=2, label="Discriminator")
        ax5.axhline(0.693, color="gray", ls=":", alpha=0.6, label="Nash eq. (ln2)")
        styled_ax(ax5, "5. Discriminator Loss", "Loss")

    ax6 = fig.add_subplot(gs[1, 2])
    milestones = sorted(set(max(1, min(m, len(epochs))) for m in [
        1, len(epochs)//4, len(epochs)//2, 3*len(epochs)//4, best_ep, len(epochs)
    ]))
    bers_at = [history["val_ber"][m-1] for m in milestones]
    bar_clr = ["#E74C3C" if b > 0.2 else "#F39C12" if b > 0.1 else "#2ECC71" for b in bers_at]
    bars    = ax6.bar([str(m) for m in milestones], bers_at, color=bar_clr, edgecolor="white")
    ax6.axhline(0.05, color="gray", ls=":", alpha=0.7, label="5% target")
    ax6.set_xlabel("Epoch"); ax6.set_ylabel("Val BER")
    ax6.set_title("6. Val BER at Key Epochs", fontsize=11, fontweight="bold")
    ax6.set_facecolor("#F8F9FA"); ax6.grid(True, ls="--", alpha=0.4, axis="y"); ax6.legend(fontsize=8)
    for bar, v in zip(bars, bers_at):
        ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                 f"{v:.3f}", ha="center", fontsize=8)

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    with st.expander("📋 Raw Training Data"):
        import pandas as pd
        df = pd.DataFrame({
            "Epoch":       epochs,
            "Train Loss":  history["train_loss"],
            "Val Loss":    history["val_loss"],
            "Train BER":   history["train_ber"],
            "Val BER":     history["val_ber"],
        })
        if "val_snr" in history:
            df["Val SNR (dB)"] = history["val_snr"]
        st.dataframe(df, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# ROBUSTNESS TEST  (now with 8 attacks)
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⚔️ Robustness Test":
    st.title("⚔️ Robustness Testing")
    st.caption("Embed a watermark, then simulate real-world attacks and measure how well the decoder survives.")

    st.info(
        "**8 attack types** — 5 original + 3 new: "
        "`time_stretch` (tempo change), `pitch_shift` (semitone shift), `rerecording_sim` (room echo + noise)."
    )

    if not meta["loaded"]:
        st.error("No trained model found. Train the model first by running the notebook.")
        st.stop()

    col_up, col_cfg = st.columns([2, 1])
    with col_up:
        uploaded_r = st.file_uploader("Upload Audio File", type=["wav"], key="robust_upload")
    with col_cfg:
        owner_id_r = st.number_input("Owner ID", min_value=0,
                                     max_value=2**cfg.NUM_BITS - 1, value=2024, step=1, key="rob_id")
        attacks_sel = st.multiselect(
            "Attacks to test",
            AttackLayer.ATTACKS,
            default=AttackLayer.ATTACKS,
        )

    if uploaded_r and attacks_sel:
        st.audio(uploaded_r, format="audio/wav")
        if st.button("⚔️ Run Robustness Test", type="primary", use_container_width=True):
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(uploaded_r.getvalue())
                tmp_path = tmp.name
            try:
                with st.spinner("Running attack simulations..."):
                    all_results = system.robustness_test(tmp_path, int(owner_id_r))

                if not all_results:
                    st.error("Audio too short — need at least 1 second of audio.")
                    st.stop()

                results = {k: v for k, v in all_results.items() if k in attacks_sel}

                st.subheader("Results Summary")
                cols = st.columns(min(len(results), 4))
                for idx, (attack, metrics) in enumerate(results.items()):
                    ber = metrics["ber"]
                    acc = metrics["acc"] * 100
                    snr = metrics["snr"]
                    status = "✅" if ber < 0.05 else "⚠️" if ber < 0.15 else "❌"
                    cols[idx % 4].markdown(f"""
<div class="metric-card">
  <b>{status} {attack}</b><br>
  BER: <b>{ber:.4f}</b><br>
  Acc: <b>{acc:.1f}%</b><br>
  SNR: <b>{snr:.1f} dB</b>
</div>
""", unsafe_allow_html=True)

                st.divider()

                attack_names = list(results.keys())
                bers = [results[a]["ber"] for a in attack_names]
                snrs = [results[a]["snr"] for a in attack_names]

                fig, axes = plt.subplots(1, 2, figsize=(14, max(4, len(attack_names) * 0.7)))
                fig.suptitle("Robustness Evaluation — 8 Attacks", fontsize=13, fontweight="bold")

                palette = ["#2ECC71" if b < 0.05 else "#F39C12" if b < 0.15 else "#E74C3C" for b in bers]

                ax = axes[0]
                bars = ax.barh(attack_names, bers, color=palette, edgecolor="white", height=0.5)
                ax.axvline(0.05, color="#1A5276", ls="--", lw=1.5, label="5% BER target")
                ax.set_xlabel("Bit Error Rate (lower = better)")
                ax.set_title("BER per Attack", fontsize=11, fontweight="bold")
                ax.set_facecolor("#F8F9FA"); ax.legend(fontsize=9)
                ax.grid(True, ls="--", alpha=0.4, axis="x")
                for bar, v in zip(bars, bers):
                    ax.text(v + 0.002, bar.get_y() + bar.get_height()/2,
                            f"{v:.3f}", va="center", fontsize=9)

                ax2 = axes[1]
                ax2.barh(attack_names, snrs, color="#85C1E9", edgecolor="white", height=0.5)
                ax2.axvline(30, color="#1A5276", ls="--", lw=1.5, label="30 dB target")
                ax2.set_xlabel("SNR (dB) — higher = more imperceptible")
                ax2.set_title("SNR per Attack", fontsize=11, fontweight="bold")
                ax2.set_facecolor("#F8F9FA"); ax2.legend(fontsize=9)
                ax2.grid(True, ls="--", alpha=0.4, axis="x")
                for snr_val, y_pos in zip(snrs, range(len(snrs))):
                    ax2.text(snr_val + 0.3, y_pos, f"{snr_val:.1f} dB", va="center", fontsize=9)

                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

                mean_ber = np.mean(bers)
                mean_snr = np.mean(snrs)
                st.info(
                    f"**Mean BER across attacks:** {mean_ber:.4f}  ·  "
                    f"**Mean Accuracy:** {(1-mean_ber)*100:.1f}%  ·  "
                    f"**Mean SNR:** {mean_snr:.2f} dB"
                )

                # Comparison table vs literature
                st.subheader("📊 Comparison with Published Results")
                st.caption("Reference values from Chen et al. 2023 (WavMark) and Liu et al. 2024 (TimbreWM)")
                import pandas as pd
                comp_df = pd.DataFrame({
                    "System":       ["Your AudioSeal", "WavMark (Chen 2023)", "TimbreWM (Liu 2024)"],
                    "Mean BER":     [f"{mean_ber:.4f}", "~0.030", "~0.028"],
                    "Mean SNR (dB)":[f"{mean_snr:.2f}", "~38.0", "~35.0"],
                    "Attack types": [str(len(attack_names)), "5", "5"],
                    "Dataset":      ["Custom WAV", "FMA + LibriSpeech", "AudioSet"],
                })
                st.dataframe(comp_df, use_container_width=True)

            except Exception as e:
                st.error(f"Robustness test error: {e}")
            finally:
                os.unlink(tmp_path)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 6 — SPECTROGRAM ANALYSIS  (NEW)
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔬 Spectrogram Analysis":
    st.title("🔬 Spectrogram Analysis")
    st.caption(
        "Visually inspect WHERE the watermark sits in the frequency–time domain. "
        "The difference spectrogram reveals the hidden watermark pattern — proving the "
        "watermark exists even though it is inaudible."
    )

    if not meta["loaded"]:
        st.error("No trained model found. Train the model first by running the notebook.")
        st.stop()

    st.info(
        "**How to use this page:** Upload any `.wav` file + set an Owner ID, "
        "then click Analyse. You will see three spectrograms side-by-side: "
        "original, watermarked, and the difference heatmap."
    )

    col_up, col_id = st.columns([2, 1])
    with col_up:
        spec_file = st.file_uploader("Upload Audio File (.wav)", type=["wav"], key="spec_upload")
    with col_id:
        spec_owner = st.number_input("Owner ID", min_value=0,
                                     max_value=2**cfg.NUM_BITS - 1,
                                     value=2024, step=1, key="spec_id")
        analysis_mode = st.selectbox(
            "Analysis mode",
            ["Mel Spectrogram (64 mel bins)", "STFT Spectrogram (linear frequency)"],
        )

    if spec_file:
        st.audio(spec_file, format="audio/wav")

        if st.button("🔬 Analyse Spectrogram", type="primary", use_container_width=True):
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(spec_file.getvalue())
                tmp_path = tmp.name
            try:
                with st.spinner("Embedding and computing spectrograms..."):
                    wm_tensor, orig_tensor = system.embed(tmp_path, int(spec_owner))

                # ── Metrics ───────────────────────────────────────────────────
                snr_val  = snr_db(orig_tensor, wm_tensor)
                max_pert = (wm_tensor - orig_tensor).abs().max().item()
                mean_pert= (wm_tensor - orig_tensor).abs().mean().item()

                m1, m2, m3 = st.columns(3)
                m1.metric("SNR", f"{snr_val:.2f} dB",  delta="✅ Imperceptible" if snr_val > 25 else "⚠️ Audible")
                m2.metric("Max Perturbation",  f"{max_pert:.5f}")
                m3.metric("Mean Perturbation", f"{mean_pert:.6f}")

                st.divider()

                # ── Spectrogram plots ─────────────────────────────────────────
                orig_1ch = orig_tensor.squeeze()
                wm_1ch   = wm_tensor.squeeze()

                if "Mel" in analysis_mode:
                    fig, S_diff = spectrogram_comparison_fig(orig_1ch, wm_1ch, cfg.SAMPLE_RATE)
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

                    # Stats about where watermark energy concentrates
                    st.subheader("Watermark Energy Distribution")
                    abs_diff = np.abs(S_diff)
                    col_a, col_b, col_c = st.columns(3)
                    col_a.metric("Max |ΔdB|",  f"{abs_diff.max():.3f}")
                    col_b.metric("Mean |ΔdB|", f"{abs_diff.mean():.4f}")
                    col_c.metric("Std |ΔdB|",  f"{abs_diff.std():.4f}")

                    # Row-wise (frequency bin) energy
                    freq_energy = abs_diff.mean(axis=1)
                    fig2, ax_e = plt.subplots(figsize=(10, 3))
                    ax_e.plot(freq_energy, color="#1A5276", lw=1.5)
                    ax_e.fill_between(range(len(freq_energy)), freq_energy, alpha=0.3, color="#1A5276")
                    ax_e.set_xlabel("Mel frequency bin (low → high)")
                    ax_e.set_ylabel("Mean |ΔdB|")
                    ax_e.set_title("Watermark energy per frequency band", fontsize=11)
                    ax_e.set_facecolor("#F8F9FA")
                    ax_e.grid(True, ls="--", alpha=0.4)
                    plt.tight_layout()
                    st.pyplot(fig2, use_container_width=True)
                    plt.close(fig2)

                else:
                    # STFT spectrogram
                    n_fft = 512
                    hop   = 128
                    orig_np = orig_1ch.numpy()
                    wm_np   = wm_1ch.numpy()
                    diff_np = wm_np - orig_np

                    def stft_db(sig):
                        X = np.fft.rfft(np.array([sig[i*hop:(i*hop+n_fft)]
                                                   for i in range((len(sig)-n_fft)//hop)
                                                   if i*hop+n_fft <= len(sig)]).T, axis=0)
                        return 20 * np.log10(np.abs(X) + 1e-8)

                    S_o = stft_db(orig_np)
                    S_w = stft_db(wm_np)
                    S_d = stft_db(diff_np)

                    vmin = min(S_o.min(), S_w.min())
                    vmax = max(S_o.max(), S_w.max())
                    abs_max = max(abs(S_d.min()), abs(S_d.max())) + 1e-6

                    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
                    fig.suptitle("STFT Spectrogram Analysis", fontsize=13, fontweight="bold")
                    im0 = axes[0].imshow(S_o, aspect="auto", origin="lower", cmap="magma", vmin=vmin, vmax=vmax)
                    axes[0].set_title("Original"); axes[0].set_xlabel("Frame"); axes[0].set_ylabel("Freq bin")
                    plt.colorbar(im0, ax=axes[0], label="dB")
                    im1 = axes[1].imshow(S_w, aspect="auto", origin="lower", cmap="magma", vmin=vmin, vmax=vmax)
                    axes[1].set_title("Watermarked"); axes[1].set_xlabel("Frame"); axes[1].set_ylabel("Freq bin")
                    plt.colorbar(im1, ax=axes[1], label="dB")
                    im2 = axes[2].imshow(S_d, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-abs_max, vmax=abs_max)
                    axes[2].set_title("Difference (watermark)"); axes[2].set_xlabel("Frame"); axes[2].set_ylabel("Freq bin")
                    plt.colorbar(im2, ax=axes[2], label="ΔdB")
                    plt.tight_layout()
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

                st.caption(
                    "📌 **Interpretation:** The difference spectrogram (right panel) shows "
                    "the exact time–frequency locations where the U-Net encoder modified the "
                    "audio signal to embed the watermark. Red = positive perturbation, Blue = negative. "
                    "The pattern is imperceptible to human ears but detectable by the decoder network."
                )

            except Exception as e:
                st.error(f"Spectrogram analysis error: {e}")
            finally:
                os.unlink(tmp_path)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 7 — LOGO WATERMARK  (NEW)
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🖼️ Logo Watermark":
    st.title("🖼️ Logo Watermark")
    st.caption(
        "Embed an 8×8 binary logo image as the watermark payload instead of a numeric owner ID. "
        "On detection, the decoded bits are reconstructed back into the logo image."
    )

    if not meta["loaded"]:
        st.error("No trained model found. Train the model first by running the notebook.")
        st.stop()

    st.info(
        "**How it works:** An 8×8 pixel image is binarised (threshold 128) into 64 bits. "
        "These bits are embedded into the audio via the U-Net encoder. "
        "The decoder recovers the 64 bits and reconstructs the logo. "
        f"Note: the current model was trained on {cfg.NUM_BITS} bits — the 64-bit logo is "
        f"{'used directly' if cfg.NUM_BITS == 64 else f'adapted to {cfg.NUM_BITS} bits for this demo'}."
    )

    tab_embed_logo, tab_detect_logo = st.tabs(["🔒 Embed Logo", "🔍 Detect Logo"])

    # ── Embed Logo ────────────────────────────────────────────────────────────
    with tab_embed_logo:
        col_audio, col_logo = st.columns([2, 1])

        with col_audio:
            logo_audio = st.file_uploader("Upload Audio File (.wav)", type=["wav"], key="logo_audio")

        with col_logo:
            logo_source = st.radio("Logo source", ["Draw / upload image", "Use preset symbol"])
            if logo_source == "Use preset symbol":
                preset = st.selectbox("Symbol", ["Copyright ©", "Music ♪", "Lock 🔒", "Star ★"])
                # 8×8 binary patterns for common symbols
                PRESETS = {
                    "Copyright ©": np.array([
                        [0,0,1,1,1,1,0,0],
                        [0,1,0,0,0,0,1,0],
                        [1,0,1,1,0,0,0,1],
                        [1,0,1,0,0,0,0,1],
                        [1,0,1,0,0,0,0,1],
                        [1,0,1,1,0,0,0,1],
                        [0,1,0,0,0,0,1,0],
                        [0,0,1,1,1,1,0,0],
                    ], dtype=np.uint8) * 255,
                    "Music ♪": np.array([
                        [0,0,0,1,1,0,0,0],
                        [0,0,0,1,1,1,0,0],
                        [0,0,0,1,0,1,0,0],
                        [0,0,0,1,0,0,0,0],
                        [0,0,0,1,0,0,0,0],
                        [0,1,1,1,0,0,0,0],
                        [1,1,1,0,0,0,0,0],
                        [0,1,0,0,0,0,0,0],
                    ], dtype=np.uint8) * 255,
                    "Lock 🔒": np.array([
                        [0,0,1,1,1,1,0,0],
                        [0,1,0,0,0,0,1,0],
                        [0,1,0,0,0,0,1,0],
                        [1,1,1,1,1,1,1,1],
                        [1,0,0,1,1,0,0,1],
                        [1,0,0,1,1,0,0,1],
                        [1,0,0,0,0,0,0,1],
                        [1,1,1,1,1,1,1,1],
                    ], dtype=np.uint8) * 255,
                    "Star ★": np.array([
                        [0,0,0,1,1,0,0,0],
                        [0,0,0,1,1,0,0,0],
                        [1,1,1,1,1,1,1,1],
                        [0,1,1,1,1,1,1,0],
                        [0,0,1,1,1,1,0,0],
                        [0,1,1,0,0,1,1,0],
                        [1,1,0,0,0,0,1,1],
                        [0,0,0,0,0,0,0,0],
                    ], dtype=np.uint8) * 255,
                }
                logo_array = PRESETS[preset]
                st.write("**Preview (8×8 logo):**")
                fig_prev, ax_prev = plt.subplots(figsize=(2, 2))
                ax_prev.imshow(logo_array, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                ax_prev.axis("off")
                st.pyplot(fig_prev, use_container_width=False)
                plt.close(fig_prev)
            else:
                logo_upload = st.file_uploader("Upload 8×8 image (PNG/JPG)", type=["png","jpg","jpeg"], key="logo_img")
                logo_array = None
                if logo_upload:
                    from PIL import Image as PILImage
                    img = PILImage.open(logo_upload).convert("L").resize((8, 8))
                    logo_array = np.array(img)
                    st.write("**Resized to 8×8 (preview):**")
                    fig_prev, ax_prev = plt.subplots(figsize=(2, 2))
                    ax_prev.imshow(logo_array, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                    ax_prev.axis("off")
                    st.pyplot(fig_prev, use_container_width=False)
                    plt.close(fig_prev)
                else:
                    st.caption("Upload an image — it will be auto-resized to 8×8.")

        if logo_audio and logo_array is not None:
            if st.button("🔒 Embed Logo Watermark", type="primary", use_container_width=True):
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp.write(logo_audio.getvalue())
                    tmp_path = tmp.name
                try:
                    logo_bits = image_to_bits(logo_array)
                    with st.spinner("Embedding logo watermark..."):
                        wm_tensor, orig_tensor = system.embed_logo(tmp_path, logo_bits)

                    snr_val  = snr_db(orig_tensor, wm_tensor)
                    max_pert = (wm_tensor - orig_tensor).abs().max().item()

                    st.success("Logo watermark embedded successfully!")

                    m1, m2, m3 = st.columns(3)
                    m1.metric("SNR", f"{snr_val:.2f} dB")
                    m2.metric("Max Perturbation", f"{max_pert:.5f}")
                    m3.metric("Logo bits embedded", f"{min(64, cfg.NUM_BITS)}")

                    col_w1, col_w2 = st.columns(2)
                    with col_w1:
                        st.subheader("Original Audio")
                        orig_bytes = wav_bytes(orig_tensor, cfg.SAMPLE_RATE)
                        st.audio(orig_bytes, format="audio/wav")
                    with col_w2:
                        st.subheader("Watermarked Audio")
                        wm_bytes_data = wav_bytes(wm_tensor, cfg.SAMPLE_RATE)
                        st.audio(wm_bytes_data, format="audio/wav")
                        st.download_button(
                            "⬇️ Download Logo-Watermarked Audio",
                            data=wm_bytes_data,
                            file_name=f"logo_watermarked_{logo_audio.name}",
                            mime="audio/wav",
                            use_container_width=True,
                        )
                except Exception as e:
                    st.error(f"Logo embed error: {e}")
                finally:
                    os.unlink(tmp_path)

    # ── Detect Logo ───────────────────────────────────────────────────────────
    with tab_detect_logo:
        logo_detect_file = st.file_uploader(
            "Upload logo-watermarked audio (.wav)", type=["wav"], key="logo_detect"
        )

        if logo_detect_file:
            st.audio(logo_detect_file, format="audio/wav")

            if st.button("🔍 Detect Logo Watermark", type="primary", use_container_width=True):
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp.write(logo_detect_file.getvalue())
                    tmp_path = tmp.name
                try:
                    with st.spinner("Detecting logo watermark..."):
                        result = system.detect(tmp_path)

                    if result.get("detected"):
                        st.success("Logo watermark detected!")
                        probs = torch.tensor(result["bit_probs"])
                        recovered_img = bits_to_image(probs)

                        col_r1, col_r2, col_r3 = st.columns(3)

                        with col_r1:
                            st.subheader("Recovered logo (8×8)")
                            fig_rec, ax_rec = plt.subplots(figsize=(2.5, 2.5))
                            ax_rec.imshow(recovered_img, cmap="gray", vmin=0, vmax=255,
                                          interpolation="nearest")
                            ax_rec.set_title("Decoded logo", fontsize=10)
                            ax_rec.axis("off")
                            st.pyplot(fig_rec, use_container_width=False)
                            plt.close(fig_rec)

                        with col_r2:
                            st.subheader("Bit probability map")
                            prob_grid = np.array(result["bit_probs"][:64]).reshape(8, 8)
                            fig_pm, ax_pm = plt.subplots(figsize=(3, 3))
                            im = ax_pm.imshow(prob_grid, cmap="RdYlGn", vmin=0, vmax=1,
                                              interpolation="nearest")
                            ax_pm.set_title("P(bit=1) per pixel", fontsize=10)
                            ax_pm.axis("off")
                            plt.colorbar(im, ax=ax_pm, fraction=0.046, pad=0.04)
                            st.pyplot(fig_pm, use_container_width=False)
                            plt.close(fig_pm)

                        with col_r3:
                            st.subheader("Detection stats")
                            st.metric("Confidence", f"{result['confidence']*100:.1f}%")
                            pred_bits = torch.tensor(result["pred_bits"])
                            ones  = pred_bits.sum().item()
                            zeros = cfg.NUM_BITS - ones
                            st.metric("Bits decoded as 1", int(ones))
                            st.metric("Bits decoded as 0", int(zeros))
                    else:
                        st.warning(f"No logo watermark detected: {result.get('reason', 'Unknown')}")

                except Exception as e:
                    st.error(f"Logo detection error: {e}")
                finally:
                    os.unlink(tmp_path)

        st.divider()
        st.markdown("""
**📖 About logo watermarking (FYP contribution)**

Traditional audio watermarking embeds a numeric owner ID (e.g. 16-bit integer).
This page demonstrates an image-payload extension where the watermark carries a **visual logo**:

| Feature | Standard (Owner ID) | Logo Watermark (Extension) |
|---------|--------------------|-----------------------------|
| Payload | 16-bit integer | 64-bit binary image (8×8) |
| Use case | Copyright ID | Brand/logo ownership proof |
| Capacity | 65,535 owners | Any 8×8 binary pattern |
| Reference | Chen et al. 2023 | Extended from AudioSeal |

For a full implementation, retrain the model with `NUM_BITS = 64`.
        """)
