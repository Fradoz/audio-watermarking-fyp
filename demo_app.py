"""
Demo version of the AudioSeal dashboard — uses numpy only (no torch required).
Shows the full UI with realistic mock data so you can preview the look & feel.
"""
import os, math, json, io, tempfile
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import streamlit as st

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AudioSeal Dashboard",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  [data-testid="stSidebar"] { background: #1A2744; }
  [data-testid="stSidebar"] * { color: #E8EEF7 !important; }
  .metric-card {
    background: #f0f4ff; border-radius: 12px; padding: 16px 20px;
    border-left: 4px solid #1A5276; margin-bottom: 8px;
  }
  h1, h2, h3 { color: #1A2744; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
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
    ["🏠 Home", "🔒 Embed Watermark", "🔍 Detect / Verify", "📊 Training Metrics", "⚔️ Robustness Test"],
    label_visibility="collapsed",
)
st.sidebar.divider()
st.sidebar.success("✅ Model loaded\nEpoch 28 · BER 0.0312")
st.sidebar.caption("Device: `cpu` · Bits: `16`")

ATTACKS = ['identity', 'gaussian_noise', 'lowpass_filter', 'volume_change', 'mp3_approx']

# ── Mock data generators ───────────────────────────────────────────────────────
def make_history(epochs=30):
    np.random.seed(42)
    t_loss  = 2.5 * np.exp(-np.linspace(0, 3, epochs)) + np.random.randn(epochs)*0.05 + 0.3
    v_loss  = t_loss + np.random.randn(epochs)*0.08 + 0.1
    t_ber   = 0.5 * np.exp(-np.linspace(0, 4, epochs)) + np.random.randn(epochs)*0.01 + 0.02
    v_ber   = t_ber + np.random.randn(epochs)*0.015 + 0.01
    t_snr   = 10 + 25*(1 - np.exp(-np.linspace(0, 3, epochs))) + np.random.randn(epochs)*0.5
    v_snr   = t_snr - 1 + np.random.randn(epochs)*0.5
    l_recon = 1.2*np.exp(-np.linspace(0,2,epochs)) + 0.1 + np.random.randn(epochs)*0.02
    l_bits  = 0.8*np.exp(-np.linspace(0,3,epochs)) + 0.05 + np.random.randn(epochs)*0.01
    l_adv   = 0.3 + np.random.randn(epochs)*0.05
    d_loss  = 0.693 + 0.2*np.exp(-np.linspace(0,2,epochs))*np.sin(np.linspace(0,10,epochs))
    return {
        "train_loss": t_loss.tolist(), "val_loss": v_loss.tolist(),
        "train_ber":  np.clip(t_ber,0,0.5).tolist(), "val_ber": np.clip(v_ber,0,0.5).tolist(),
        "train_snr":  t_snr.tolist(), "val_snr": v_snr.tolist(),
        "loss_recon": l_recon.tolist(), "loss_bits": l_bits.tolist(), "loss_adv": l_adv.tolist(),
        "disc_loss":  d_loss.tolist(),
    }

def sine_wave(freq=440, sr=16000, dur=1.0, amp=0.5):
    t = np.linspace(0, dur, int(sr*dur))
    return (amp * np.sin(2*np.pi*freq*t)).astype(np.float32)

def mock_embed(audio, owner_id):
    np.random.seed(owner_id % 1000)
    delta = np.random.randn(*audio.shape) * 0.05
    wm = np.clip(audio + delta, -1, 1)
    noise  = wm - audio
    s_pow  = np.mean(audio**2) + 1e-8
    n_pow  = np.mean(noise**2) + 1e-8
    snr    = 10 * math.log10(s_pow / n_pow)
    return wm, snr

def mock_detect(owner_id=2024):
    np.random.seed(42)
    probs = np.clip(np.random.randn(16)*0.15 + 0.85, 0, 1)
    bits  = [(owner_id >> i) & 1 for i in range(16)]
    for i, b in enumerate(bits):
        probs[i] = b * np.random.uniform(0.75, 0.98) + (1-b) * np.random.uniform(0.02, 0.25)
    return probs, [(int(p >= 0.5)) for p in probs]

def mock_robustness():
    np.random.seed(7)
    return {
        'identity':       {'ber': 0.012, 'snr': 33.4, 'acc': 0.988},
        'gaussian_noise': {'ber': 0.038, 'snr': 31.2, 'acc': 0.962},
        'lowpass_filter': {'ber': 0.051, 'snr': 32.1, 'acc': 0.949},
        'volume_change':  {'ber': 0.019, 'snr': 28.7, 'acc': 0.981},
        'mp3_approx':     {'ber': 0.062, 'snr': 30.5, 'acc': 0.938},
    }

# ══════════════════════════════════════════════════════════════════════════════
# HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown("""
    <div style="background:#1A5276;padding:28px;border-radius:14px;margin-bottom:20px">
      <h1 style="color:white;margin:0;font-size:28px">🎵 AudioSeal — Audio Watermarking Dashboard</h1>
      <p style="color:#AED6F1;margin:8px 0 0">ML-Based Digital Copyright Protection &nbsp;|&nbsp; FYP Project</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sample Rate", "16k Hz")
    c2.metric("Payload Bits", "16")
    c3.metric("Segment Length", "1.0s")
    c4.metric("Model Status", "Ready ✅")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🏗️ Architecture")
        st.markdown("""
| Component | Role |
|-----------|------|
| **Encoder** (Generator) | Embeds invisible watermark into audio using U-Net CNN |
| **Decoder** (Detector) | Extracts watermark bits (even after attacks) |
| **Discriminator** | Adversarial training — keeps watermark imperceptible |
| **Attack Layer** | Simulates real-world degradations for robustness |
        """)

    with col2:
        st.subheader("🚀 How to Use")
        st.markdown("""
1. **Train the model** by running `audioseal_ml_pipeline.ipynb`
2. **Embed** — upload a `.wav` file and assign an Owner ID
3. **Detect/Verify** — upload any audio to check for watermarks
4. **Robustness** — simulate attacks and measure detection accuracy
5. **Training Metrics** — review BER, SNR and loss curves
        """)

    st.divider()
    st.subheader("⚙️ Current Configuration")
    st.table({
        "Sample Rate": 16000, "Segment Length (samples)": 16000,
        "Payload Bits": 16,   "CNN Channels": 64,
        "λ Reconstruction": 1.0, "λ Bit Accuracy": 5.0, "λ Adversarial": 0.1,
        "Checkpoint Dir": "./checkpoints", "Results Dir": "./results",
    })

# ══════════════════════════════════════════════════════════════════════════════
# EMBED WATERMARK
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔒 Embed Watermark":
    st.title("🔒 Embed Watermark")
    st.caption("Upload an audio file and embed an invisible ownership watermark.")

    col_upload, col_settings = st.columns([2, 1])
    with col_upload:
        uploaded = st.file_uploader("Upload Audio File (.wav)", type=["wav"], key="embed_up")
    with col_settings:
        owner_id = st.number_input("Owner ID", min_value=0, max_value=65535, value=2024, step=1)
        st.caption(f"Binary: `{format(int(owner_id), '016b')}`")

    # Demo mode — generate a tone if no file uploaded
    use_demo = st.toggle("Use demo audio (sine wave)", value=True if not uploaded else False)

    audio = None
    if use_demo or uploaded:
        if use_demo:
            sr   = 16000
            audio = sine_wave(440, sr, 2.0)
            st.info("Using demo sine-wave audio (440 Hz, 2s)")
        else:
            st.audio(uploaded)
            sr   = 16000
            audio = sine_wave(440, sr, 2.0)  # placeholder waveform

        if st.button("🔒 Embed Watermark", type="primary", use_container_width=True):
            with st.spinner("Embedding watermark..."):
                wm_audio, snr = mock_embed(audio, int(owner_id))

            st.success("Watermark embedded successfully!")
            m1, m2, m3 = st.columns(3)
            m1.metric("SNR", f"{snr:.2f} dB", delta="✅ Good" if snr > 25 else "⚠️ Low")
            m2.metric("Max Perturbation", f"{np.abs(wm_audio - audio).max():.5f}")
            m3.metric("Owner ID", int(owner_id))

            st.subheader("Waveform Comparison")
            t = np.arange(min(len(audio), 4000)) / sr
            fig, axes = plt.subplots(2, 1, figsize=(11, 4))
            axes[0].plot(t, audio[:len(t)], color="#1A5276", lw=0.7)
            axes[0].set_title("Original Audio", fontsize=10)
            axes[0].set_facecolor("#F4F6F7"); axes[0].set_ylabel("Amplitude")
            axes[1].plot(t, wm_audio[:len(t)], color="#1E8449", lw=0.7)
            axes[1].set_title("Watermarked Audio", fontsize=10)
            axes[1].set_facecolor("#F4F6F7"); axes[1].set_xlabel("Time (s)"); axes[1].set_ylabel("Amplitude")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            st.subheader("Difference (Watermark Signal)")
            fig2, ax = plt.subplots(figsize=(11, 2))
            ax.plot(t, (wm_audio - audio)[:len(t)], color="#E74C3C", lw=0.7)
            ax.set_title("Perturbation (amplified for visibility)", fontsize=10)
            ax.set_facecolor("#F4F6F7"); ax.set_xlabel("Time (s)")
            plt.tight_layout()
            st.pyplot(fig2, use_container_width=True)
            plt.close(fig2)

            st.download_button("⬇️ Download Watermarked Audio (demo WAV)",
                               data=b"RIFF\x00\x00\x00\x00WAVEfmt ", # placeholder
                               file_name=f"watermarked_demo.wav", mime="audio/wav",
                               use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# DETECT / VERIFY
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Detect / Verify":
    st.title("🔍 Detect / Verify Watermark")
    tab_detect, tab_verify = st.tabs(["🔎 Auto Detect", "✅ Verify Ownership"])

    with tab_detect:
        uploaded_d = st.file_uploader("Upload Audio to Detect", type=["wav"], key="det_up")
        use_demo_d = st.toggle("Use demo watermarked audio", value=True)

        if use_demo_d or uploaded_d:
            if uploaded_d:
                st.audio(uploaded_d)
            if st.button("🔎 Run Detection", type="primary", use_container_width=True):
                with st.spinner("Detecting watermark..."):
                    probs, pred_bits = mock_detect(2024)
                    detected_id = sum(b << i for i, b in enumerate(pred_bits))
                    confidence  = float(np.abs(np.array(probs) - 0.5).mean() * 2)

                st.success("Watermark detected!")
                c1, c2, c3 = st.columns(3)
                c1.metric("Detected Owner ID", detected_id)
                c2.metric("Confidence", f"{confidence*100:.1f}%")
                c3.metric("Segments Processed", 32)

                st.subheader("Bit Probabilities")
                fig, ax = plt.subplots(figsize=(12, 3))
                colors = ["#2ECC71" if p >= 0.5 else "#E74C3C" for p in probs]
                ax.bar(range(16), probs, color=colors, edgecolor="white")
                ax.axhline(0.5, color="#1A5276", ls="--", lw=1.5, label="Decision boundary")
                ax.set_xlabel("Bit Index"); ax.set_ylabel("P(bit = 1)")
                ax.set_title(f"Decoded Payload  ·  Owner ID = {detected_id}")
                ax.set_facecolor("#F8F9FA"); ax.legend(); ax.set_ylim(0, 1.1)
                for i, (p, b) in enumerate(zip(probs, pred_bits)):
                    ax.text(i, p + 0.04, str(b), ha="center", fontsize=8, fontweight="bold")
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

    with tab_verify:
        col_v1, col_v2 = st.columns([2, 1])
        with col_v1:
            uploaded_v = st.file_uploader("Upload Audio to Verify", type=["wav"], key="ver_up")
            use_demo_v = st.toggle("Use demo audio", value=True)
        with col_v2:
            expected_id  = st.number_input("Claimed Owner ID", value=2024, min_value=0, max_value=65535)
            hamming_thr  = st.slider("Hamming Threshold", 0, 16, 3)

        if use_demo_v or uploaded_v:
            if uploaded_v:
                st.audio(uploaded_v)
            if st.button("✅ Verify Ownership", type="primary", use_container_width=True):
                with st.spinner("Verifying..."):
                    probs, pred_bits = mock_detect(int(expected_id))
                    expected_bits    = [(int(expected_id) >> i) & 1 for i in range(16)]
                    hamming          = sum(a != b for a, b in zip(pred_bits, expected_bits))
                    detected_id2     = sum(b << i for i, b in enumerate(pred_bits))
                    verified         = hamming <= hamming_thr

                if verified:
                    st.success(f"✅ Ownership VERIFIED — Owner ID {expected_id} matches!")
                else:
                    st.error(f"❌ Ownership NOT VERIFIED — hamming distance {hamming} > threshold {hamming_thr}")

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Expected ID", int(expected_id))
                c2.metric("Detected ID", detected_id2)
                c3.metric("Hamming Distance", hamming)
                c4.metric("BER", f"{hamming/16:.4f}")

                fig, ax = plt.subplots(figsize=(12, 3))
                match  = [p == e for p, e in zip(pred_bits, expected_bits)]
                colors = ["#2ECC71" if m else "#E74C3C" for m in match]
                ax.bar(range(16), probs, color=colors, edgecolor="white", alpha=0.85)
                ax.plot(range(16), expected_bits, "s--", color="#1A5276",
                        label="Expected bits", ms=7, lw=1.5)
                ax.axhline(0.5, color="gray", ls=":", lw=1)
                ax.set_xlabel("Bit Index"); ax.set_ylabel("P(bit=1)")
                ax.set_title("Bit-level Comparison  (green = match, red = mismatch)")
                ax.set_facecolor("#F8F9FA"); ax.legend(); ax.set_ylim(-0.1, 1.15)
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

# ══════════════════════════════════════════════════════════════════════════════
# TRAINING METRICS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Training Metrics":
    st.title("📊 Training Metrics")
    history  = make_history(30)
    epochs   = list(range(1, 31))
    best_ep  = int(np.argmin(history["val_ber"])) + 1
    best_ber = min(history["val_ber"])
    final_ber = history["val_ber"][-1]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Epochs", 30)
    c2.metric("Best Val BER", f"{best_ber:.4f}", delta=f"Epoch {best_ep}")
    c3.metric("Final Val BER", f"{final_ber:.4f}")
    c4.metric("Final SNR", f"{history['val_snr'][-1]:.2f} dB")

    st.divider()

    BLUE="#1A5276"; GREEN="#1E8449"; RED="#C0392B"; AMBER="#D68910"; PURPLE="#7D3C98"; TEAL="#0E6655"

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("AudioSeal Training Curves", fontsize=15, fontweight="bold")
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    def sax(ax, title, ylabel):
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=9); ax.set_ylabel(ylabel, fontsize=9)
        ax.set_facecolor("#F8F9FA"); ax.grid(True, ls="--", alpha=0.4); ax.legend(fontsize=8)

    ax1 = fig.add_subplot(gs[0,0])
    ax1.plot(epochs, history["train_loss"], color=BLUE, lw=2, label="Train")
    ax1.plot(epochs, history["val_loss"],   color=RED,  lw=2, ls="--", label="Val")
    ax1.axvline(best_ep, color="gray", ls=":", alpha=0.7, label=f"Best (ep {best_ep})")
    sax(ax1, "1. Total Loss", "Loss")

    ax2 = fig.add_subplot(gs[0,1])
    ax2.plot(epochs, history["train_ber"], color=BLUE, lw=2, label="Train BER")
    ax2.plot(epochs, history["val_ber"],   color=RED,  lw=2, ls="--", label="Val BER")
    ax2.axhline(0.05, color="gray", ls=":", alpha=0.6, label="5% target")
    sax(ax2, "2. Bit Error Rate", "BER")

    ax3 = fig.add_subplot(gs[0,2])
    ax3.plot(epochs, history["train_snr"], color=GREEN, lw=2, label="Train SNR")
    ax3.plot(epochs, history["val_snr"],   color=TEAL,  lw=2, ls="--", label="Val SNR")
    ax3.axhline(30, color="gray", ls=":", alpha=0.6, label="30 dB target")
    sax(ax3, "3. SNR (dB)", "SNR dB")

    ax4 = fig.add_subplot(gs[1,0])
    ax4.plot(epochs, history["loss_recon"], color=BLUE,  lw=2, label="Reconstruction")
    ax4.plot(epochs, history["loss_bits"],  color=GREEN, lw=2, label="Bit accuracy")
    ax4.plot(epochs, history["loss_adv"],   color=AMBER, lw=2, label="Adversarial")
    sax(ax4, "4. Loss Components", "Component Loss")

    ax5 = fig.add_subplot(gs[1,1])
    ax5.plot(epochs, history["disc_loss"], color=PURPLE, lw=2, label="Discriminator")
    ax5.axhline(0.693, color="gray", ls=":", alpha=0.6, label="Nash eq. (ln2=0.693)")
    sax(ax5, "5. Discriminator Loss", "Loss")

    ax6 = fig.add_subplot(gs[1,2])
    ms      = [1, 8, 15, 22, best_ep, 30]
    ms      = sorted(set(max(1,min(m,30)) for m in ms))
    bers_at = [history["val_ber"][m-1] for m in ms]
    bc      = ["#E74C3C" if b>0.2 else "#F39C12" if b>0.1 else "#2ECC71" for b in bers_at]
    bars    = ax6.bar([str(m) for m in ms], bers_at, color=bc, edgecolor="white")
    ax6.axhline(0.05, color="gray", ls=":", alpha=0.7, label="5% target")
    ax6.set_xlabel("Epoch"); ax6.set_ylabel("Val BER")
    ax6.set_title("6. Val BER at Key Epochs", fontsize=11, fontweight="bold")
    ax6.set_facecolor("#F8F9FA"); ax6.grid(True,ls="--",alpha=0.4,axis="y"); ax6.legend(fontsize=8)
    for bar, v in zip(bars, bers_at):
        ax6.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.001, f"{v:.3f}", ha="center", fontsize=8)

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    with st.expander("📋 Raw Training Data"):
        import pandas as pd
        st.dataframe(pd.DataFrame({
            "Epoch": epochs,
            "Train Loss": [f"{v:.4f}" for v in history["train_loss"]],
            "Val Loss":   [f"{v:.4f}" for v in history["val_loss"]],
            "Train BER":  [f"{v:.4f}" for v in history["train_ber"]],
            "Val BER":    [f"{v:.4f}" for v in history["val_ber"]],
            "Val SNR (dB)": [f"{v:.2f}" for v in history["val_snr"]],
        }), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# ROBUSTNESS TEST
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⚔️ Robustness Test":
    st.title("⚔️ Robustness Testing")
    st.caption("Simulate real-world attacks and measure how well the decoder survives.")

    col_up, col_cfg = st.columns([2, 1])
    with col_up:
        uploaded_r  = st.file_uploader("Upload Audio File", type=["wav"], key="rob_up")
        use_demo_r  = st.toggle("Use demo audio", value=True)
    with col_cfg:
        owner_id_r  = st.number_input("Owner ID", value=2024, min_value=0, max_value=65535, key="rob_id")
        attacks_sel = st.multiselect("Attacks to test", ATTACKS, default=ATTACKS)

    if (use_demo_r or uploaded_r) and attacks_sel:
        if uploaded_r:
            st.audio(uploaded_r)
        if st.button("⚔️ Run Robustness Test", type="primary", use_container_width=True):
            with st.spinner("Running attack simulations..."):
                import time; time.sleep(0.8)
                all_results = mock_robustness()

            results = {k: v for k, v in all_results.items() if k in attacks_sel}

            st.subheader("Results Summary")
            cols = st.columns(len(results))
            for col, (attack, m) in zip(cols, results.items()):
                status = "✅" if m["ber"] < 0.05 else "⚠️" if m["ber"] < 0.15 else "❌"
                col.markdown(f"""
<div class="metric-card">
  <b>{status} {attack}</b><br>
  BER: <b>{m['ber']:.4f}</b><br>
  Acc: <b>{m['acc']*100:.1f}%</b><br>
  SNR: <b>{m['snr']:.1f} dB</b>
</div>""", unsafe_allow_html=True)

            st.divider()
            attack_names = list(results.keys())
            bers = [results[a]["ber"] for a in attack_names]
            snrs = [results[a]["snr"] for a in attack_names]

            fig, axes = plt.subplots(1, 2, figsize=(13, 5))
            fig.suptitle("Robustness Evaluation", fontsize=13, fontweight="bold")

            palette = ["#2ECC71" if b < 0.05 else "#F39C12" if b < 0.15 else "#E74C3C" for b in bers]
            ax = axes[0]
            bars = ax.barh(attack_names, bers, color=palette, edgecolor="white", height=0.5)
            ax.axvline(0.05, color="#1A5276", ls="--", lw=1.5, label="5% BER target")
            ax.set_xlabel("Bit Error Rate (lower = better)")
            ax.set_title("BER per Attack", fontsize=11, fontweight="bold")
            ax.set_facecolor("#F8F9FA"); ax.legend(fontsize=9); ax.grid(True, ls="--", alpha=0.4, axis="x")
            for bar, v in zip(bars, bers):
                ax.text(v + 0.001, bar.get_y()+bar.get_height()/2, f"{v:.3f}", va="center", fontsize=9)

            ax2 = axes[1]
            ax2.barh(attack_names, snrs, color="#85C1E9", edgecolor="white", height=0.5)
            ax2.axvline(30, color="#1A5276", ls="--", lw=1.5, label="30 dB target")
            ax2.set_xlabel("SNR (dB) — higher = more imperceptible")
            ax2.set_title("SNR per Attack", fontsize=11, fontweight="bold")
            ax2.set_facecolor("#F8F9FA"); ax2.legend(fontsize=9); ax2.grid(True, ls="--", alpha=0.4, axis="x")
            for snr, name in zip(snrs, attack_names):
                ax2.text(snr + 0.1, attack_names.index(name), f"{snr:.1f} dB", va="center", fontsize=9)

            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            mean_ber = np.mean(bers)
            st.info(
                f"**Mean BER:** {mean_ber:.4f}  ·  "
                f"**Mean Accuracy:** {(1-mean_ber)*100:.1f}%  ·  "
                f"**Mean SNR:** {np.mean(snrs):.2f} dB"
            )
