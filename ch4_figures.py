"""Draws the Chapter 4 figures for the FYP report.

Run:  python ch4_figures.py   ->  results/module_structure.png, results/training_progress.png
"""
import json, os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams['font.family'] = 'Arial'
os.makedirs('results', exist_ok=True)


# ============================================================ Figure 4.1: module structure
def module_structure():
    W, H = 100, 70
    fig = plt.figure(figsize=(8.6, 8.6 * H / W), dpi=250)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')

    def box(x, y, w, h, title, lines, fc='white', ec='black', tfs=10.5, lfs=8.6):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=fc, ec=ec, lw=1.5))
        ax.text(x + w / 2, y + h - 2.2, title, ha='center', va='center', fontsize=tfs, fontweight='bold')
        for i, l in enumerate(lines):
            ax.text(x + w / 2, y + h - 5.0 - i * 2.5, l, ha='center', va='center', fontsize=lfs)
        return dict(x=x, y=y, w=w, h=h)

    def arrow(p, q, label=None, lpos=None, dashed=False, rad=0.0):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=14, lw=1.3, color='black',
                                     linestyle='--' if dashed else '-', shrinkA=0, shrinkB=0,
                                     connectionstyle=f'arc3,rad={rad}'))
        if label:
            ax.text(*lpos, label, fontsize=9, ha='center', va='center', style='italic',
                    bbox=dict(fc='white', ec='none', pad=0.8))

    PROG = ('#e4eff9', '#2e6aa1'); CORE = ('#e8f2e2', '#548a33'); FILE = ('#f4f4f4', '#777777')

    ax.text(W / 2, 67.5, 'Programs', ha='center', fontsize=11, color='#2e6aa1', fontweight='bold')
    tr = box(3, 50, 28, 15, 'train_v3.py', ['loads and splits GTZAN', 'curriculum training loop',
                                               'checkpoint selection', 'final test-set evaluation'], *PROG)
    ap = box(36, 50, 28, 15, 'app_v3.py', ['Streamlit dashboard (7 pages)', 'cached model loader',
                                             'upload handling, downloads', 'charts and spectrograms'], *PROG)
    te = box(69, 50, 28, 15, 'Evaluation scripts', ['mp3_test.py, crop_test.py', 'key_test.py, speed_test.py',
                                                      'same test split (seed 42)', 'write results/*.json, *.csv'], *PROG)

    core = box(3, 24, 94, 20, 'model_v3.py  (shared core library)', [], *CORE)
    parts = [('Config, load_key, key_id,', 'make_carriers'), ('WatermarkEncoder,', 'WatermarkDecoder'),
             ('AttackLayer', '(8 attacks)'), ('AudioWatermarkSystem:', 'embed, detect, verify'),
             ('find_offset, find_speed,', 'undo_speed'), ('load_system,', 'decode_with_ffmpeg')]
    for i, (a, b) in enumerate(parts):
        x = 5 + i * 15.2
        ax.add_patch(FancyBboxPatch((x, 26.5), 14.2, 10, boxstyle='round,pad=0,rounding_size=0.8',
                                    fc='white', ec='#548a33', lw=1))
        ax.text(x + 7.1, 32.6, a, ha='center', va='center', fontsize=7.4)
        ax.text(x + 7.1, 30.0, b, ha='center', va='center', fontsize=7.4)

    for b in (tr, ap, te):
        arrow((b['x'] + b['w'] / 2, b['y']), (b['x'] + b['w'] / 2, 44), 'imports', (b['x'] + b['w'] / 2 + 4.5, 47))

    f1 = box(3, 3, 17, 14, 'data/audio/', ['GTZAN WAV clips', '(1,000 files)'], *FILE, tfs=9.5, lfs=8)
    f2 = box(22, 3, 17, 14, 'audioseal.key', ['private 256-bit key', '(or AUDIOSEAL_KEY)'], '#fff4dc', '#b07a12', tfs=9.5, lfs=8)
    f3 = box(41, 3, 17, 14, 'ffmpeg-8.1.1/', ['bundled decoder for', 'MP3, M4A and AAC'], *FILE, tfs=9.5, lfs=8)
    f4 = box(60, 3, 17, 14, 'checkpoints/', ['best_model.pt', 'last_model.pt'], *FILE, tfs=9.5, lfs=8)
    f5 = box(79, 3, 18, 14, 'results/', ['training_history.json', 'final_eval.json, tests'], *FILE, tfs=9.5, lfs=8)
    for f in (f1, f2, f3, f4, f5):
        arrow((f['x'] + f['w'] / 2, f['y'] + f['h']), (f['x'] + f['w'] / 2, 24), dashed=True)
    ax.text(50, 19.6 - 0.1, '', fontsize=1)
    ax.text(97, 1.2, 'dashed arrows: files read or written through model_v3.py, train_v3.py and the scripts',
            ha='right', fontsize=8.5, style='italic', color='#555555')

    fig.savefig('results/module_structure.png', facecolor='white')
    plt.close(fig)


# ============================================================ Figure 4.2: training progress
def training_progress():
    h = json.load(open('results/training_history.json'))
    ep = list(range(1, len(h['val_ber']) + 1))
    fig, axs = plt.subplots(3, 1, figsize=(7.2, 8.4), dpi=250, sharex=True)

    def shade(a):
        a.axvspan(0.5, 2.5, color='#eeeeee', zorder=0)
        a.axvspan(2.5, 4.5, color='#fff4dc', zorder=0)
        a.set_xlim(0.5, len(ep) + 0.5); a.set_xticks(ep); a.set_xlabel('Epoch')
        a.grid(axis='y', color='#dddddd', lw=0.8); a.set_axisbelow(True)
        for s in ('top', 'right'):
            a.spines[s].set_visible(False)

    a = axs[0]; shade(a)
    a.plot(ep, h['val_ber'], 'o-', color='#2e6aa1', lw=2, ms=5, label='validation (mixed attacks)')
    a.plot(ep, h['train_ber'], 's--', color='#7fa7cf', lw=1.4, ms=4, label='training')
    a.axhline(0.05, color='#c0392b', lw=1, ls=':'); a.text(12.4, 0.051, 'target 0.05', ha='right', va='bottom', fontsize=8.5, color='#c0392b')
    a.set_title('Bit error rate (BER)', fontsize=11, fontweight='bold'); a.set_ylim(0, 0.06); a.legend(fontsize=8.5, loc='upper left')

    a = axs[1]; shade(a)
    a.plot(ep, h['val_snr'], 'o-', color='#548a33', lw=2, ms=5, label='validation')
    a.plot(ep, h['train_snr'], 's--', color='#9cc58a', lw=1.4, ms=4, label='training')
    a.axhline(30, color='#c0392b', lw=1, ls=':'); a.text(0.7, 30.15, 'target 30 dB', fontsize=8.5, color='#c0392b')
    a.axhline(26, color='#b07a12', lw=1, ls=':'); a.text(12.4, 25.6, 'best-model minimum 26 dB', ha='right', va='top', fontsize=8.5, color='#b07a12')
    a.set_title('Signal-to-noise ratio (dB)', fontsize=11, fontweight='bold'); a.set_ylim(18, 32); a.legend(fontsize=8.5, loc='lower right', bbox_to_anchor=(1.0, 0.12))

    a = axs[2]; shade(a)
    a.plot(ep, h['val_presence_acc'], 'o-', color='#5b4ca6', lw=2, ms=5)
    a.set_title('Presence accuracy (validation)', fontsize=11, fontweight='bold'); a.set_ylim(0.94, 1.0)
    a.plot([12], [h['val_presence_acc'][-1]], marker='*', ms=15, color='#b07a12', zorder=5)
    a.annotate('selected\ncheckpoint', (12, h['val_presence_acc'][-1]), (9.3, 0.952), fontsize=8.5,
               arrowprops=dict(arrowstyle='->', color='#555555'))

    fig.text(0.5, 0.008, 'Grey: epochs 1–2, no attacks and no penalty.  Yellow: epochs 3–4, attacks on,\n'
             'quality penalty ramping in.  White: full training.', ha='center', fontsize=9, color='#444444')
    for a in axs[:2]:
        a.set_xlabel('')
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig('results/training_progress.png', facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    module_structure()
    training_progress()
    print('saved results/module_structure.png and results/training_progress.png')
