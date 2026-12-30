"""Draws Figure 3.5 (system architecture diagram) for the FYP report.

Run:  python architecture_diagram.py   ->  results/architecture_diagram.png
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

W, H = 100, 107.4            # drawing units; aspect matches the report's image slot
fig = plt.figure(figsize=(12, 12 * H / W), dpi=200)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
plt.rcParams['font.family'] = 'Arial'

BLUE = ('#e4eff9', '#2e6aa1')
GREEN = ('#e8f2e2', '#548a33')
PURPLE = ('#eeeaf8', '#5b4ca6')
KEY = ('#fff4dc', '#b07a12')


def panel(x0, y0, x1, y1, colours, title, subtitle=''):
    fill, edge = colours
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=1.8',
                                fc=fill, ec=edge, lw=2.2))
    t = ax.text(x0 + 1.5, y1 - 2.3, title, fontsize=15, fontweight='bold', va='center')
    if subtitle:
        fig.canvas.draw()
        bb = t.get_window_extent().transformed(ax.transData.inverted())
        ax.text(bb.x1 + 0.8, y1 - 2.3, subtitle, fontsize=10.5, va='center')


def box(cx, cy, w, title, sub, h=5.6, colours=None):
    fc, ec = ('white', 'black') if colours is None else colours
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle='round,pad=0,rounding_size=1.6',
                                fc=fc, ec=ec, lw=1.5))
    ax.text(cx, cy + 0.95, title, fontsize=12.5, fontweight='bold', ha='center', va='center')
    ax.text(cx, cy - 1.15, sub, fontsize=9.6, ha='center', va='center')
    return dict(cx=cx, cy=cy, w=w, h=h)


def top(b): return (b['cx'], b['cy'] + b['h'] / 2)
def bot(b): return (b['cx'], b['cy'] - b['h'] / 2)
def left(b): return (b['cx'] - b['w'] / 2, b['cy'])
def right(b): return (b['cx'] + b['w'] / 2, b['cy'])


def arrow(p, q, rad=0.0, label=None, lpos=None, dashed=False):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=16, lw=1.4, color='black',
                                 connectionstyle=f'arc3,rad={rad}', linestyle='--' if dashed else '-',
                                 shrinkA=0, shrinkB=0))
    if label:
        ax.text(*lpos, label, fontsize=10.5, ha='left', va='center',
                bbox=dict(fc='white', ec='none', pad=1.2))


# ---------------------------------------------------------------- data layer
panel(2, 70, 42, 105.5, BLUE, 'Data layer')
dx, dw = 22, 36
d1 = box(dx, 97, dw, 'GTZAN dataset', '1,000 clips, 10 genres (999 usable)')
d2 = box(dx, 89, dw, 'Preprocessing', 'Mono, resample to 16 kHz, peak-normalise to [-1, 1]')
d3 = box(dx, 81, dw, 'Segmentation', '1-second windows (16,000 samples)')
d4 = box(dx, 73.6, dw, 'File-level split', '70% train / 15% validation / 15% test', h=5.2)
for a, b in ((d1, d2), (d2, d3), (d3, d4)):
    arrow(bot(a), top(b))

# ---------------------------------------------------------------- training layer
panel(58, 72, 98, 105.5, BLUE, 'Training layer')
tx, tw = 78, 36
t1 = box(tx, 97, tw, 'Loss', 'bit BCE + presence BCE + SNR hinge penalty')
t2 = box(tx, 88, tw, 'Curriculum + Adam optimiser', 'no attacks first, then attacks and quality penalty')
t3 = box(tx, 77.5, tw, 'Checkpoint selection', 'val SNR ≥ 26 dB, lowest BER + presence error')
arrow(bot(t1), top(t2)); arrow(bot(t2), top(t3))

# ---------------------------------------------------------------- model layer
panel(2, 1.5, 55, 66, GREEN, 'Model layer', '(spread-spectrum carriers + learned networks)')
mx, mw = 19.5, 31
m1 = box(mx, 56.5, mw, 'Owner ID → 16-bit payload', 'each bit mapped to +1 / −1')
m2 = box(mx, 47.5, mw, 'Carrier bank', '16 keyed pseudo-random carriers, 150–3,800 Hz')
m3 = box(mx, 38.5, mw, 'Watermark encoder', 'loudness envelope × learned CNN gain × carriers')
m4 = box(mx, 29.5, mw, 'Attack layer', '6 attacks in training, 8 in evaluation')
m5 = box(mx, 18.0, mw, 'Watermark decoder', 'learned filter → correlation with carriers')
m6 = box(mx, 7.5, mw, 'Outputs', '16 bit probabilities + presence score')
for a, b in ((m1, m2), (m2, m3), (m3, m4), (m4, m5), (m5, m6)):
    arrow(bot(a), top(b))

sx, sw = 45.5, 17.5
k = box(sx, 47.5, sw, 'Secret key', '256-bit → HMAC-SHA-256', colours=KEY)
arrow(left(k), right(m2))
sy = box(sx, 23.7, sw, 'Sync + speed search', 'FFT offset, undo speed', colours=('white', 'black'))
arrow((m4['cx'] + mw / 2, m4['cy'] - 1.5), (sx, sy['cy'] + sy['h'] / 2), rad=-0.25)
arrow(bot(sy), (m5['cx'] + mw / 2, m5['cy'] + 0.5), rad=-0.25)
ax.text(sx, 15.3, 'detection only: aligns trimmed,\nexcerpted and re-speeded files', fontsize=9, ha='center', va='center', style='italic')

# ---------------------------------------------------------------- application layer
panel(58, 1.5, 98, 62, PURPLE, 'Application layer', '(Streamlit dashboard, 7 pages)')
ax_, aw = 78, 37
a1 = box(ax_, 52.5, aw, 'Embed', 'hide Owner ID; warn if already watermarked')
a2 = box(ax_, 40.5, aw, 'Detect / Verify', 'sync search, read Owner ID, check a claimed ID')
a3 = box(ax_, 28.5, aw, 'Robustness test', 'attack an existing file, or benchmark')
a4 = box(ax_, 16.5, aw, 'Spectrogram, Logo, Training metrics', 'visual evidence and training curves')
ax.text(ax_, 7.2, 'Sidebar shows key fingerprint only (never the key)', fontsize=9.6, ha='center',
        va='center', style='italic')

# ---------------------------------------------------------------- cross-layer arrows
arrow((d4['cx'] + 8, d4['cy'] - d4['h'] / 2), (58, 95), rad=0.35, label='segments', lpos=(46.2, 82.5))
# predictions: routed through the gap between the model and application panels
gx = 56.5
ax.plot([m6['cx'] + mw / 2, gx, gx], [m6['cy'], m6['cy'], 91], color='black', lw=1.4)
arrow((gx, 91), (58, 91))
ax.text(gx, 34, 'predictions', fontsize=10.5, rotation=90, ha='center', va='center',
        bbox=dict(fc='white', ec='none', pad=1.2))
arrow(bot(t3), (78, 62), label='best_model.pt', lpos=(79.2, 67.5))

import os
os.makedirs('results', exist_ok=True)
fig.savefig('results/architecture_diagram.png', dpi=200, facecolor='white')
print('saved results/architecture_diagram.png')
