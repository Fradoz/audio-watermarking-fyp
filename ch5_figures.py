"""Draws the Chapter 5 figures for the FYP report from the saved test results.

Run:  python ch5_figures.py
  -> results/snr_by_genre.png, results/presence_scores.png, results/crop_outcomes.png,
     results/speed_outcomes.png (only if results/speed_test.csv exists)
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'Arial'
BLUE, ORANGE, GREY, RED = '#2e6aa1', '#d9822b', '#b9b9b9', '#c0392b'
INK, MUTED = '#222222', '#666666'


def tidy(ax, grid='x'):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.spines['left'].set_color('#999999'); ax.spines['bottom'].set_color('#999999')
    ax.grid(axis=grid, color='#e3e3e3', lw=0.8); ax.set_axisbelow(True)
    ax.tick_params(colors=INK, labelsize=9.5)


def genre(f):
    return f.str.split('_').str[1]


# ============================================================ Figure: SNR per song, by genre
def snr_by_genre():
    m = pd.read_csv('results/mp3_test.csv')
    w = m[m.codec == 'wav (no codec)'].copy()
    w['genre'] = genre(w.file).replace({'hiphop': 'hip-hop'})
    order = w.groupby('genre').snr_db.mean().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=250)
    rng = np.random.default_rng(0)
    for i, g in enumerate(order):
        v = w[w.genre == g].snr_db.values
        ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=16, color=BLUE, alpha=0.55, lw=0)
        ax.plot([v.mean()] * 2, [i - 0.32, i + 0.32], color=INK, lw=2)
        ax.text(31.9, i, f'{v.mean():.1f}', va='center', ha='left', fontsize=9, color=INK)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f'{g} (n={(w.genre == g).sum()})' for g in order])
    ax.axvline(30, color=RED, lw=1, ls=':')
    ax.text(30.05, len(order) - 0.35, 'target 30 dB', color=RED, fontsize=8.5, va='bottom')
    ax.axvline(26, color=MUTED, lw=1, ls=':')
    ax.text(26.05, len(order) - 0.35, 'selection minimum 26 dB', color=MUTED, fontsize=8.5, va='bottom')
    ax.text(31.9, len(order) - 0.35, 'mean', fontsize=8.5, color=MUTED, va='bottom')
    ax.set_xlim(24.5, 32.6); ax.set_ylim(-0.6, len(order) + 0.1)
    ax.set_xlabel('SNR of the watermarked song (dB, higher = quieter watermark)', fontsize=10)
    tidy(ax)
    fig.text(0.01, 0.01, 'Dots: one test song each (150 songs).  Bars: genre mean.', fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig('results/snr_by_genre.png', facecolor='white'); plt.close(fig)


# ============================================================ Figure: presence scores, watermarked vs clean
def presence_scores():
    m = pd.read_csv('results/mp3_test.csv')
    c = pd.read_csv('results/crop_test.csv'); c = c[c['sync'] == True]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.5), dpi=250, sharey=True)
    bins = np.linspace(0, 1, 41)
    panels = [(axs[0], m.presence, m.clean_presence, 'Full songs, all six codecs\n(900 watermarked, 900 clean files)'),
              (axs[1], c[c.scenario == '3 s excerpt'].presence, c[c.scenario == '3 s excerpt'].clean_presence,
               '3-second excerpts\n(150 watermarked, 150 clean files)')]
    for ax, wm, cl, title in panels:
        ax.hist(cl, bins=bins, color=ORANGE, alpha=0.85, edgecolor='white', lw=0.6)
        ax.hist(wm, bins=bins, color=BLUE, alpha=0.85, edgecolor='white', lw=0.6)
        ax.axvline(0.5, color=INK, lw=1, ls='--')
        ax.set_yscale('log'); ax.set_xlim(0, 1)
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlabel('Presence score', fontsize=10)
        tidy(ax, 'y')
    axs[0].set_ylabel('Number of files (log scale)', fontsize=10)
    axs[0].text(0.06, 400, 'clean', color=ORANGE, fontsize=10, fontweight='bold')
    axs[0].text(0.80, 400, 'watermarked', color=BLUE, fontsize=10, fontweight='bold', ha='center')
    axs[0].text(0.52, 1.6, 'threshold 0.5', fontsize=8.5, color=INK)
    fig.tight_layout()
    fig.savefig('results/presence_scores.png', facecolor='white'); plt.close(fig)


def outcome_bars(rows, labels, path, height):
    """rows: list of (exact, wrong, missed) fractions; horizontal 100% stacked bars."""
    fig, ax = plt.subplots(figsize=(7.2, height), dpi=250)
    y = np.arange(len(rows))[::-1]
    for yi, (e, w, n) in zip(y, rows):
        left = 0
        for v, col in ((e, BLUE), (w, ORANGE), (n, GREY)):
            if v > 0:
                ax.barh(yi, v * 100, left=left, color=col, height=0.62, edgecolor='white', lw=1.5)
            left += v * 100
        lab = '100%' if e == 1 else ('0%' if e == 0 else f'{e * 100:.1f}%')
        ax.text(101, yi, lab, va='center', fontsize=9, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlim(0, 109); ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel('Share of songs (%)', fontsize=10)
    tidy(ax)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label='exact Owner ID'), Patch(color=ORANGE, label='wrong Owner ID'),
                       Patch(color=GREY, label='no watermark found')], fontsize=8.5, ncol=3,
              loc='lower center', bbox_to_anchor=(0.45, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(path, facecolor='white'); plt.close(fig)


# ============================================================ Figure: cropping outcomes
def crop_outcomes():
    c = pd.read_csv('results/crop_test.csv'); c = c[c['sync'] == True]
    order = [('no crop', 'Full 30 s song'), ('trim start (<1 s)', 'Start trimmed'),
             ('trim start and end', 'Start and end trimmed'), ('trim start + MP3 128 kbps', 'Trimmed + MP3 128 kbps'),
             ('10 s excerpt', '10 s excerpt'), ('5 s excerpt', '5 s excerpt'), ('3 s excerpt', '3 s excerpt')]
    rows = []
    for k, _ in order:
        s = c[c.scenario == k]
        e = s.exact_id.mean(); f = s.found.mean()
        rows.append((e, f - e, 1 - f))
    outcome_bars(rows, [l for _, l in order], 'results/crop_outcomes.png', 3.6)


# ============================================================ Figure: speed-test outcomes
def speed_outcomes():
    if not os.path.exists('results/speed_test.csv'):
        return
    s = pd.read_csv('results/speed_test.csv')
    order = list(dict.fromkeys(s.scenario))
    rows, labels = [], []
    for k in order:
        r = s[s.scenario == k]
        e = r.exact_id.mean(); f = r.found.mean()
        rows.append((e, f - e, 1 - f))
        labels.append(k.replace('averaging attack', 'block averaging').replace('speed ', 'speed ±'))
    outcome_bars(rows, labels, 'results/speed_outcomes.png', 5.6)


if __name__ == '__main__':
    os.makedirs('results', exist_ok=True)
    snr_by_genre(); presence_scores(); crop_outcomes(); speed_outcomes()
    print('saved Chapter 5 figures in results/')
