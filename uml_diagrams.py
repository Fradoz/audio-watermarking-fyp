"""Draws Figure 3.7 (use case diagram) and Figure 3.8 (misuse case diagram) for the FYP report.

Run:  python uml_diagrams.py   ->  results/use_case_diagram.png, results/misuse_case_diagram.png
"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle, FancyBboxPatch, Circle
from matplotlib.lines import Line2D

plt.rcParams['font.family'] = 'Arial'
os.makedirs('results', exist_ok=True)

RED = '#c0392b'
GREEN = '#2e7d32'
GREY = '#555555'
MIT_FILL = '#e3f4e4'


def new_fig(W, H, inches_w):
    fig = plt.figure(figsize=(inches_w, inches_w * H / W), dpi=180)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
    return fig, ax


def actor(ax, x, y, name, misuser=False, s=1.0):
    """Stick figure; (x, y) is the hip. Returns the anchor point for association lines."""
    col = 'black'
    head = Circle((x, y + 5.0 * s), 1.25 * s, fc='black' if misuser else 'white', ec=col, lw=1.6, zorder=3)
    ax.add_patch(head)
    ax.plot([x, x], [y, y + 3.75 * s], color=col, lw=1.6)
    ax.plot([x - 2.2 * s, x + 2.2 * s], [y + 2.6 * s, y + 2.6 * s], color=col, lw=1.6)
    ax.plot([x, x - 1.8 * s], [y, y - 3.2 * s], color=col, lw=1.6)
    ax.plot([x, x + 1.8 * s], [y, y - 3.2 * s], color=col, lw=1.6)
    ax.text(x, y - 4.4 * s, name, ha='center', va='top', fontsize=10, fontweight='bold', linespacing=1.15)
    return (x, y + 2.6 * s)


def uc(ax, cx, cy, w, h, text, kind='uc', fs=10):
    fc, ec, tc, ls = {'uc': ('white', 'black', 'black', '-'),
                      'mit': (MIT_FILL, GREEN, '#1b5e20', '-'),
                      'mis': ('black', 'black', 'white', '-'),
                      'gap': ('white', RED, RED, '--')}[kind]
    ax.add_patch(Ellipse((cx, cy), w, h, fc=fc, ec=ec, lw=1.5, ls=ls, zorder=2))
    ax.text(cx, cy, text, ha='center', va='center', fontsize=fs, color=tc, zorder=3, linespacing=1.15,
            fontweight='bold' if kind == 'mis' else 'normal')
    return dict(cx=cx, cy=cy, w=w, h=h)


def edge(e, side):
    return {'l': (e['cx'] - e['w'] / 2, e['cy']), 'r': (e['cx'] + e['w'] / 2, e['cy']),
            't': (e['cx'], e['cy'] + e['h'] / 2), 'b': (e['cx'], e['cy'] - e['h'] / 2)}[side]


def assoc(ax, p, q, color='black'):
    ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=1.1, zorder=1)


def dep(ax, p, q, label, color=GREY, rad=0.0, lpos=None, fs=8.5, ls='--'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=12, lw=1.1, color=color,
                                 linestyle=ls, connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0,
                                 zorder=1))
    if label:
        lx, ly = lpos if lpos else ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
        ax.text(lx, ly, label, fontsize=fs, color=color, style='italic', ha='center', va='center',
                bbox=dict(fc='white', ec='none', pad=0.6, alpha=0.9), zorder=4)


# =============================================================== use case diagram
def use_case_diagram():
    W, H = 100, 123.5
    fig, ax = new_fig(W, H, 9.6)
    ax.text(W / 2, 119.5, 'Use Case Diagram: Audio Watermarking System', ha='center', va='center',
            fontsize=13, fontweight='bold')
    ax.add_patch(Rectangle((20, 3), 60, 111, fc='none', ec='black', lw=1.6))
    ax.text(50, 111.3, 'Streamlit dashboard', ha='center', va='center', fontsize=10, style='italic')

    ew, eh = 26, 7.5
    embed = uc(ax, 36, 101, ew, eh, 'Embed watermark\n(download WAV)')
    warn = uc(ax, 66, 104.5, 22, 7, 'Warn: file already\nwatermarked', fs=9)
    logo = uc(ax, 36, 89, ew, eh, 'Embed / detect\nlogo watermark')
    upload = uc(ax, 66, 89, 22, 7, 'Upload WAV audio', fs=9.5)
    detect = uc(ax, 36, 75, ew, eh, 'Detect watermark\n(sync search)')
    verify = uc(ax, 36, 62, ew, eh, 'Verify ownership\nclaim')
    train = uc(ax, 66, 72, 22, 7, 'Train model', fs=9.5)
    metrics = uc(ax, 66, 60, 22, 7, 'View training\nmetrics', fs=9.5)
    spec = uc(ax, 36, 48, ew, eh, 'View spectrogram\nanalysis')
    robust = uc(ax, 50, 35, ew, eh, 'Run robustness\ntest')
    key = uc(ax, 64, 22, 26, eh, 'Manage secret key\n(view fingerprint)')
    deploy = uc(ax, 64, 10, 26, eh, 'Deploy model\ncheckpoint')

    owner = actor(ax, 8, 93, 'Content Owner\n(producer, studio)')
    verifier = actor(ax, 8, 58, 'Verifier\n(researcher, student)')
    mle = actor(ax, 92, 64, 'ML Engineer')
    admin = actor(ax, 92, 16, 'System\nAdministrator')

    for e in (embed, logo):
        assoc(ax, owner, edge(e, 'l'))
    for e in (detect, verify, spec, robust):
        assoc(ax, verifier, edge(e, 'l'))
    for e in (train, metrics):
        assoc(ax, mle, edge(e, 'r'))
    assoc(ax, mle, (robust['cx'] + robust['w'] / 2 - 1.5, robust['cy'] + 1.5))
    for e in (key, deploy):
        assoc(ax, admin, edge(e, 'r'))

    dep(ax, (embed['cx'] + 10, embed['cy'] - 2.6), (upload['cx'] - 8, upload['cy'] + 2.6), '«include»',
        lpos=(52.5, 96))
    dep(ax, edge(logo, 'r'), edge(upload, 'l'), '«include»', lpos=(51, 90.4))
    dep(ax, (detect['cx'] + 10, detect['cy'] + 2.6), (upload['cx'] - 8, upload['cy'] - 2.6), '«include»',
        lpos=(53, 80.2))
    dep(ax, edge(verify, 't'), edge(detect, 'b'), '«include»', lpos=(43.5, 68.5))
    dep(ax, edge(warn, 'l'), (embed['cx'] + 11, embed['cy'] + 2.2), '«extend»', lpos=(53, 106.8))

    fig.savefig('results/use_case_diagram.png', facecolor='white')
    plt.close(fig)


# =============================================================== misuse case diagram
def misuse_case_diagram():
    W, H = 144, 106
    fig, ax = new_fig(W, H, 14.4)
    ax.text(50, 102.1, 'Misuse Case Diagram: Audio Watermarking System', ha='center', va='center',
            fontsize=14, fontweight='bold')
    ax.add_patch(Rectangle((15, 2.5), 101, 95, fc='none', ec='black', lw=1.6))

    UCX, UCW = 26, 17
    MX, MW = 61, 25          # mitigations
    SX, SW = 97, 26          # misuse cases
    RH = 6.6

    rows = [  # (y, misuse text, mitigation text, mitigation kind, misuser, use case key)
        (90.5, 'Upload corrupted /\nunsupported file', 'Input checks (WAV only,\n≥ 1 s, errors caught)', 'mit', 'mal', 'embed'),
        (81.5, 'Strip watermark (noise,\nfilter, MP3 / AAC)', 'Robustness training\n(Attack Layer)', 'mit', 'pirate', 'detect'),
        (72.5, 'Crop, trim or change\nplayback speed', 'Sync + speed search\n(FFT, strict thresholds)', 'mit', 'pirate', 'detect'),
        (63.5, 'Tempo-only or pitch-only\nchange; block averaging', 'No mitigation\n(known limitation)', 'gap', 'pirate', 'detect'),
        (54.5, 'Forge an Owner ID', 'Secret-key carriers\n(HMAC-SHA-256)', 'mit', 'forger', 'verify'),
        (45.5, 'Overwrite with own\nwatermark', 'Already-watermarked\nwarning', 'mit', 'forger', 'verify'),
        (36.5, 'False ownership\nclaim', 'Exact ID match +\npresence score ≥ 0.5', 'mit', 'forger', 'verify'),
        (27.5, 'Steal / tamper with\nmodel checkpoint', 'Weights-only loading;\nmodel needs the key', 'mit', 'mladv', 'train'),
        (18.5, 'Poison training\ndata', 'No mitigation (fixed\npublic dataset)', 'gap', 'mladv', 'train'),
        (9.5, 'Leak / lose the\nsecret key', 'Key kept outside model;\nfingerprint shown only', 'mit', 'mladv', 'key'),
    ]

    ucs = {
        'embed': uc(ax, UCX, 90.5, UCW, RH, 'Embed\nwatermark'),
        'detect': uc(ax, UCX, 72.5, UCW, RH, 'Detect\nwatermark'),
        'verify': uc(ax, UCX, 49.5, UCW, RH, 'Verify\nownership'),
        'train': uc(ax, UCX, 23.0, UCW, RH, 'Train / deploy\nmodel'),
        'key': uc(ax, UCX, 9.5, UCW, RH, 'Manage\nsecret key'),
    }
    dep(ax, edge(ucs['verify'], 't'), edge(ucs['detect'], 'b'), '«include»', lpos=(UCX + 4.8, 61))

    mis_nodes = {}
    for y, mtext, gtext, gkind, who, target in rows:
        m = uc(ax, SX, y, SW, RH, mtext, kind='mis', fs=9)
        g = uc(ax, MX, y, MW, RH, gtext, kind=gkind, fs=8.8)
        mis_nodes.setdefault(who, []).append(m)
        if gkind == 'mit':
            dep(ax, edge(g, 'r'), edge(m, 'l'), None, color=GREEN)
        # «threatens»: leave the misuse case from below, run left in the gap under the row, into the use case
        ty = y - RH / 2 - 1.25
        u = ucs[target]
        ax.plot([SX - 6, SX - 6, 41], [y - RH / 2 + 0.25, ty, ty], color=RED, lw=1.1, zorder=1)
        ax.add_patch(FancyArrowPatch((41, ty), edge(u, 'r'), arrowstyle='-|>', mutation_scale=12, lw=1.1,
                                     color=RED, shrinkA=0, shrinkB=0, zorder=1))
    # the secret key also mitigates overwriting
    dep(ax, (MX + 9, 54.5 - 3.0), (SX - 11.5, 45.5 + 2.6), None, color=GREEN)

    # stereotype labels on the first row of each kind, explained in the legend
    ax.text((MX + MW / 2 + SX - SW / 2) / 2, 92.6, '«mitigates»', fontsize=8.5, color=GREEN, style='italic',
            ha='center', va='center')
    ax.text(50, 90.5 - RH / 2 - 1.25 + 1.2, '«threatens»', fontsize=8.5, color=RED, style='italic',
            ha='center', va='center')

    # legitimate actors
    owner = actor(ax, 6.5, 88, 'Content\nOwner', s=0.95)
    verifier = actor(ax, 6.5, 59, 'Verifier', s=0.95)
    mle = actor(ax, 6.5, 30, 'ML\nEngineer', s=0.95)
    admin = actor(ax, 6.5, 8.5, 'System\nAdmin', s=0.95)
    assoc(ax, owner, edge(ucs['embed'], 'l'))
    assoc(ax, verifier, edge(ucs['detect'], 'l')); assoc(ax, verifier, edge(ucs['verify'], 'l'))
    assoc(ax, mle, edge(ucs['train'], 'l'))
    assoc(ax, admin, edge(ucs['key'], 'l'))

    # misusers
    pos = {'mal': (130, 87.5, 'Malicious\nUser'), 'pirate': (130, 70, 'Pirate /\nContent Thief'),
           'forger': (130, 43, 'Forger /\nImpersonator'), 'mladv': (130, 15, 'ML Adversary /\nInsider')}
    for k, (x, y, name) in pos.items():
        a = actor(ax, x, y, name, misuser=True, s=0.95)
        for m in mis_nodes[k]:
            assoc(ax, a, edge(m, 'r'))

    # legend (top right)
    lx, ly, lw_ = 96, 98.6, 46
    ax.add_patch(FancyBboxPatch((lx, ly), lw_, 7.0, boxstyle='round,pad=0,rounding_size=0.8', fc='#fafafa',
                                ec='#999999', lw=1))
    colx = [lx + 3.5, lx + 18.5, lx + 33]
    items = [('uc', 'Use case'), ('mit', 'Mitigation'), ('mis', 'Misuse case'), ('gap', 'Unmitigated')]
    for i, (k, t) in enumerate(items):
        cx, cy = colx[i % 3], ly + 5.0 - (i // 3) * 3.1
        uc(ax, cx, cy, 4.6, 2.2, '', kind=k)
        ax.text(cx + 3.0, cy, t, fontsize=8.5, va='center')
    yy = ly + 1.9
    ax.add_line(Line2D([colx[1] - 2.3, colx[1] + 2.3], [yy, yy], color=RED, lw=1.3))
    ax.text(colx[1] + 3.0, yy, 'threatens', fontsize=8.5, va='center', color=RED)
    ax.add_line(Line2D([colx[2] - 2.3, colx[2] + 2.3], [yy, yy], color=GREEN, lw=1.3, ls='--'))
    ax.text(colx[2] + 3.0, yy, 'mitigates', fontsize=8.5, va='center', color=GREEN)

    fig.savefig('results/misuse_case_diagram.png', facecolor='white')
    plt.close(fig)


# =============================================================== system flowchart (Figure 3.6)
def flowchart():
    W, H = 100, 173.6
    fig, ax = new_fig(W, H, 8.6)
    from matplotlib.patches import Polygon

    def node(cx, cy, w, text, h=6.4, shape='box', fs=10.5):
        if shape == 'box':
            ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle='round,pad=0,rounding_size=1.8',
                                        fc='white', ec='black', lw=1.3, zorder=2))
        elif shape == 'oval':
            ax.add_patch(Ellipse((cx, cy), w, h, fc='white', ec='black', lw=1.3, zorder=2))
        else:  # diamond
            ax.add_patch(Polygon([(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)],
                                 closed=True, fc='white', ec='black', lw=1.3, zorder=2))
        ax.text(cx, cy, text, ha='center', va='center', fontsize=fs, zorder=3, linespacing=1.2)
        return dict(cx=cx, cy=cy, w=w, h=h)

    def line(pts, arrow=True, label=None, lpos=None):
        xs, ys = zip(*pts)
        ax.plot(xs[:-1] + (xs[-1],) if not arrow else xs[:-1], ys[:-1] if arrow else ys, color='black', lw=1.2,
                zorder=1) if False else None
        for (x0, y0), (x1, y1) in zip(pts[:-2], pts[1:-1]):
            ax.plot([x0, x1], [y0, y1], color='black', lw=1.2, zorder=1)
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>' if arrow else '-', mutation_scale=13,
                                     lw=1.2, color='black', shrinkA=0, shrinkB=0, zorder=1))
        if label:
            ax.text(*lpos, label, fontsize=9.5, ha='center', va='center',
                    bbox=dict(fc='white', ec='none', pad=0.8), zorder=4)

    T = lambda n: (n['cx'], n['cy'] + n['h'] / 2)
    B = lambda n: (n['cx'], n['cy'] - n['h'] / 2)
    Lf = lambda n: (n['cx'] - n['w'] / 2, n['cy'])
    R = lambda n: (n['cx'] + n['w'] / 2, n['cy'])

    EX, DX, BW = 24, 63, 32
    start = node(80, 167, 18, 'Start', h=6, shape='oval')
    inp = node(80, 157, 30, 'User input\naudio file (WAV) + Owner ID')
    sel = node(63, 145.5, 30, 'Select operation', h=9.5, shape='dia')
    line([B(start), T(inp)])
    line([(inp['cx'] - 6, inp['cy'] - inp['h'] / 2), (inp['cx'] - 6, 147.6)])

    # ---- embed path
    e1 = node(EX, 133.0, BW, 'Load audio\nmono, resample to 16 kHz', h=6)
    e2 = node(EX, 124.4, BW, 'Check for an existing watermark\nwarn before overwriting', h=6)
    e3 = node(EX, 115.8, BW, 'Owner ID → 16-bit payload', h=6)
    e4 = node(EX, 107.2, BW, 'Split into 1-second segments', h=6)
    e5 = node(EX, 98.6, BW, 'Encoder adds keyed carriers\n(secret key) to each segment', h=6)
    e6 = node(EX, 90.0, BW, 'Rebuild waveform\nsave watermarked WAV', h=6)
    e7 = node(EX, 81.4, BW, 'Proof: run detector on\noriginal and watermarked file', h=6)
    line([Lf(sel), (EX, sel['cy']), T(e1)], label='Embed', lpos=(EX + 7, sel['cy'] + 1.8))
    for a, b in ((e1, e2), (e2, e3), (e3, e4), (e4, e5), (e5, e6), (e6, e7)):
        line([B(a), T(b)])

    # ---- detect / verify path
    d1 = node(DX, 133, BW, 'Load audio\nmono, resample to 16 kHz')
    d2 = node(DX, 122.5, BW, 'Sync + speed search (FFT): align\nsegments, undo a speed change')
    d3 = node(DX, 112, BW, 'Split into 1-second segments\nfrom that offset')
    d4 = node(DX, 101.5, BW, 'Decoder: presence score and\n16 bit probabilities per segment')
    d5 = node(DX, 91, BW, 'Average over all segments')
    d6 = node(DX, 76, 28, 'Presence ≥ 0.5?', h=9.5, shape='dia')
    d7 = node(DX, 64.5, BW, 'Threshold bits (p ≥ 0.5 → 1)\ndecode Owner ID')
    d8 = node(DX, 53.5, 28, 'Claimed ID given?', h=9.5, shape='dia')
    d9 = node(DX, 41, 38, 'Bits differing from claimed ID\n≤ threshold (default 0)?', h=11, shape='dia', fs=9.8)
    ok = node(48, 29.5, 26, 'Ownership verified')
    nok = node(78, 29.5, 26, 'Not verified\nshow the real Owner ID')
    nowm = node(26, 41, 24, 'No watermark found')
    line([B(sel), T(d1)], label='Detect / Verify', lpos=(DX + 9, 139))
    for a, b in ((d1, d2), (d2, d3), (d3, d4), (d4, d5), (d5, d6)):
        line([B(a), T(b)])
    line([B(d6), T(d7)], label='Yes', lpos=(DX + 3, 69.6))
    line([Lf(d6), (nowm['cx'], d6['cy']), T(nowm)], label='No', lpos=(40, d6['cy'] + 1.6))
    line([B(d7), T(d8)])
    line([B(d8), T(d9)], label='Yes', lpos=(DX + 3, 47.3))
    line([(d9['cx'] - 9.5, d9['cy'] - 2.75), (ok['cx'], d9['cy'] - 2.75), T(ok)], label='Yes', lpos=(46, 37.3))
    line([(d9['cx'] + 9.5, d9['cy'] - 2.75), (nok['cx'], d9['cy'] - 2.75), T(nok)], label='No', lpos=(80, 37.3))

    # ---- result and loop
    res = node(DX, 19.5, 40, 'Display result\nOwner ID, presence, BER, confidence')
    cont = node(DX, 8.6, 22, 'Continue?', h=8, shape='dia')
    end = node(DX + 25, 8.6, 14, 'End', h=5.5, shape='oval')
    line([B(ok), (ok['cx'], res['cy'] + res['h'] / 2)])
    line([B(nok), (nok['cx'], res['cy'] + res['h'] / 2)])
    line([B(nowm), (nowm['cx'], res['cy'] + 1.2), (res['cx'] - res['w'] / 2, res['cy'] + 1.2)])
    line([Lf(e7), (5, e7['cy']), (5, res['cy'] - 1.2), (res['cx'] - res['w'] / 2, res['cy'] - 1.2)])
    line([R(d8), (94, d8['cy']), (94, res['cy']), R(res)], label='No', lpos=(94, 47))
    line([B(res), T(cont)])
    line([R(cont), Lf(end)], label='No', lpos=(78.5, 10.2))
    line([Lf(cont), (8.5, cont['cy']), (8.5, 2.5), (98, 2.5), (98, inp['cy']), R(inp)])
    ax.text(10, cont['cy'] + 1.5, 'Yes', fontsize=9.5, ha='center', va='center')

    fig.savefig('results/system_flowchart.png', facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    use_case_diagram()
    misuse_case_diagram()
    flowchart()
    print('saved results/use_case_diagram.png, misuse_case_diagram.png and system_flowchart.png')
