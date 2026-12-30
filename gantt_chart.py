"""Draw the project Gantt chart (Figure 3.2) for the FYP report.

Edit ROWS below to change the timeline, then run:
    py -3.11 gantt_chart.py
It writes results/gantt_chart.png (landscape) and results/gantt_chart_rotated.png
(rotated 90 degrees to fill a portrait report page, as in the report).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
from PIL import Image

# Columns: FYP 1 weeks 4-14, then FYP 2 weeks 1-14
FYP1_WEEKS = list(range(4, 15))
FYP2_WEEKS = list(range(1, 15))
def col(fyp, week):
    return FYP1_WEEKS.index(week) if fyp == 1 else len(FYP1_WEEKS) + FYP2_WEEKS.index(week)
NCOL = len(FYP1_WEEKS) + len(FYP2_WEEKS)

# kind: "phase" (dark band + bar), "done", "plan" (hatched), "mile" (diamonds at weeks)
ROWS = [
    ("Phase 1: Problem identification", "phase", 1, (4, 5)),
    ("Review related literature", "done", 1, (4, 4)),
    ("Problem statement and gap", "done", 1, (4, 5)),
    ("Phase 2: Define objectives", "phase", 1, (5, 6)),
    ("Objectives and scope", "done", 1, (5, 6)),
    ("System requirements", "done", 1, (6, 6)),
    ("Phase 3: Design and development", "phase", [(1, 7, 14), (2, 1, 4)], None),
    ("System architecture", "done", 1, (7, 8)),
    ("Use case and misuse case diagrams", "done", 1, (8, 9)),
    ("Flowchart and dashboard design", "done", 1, (10, 11)),
    ("Python, PyTorch and Streamlit setup", "done", 1, (12, 14)),
    ("Iteration 1: U-Net prototype and diagnosis", "done", 2, (1, 1)),
    ("Iteration 2: carrier model and Attack Layer", "done", 2, (1, 2)),
    ("Streamlit dashboard (7 pages)", "done", 2, (2, 3)),
    ("Iteration 3: sync, key, speed search, protected mode", "done", 2, (3, 4)),
    ("Phase 4: Demonstration", "phase", 2, (6, 13)),
    ("Demo files and backup screenshots", "done", 2, (6, 6)),
    ("Rehearse the dashboard demonstration", "plan", 2, (7, 12)),
    ("Phase 5: Evaluation", "phase", 2, (2, 12)),
    ("GTZAN data pipeline and training", "done", 2, (2, 2)),
    ("BER, SNR and robustness testing", "done", 2, (2, 3)),
    ("Real codec and cropping tests", "done", 2, (2, 3)),
    ("Key, speed, false-alarm, protected-mode tests", "done", 2, (4, 4)),
    ("Classical baseline and test cases", "done", 2, (5, 6)),
    ("Ethics approval, user and listening test", "plan", 2, (7, 12)),
    ("Phase 6: Communication", "phase", 2, (3, 14)),
    ("Supervisor meetings (log book)", "mile", 2, [3, 6]),
    ("Write and update the report", "done", 2, (3, 6)),
    ("Corrections from supervisor feedback", "plan", 2, (7, 12)),
    ("FYP 2 presentation", "mile", 2, [13]),
    ("Final report submission", "mile", 2, [14]),
]

C = {
    "dark": "#2B2B2B", "grid": "#C8C8C8", "alt": "#F3F3F3",
    1: ("#5E9E47", "#A9CF97"),   # FYP 1: phase bar, task bar
    2: ("#E0A800", "#F2C76A"),   # FYP 2: phase bar, task bar
    "plan": "#FFFFFF", "mile": "#B03A2E",
}

def draw(out_png):
    label_w = 9.5            # width of the activity column, in column units
    n = len(ROWS)
    fig_w, fig_h = 17.01, 9.82
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=200)
    ax.set_xlim(-label_w, NCOL)
    ax.set_ylim(n + 2.0, -2.2)
    ax.axis("off")

    # header
    ax.add_patch(Rectangle((-label_w, -2.2), label_w, 2.2, fc="#D9D9D9", ec=C["grid"], lw=0.8))
    ax.text(-label_w / 2, -1.1, "Activity", ha="center", va="center", fontsize=15, weight="bold")
    for fyp, weeks, x0 in ((1, FYP1_WEEKS, 0), (2, FYP2_WEEKS, len(FYP1_WEEKS))):
        ax.add_patch(Rectangle((x0, -2.2), len(weeks), 1.1, fc=C["dark"], ec="white", lw=1.2))
        ax.text(x0 + len(weeks) / 2, -1.65, f"FYP {fyp}", ha="center", va="center", color="white", fontsize=14, weight="bold")
        for i, w in enumerate(weeks):
            ax.add_patch(Rectangle((x0 + i, -1.1), 1, 1.1, fc=C["dark"], ec="#666666", lw=0.6))
            ax.text(x0 + i + 0.5, -0.55, str(w), ha="center", va="center", color="white", fontsize=10.5)

    for r, (label, kind, fyp, span) in enumerate(ROWS):
        y = r
        phase = kind == "phase"
        bg = C["dark"] if phase else (C["alt"] if r % 2 else "white")
        ax.add_patch(Rectangle((-label_w, y), label_w, 1, fc=bg, ec=C["grid"], lw=0.6))
        ax.text(-label_w + 0.25, y + 0.52, label, ha="left", va="center", fontsize=11.5 if phase else 10.5,
                color="white" if phase else "#111111", weight="bold" if phase else "normal")
        for c in range(NCOL):
            ax.add_patch(Rectangle((c, y), 1, 1, fc="#FAFAFA" if not phase else "#EDEDED", ec=C["grid"], lw=0.5))
        if phase and isinstance(fyp, list):
            for f_, a_, b_ in fyp:
                ax.add_patch(Rectangle((col(f_, a_), y + 0.08), col(f_, b_) + 1 - col(f_, a_), 0.84, fc=C[f_][0], ec="none"))
            continue
        bar_dark, bar_light = C[fyp]
        if kind == "mile":
            for w in span:
                cx, cy = col(fyp, w) + 0.5, y + 0.5
                ax.add_patch(Polygon([(cx, cy - 0.42), (cx + 0.42, cy), (cx, cy + 0.42), (cx - 0.42, cy)],
                                     closed=True, fc=C["mile"], ec="black", lw=0.6))
            continue
        a, b = span
        x0, x1 = col(fyp, a), col(fyp, b) + 1
        if phase:
            ax.add_patch(Rectangle((x0, y + 0.08), x1 - x0, 0.84, fc=bar_dark, ec="none"))
        elif kind == "done":
            ax.add_patch(Rectangle((x0, y + 0.18), x1 - x0, 0.64, fc=bar_light, ec=bar_dark, lw=0.8))
        else:
            ax.add_patch(Rectangle((x0, y + 0.18), x1 - x0, 0.64, fc=C["plan"], ec=bar_dark, lw=1.0, hatch="////"))

    # divider between FYP 1 and FYP 2
    ax.plot([len(FYP1_WEEKS)] * 2, [-2.2, n], color=C["dark"], lw=2)

    # legend
    ly = n + 1.0
    items = [("phase", "Phase"), ("done", "Completed task"), ("plan", "Planned task"), ("mile", "Milestone")]
    x = -label_w + 0.3
    for kind, text in items:
        if kind == "phase":
            ax.add_patch(Rectangle((x, ly - 0.32), 1.2, 0.64, fc=C[2][0], ec="none"))
        elif kind == "done":
            ax.add_patch(Rectangle((x, ly - 0.32), 1.2, 0.64, fc=C[2][1], ec=C[2][0], lw=0.8))
        elif kind == "plan":
            ax.add_patch(Rectangle((x, ly - 0.32), 1.2, 0.64, fc="white", ec=C[2][0], lw=1.0, hatch="////"))
        else:
            cx = x + 0.6
            ax.add_patch(Polygon([(cx, ly - 0.42), (cx + 0.42, ly), (cx, ly + 0.42), (cx - 0.42, ly)],
                                 closed=True, fc=C["mile"], ec="black", lw=0.6))
        ax.text(x + 1.5, ly, text, va="center", fontsize=10.5)
        x += 1.5 + len(text) * 0.19 + 1.2
    ax.text(NCOL, ly, "Green: FYP 1    Amber: FYP 2", ha="right", va="center", fontsize=10.5, color="#444444")

    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(out_png, dpi=200, facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(here, "results"), exist_ok=True)
    flat = os.path.join(here, "results", "gantt_chart.png")
    draw(flat)
    rot = os.path.join(here, "results", "gantt_chart_rotated.png")
    Image.open(flat).rotate(90, expand=True).save(rot)
    print("wrote", flat, "and", rot)
