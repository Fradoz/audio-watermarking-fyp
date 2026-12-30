"""Draw Figure 3.1: the Design Science Research process used in this project."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

steps = [
    ("1. Problem identification\nand motivation", "Copyright and ownership of music;\nmetadata is easily removed", "#DCE9F5"),
    ("2. Define objectives\nof a solution", "Three objectives:\nstudy, develop, test", "#DCE9F5"),
    ("3. Design and development", "Hybrid carrier + CNN model,\ndashboard, 3 iterations", "#FCE9C7"),
    ("4. Demonstration", "Dashboard on GTZAN songs\nand demo files", "#E3F1DC"),
    ("5. Evaluation", "BER, SNR, robustness, key and\nsecurity tests, baseline", "#E3F1DC"),
    ("6. Communication", "Report, technical paper,\npresentation", "#EFE1F2"),
]
fig, ax = plt.subplots(figsize=(8, 9), dpi=140)
ax.set_xlim(0, 10); ax.set_ylim(-0.8, 11.4); ax.axis("off")
ax.text(5, 11.0, "Design Science Research (Peffers et al., 2007)", ha="center", fontsize=13, weight="bold")
h, gap, x0, w = 1.35, 0.42, 0.4, 5.6
ys = []
for i, (title, sub, col) in enumerate(steps):
    y = 9.6 - i * (h + gap)
    ys.append(y)
    ax.add_patch(FancyBboxPatch((x0, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=col, ec="#333333", lw=1.2))
    ax.text(x0 + 0.2, y + 0.28, title, fontsize=11.5, weight="bold", va="center")
    ax.text(x0 + 0.2, y - 0.38, sub, fontsize=9.3, va="center", color="#333333")
for a, b in zip(ys[:-1], ys[1:]):
    ax.add_patch(FancyArrowPatch((x0 + w / 2, a - h / 2), (x0 + w / 2, b + h / 2), arrowstyle="-|>", mutation_scale=16, lw=1.4, color="#333333"))
# iteration loop: Evaluation -> Design and development
ax.add_patch(FancyArrowPatch((x0 + w, ys[4]), (x0 + w, ys[2]), connectionstyle="arc3,rad=0.32", arrowstyle="-|>", mutation_scale=16, lw=1.6, color="#B03A2E"))
ax.text(x0 + w + 1.15, (ys[4] + ys[2]) / 2, "iterate\n(3 iterations)", fontsize=9.5, color="#B03A2E", ha="left", va="center", weight="bold")
# objectives mapping brackets
def bracket(y_top, y_bot, label):
    xb = 9.55
    ax.plot([xb - 0.15, xb, xb, xb - 0.15], [y_top, y_top, y_bot, y_bot], color="#555555", lw=1.2)
    ax.text(xb + 0.1, (y_top + y_bot) / 2, label, fontsize=9, rotation=270, va="center", ha="left", color="#333333")
bracket(ys[0] + h / 2, ys[1] - h / 2, "Objective 1: study")
bracket(ys[2] + h / 2, ys[3] - h / 2, "Objective 2: develop")
bracket(ys[4] + h / 2, ys[4] - h / 2, "Objective 3: test")
ax.text(5, -0.4, "Layer 2: iterative and incremental development inside phase 3", ha="center", fontsize=9.5, style="italic", color="#555555")
plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
fig.savefig("results/dsr_methodology.png", facecolor="white")
