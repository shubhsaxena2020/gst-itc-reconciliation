"""Draw the pipeline diagram (Figure 1)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

steps = [
    ("Purchase\nregister +\nGSTR-2B", "#e8eef7"),
    ("1. Clean and\nnormalise\n(invoice no.,\nGSTIN repair)", "#dfe9d6"),
    ("2. Candidate\nsearch\n(GSTIN / PAN /\nnumber core)", "#dfe9d6"),
    ("3. Pair features\n+ learned scorer\n(boosted trees)", "#f6e3cc"),
    ("4. One-to-one\nassignment", "#f6e3cc"),
    ("5. Calibration\n+ risk control\n(Learn-then-\nTest, α, δ)", "#f3d6d6"),
]
# drawn at 10 in and placed at about 6.4 in: 10.5 pt text prints at about 6.7 pt
fig, ax = plt.subplots(figsize=(10, 2.6))
ax.set_xlim(0, 12.45); ax.set_ylim(0, 3); ax.axis("off")
w, h, gap = 1.8, 2.0, 0.26
for k, (txt, col) in enumerate(steps):
    x = 0.1 + k * (w + gap)
    ax.add_patch(FancyBboxPatch((x, 0.85), w, h, boxstyle="round,pad=0.04", fc=col, ec="#444", lw=1))
    ax.text(x + w / 2, 0.85 + h / 2, txt, ha="center", va="center", fontsize=10.5, family="serif", linespacing=1.15)
    if k < len(steps) - 1:
        ax.annotate("", xy=(x + w + gap - 0.02, 1.85), xytext=(x + w + 0.02, 1.85), arrowprops=dict(arrowstyle="->", lw=1.2))
x_end = 0.1 + (len(steps) - 1) * (w + gap) + w / 2
ax.text(x_end - 1.25, 0.22, "CLEAR (auto-accept)", fontsize=11, family="serif", color="#1a7f37", ha="center")
ax.text(x_end + 0.95, 0.22, "REFER (review)", fontsize=11, family="serif", color="#b42318", ha="center")
ax.annotate("", xy=(x_end - 0.9, 0.5), xytext=(x_end - 0.2, 0.85), arrowprops=dict(arrowstyle="->", color="#1a7f37"))
ax.annotate("", xy=(x_end + 0.9, 0.5), xytext=(x_end + 0.2, 0.85), arrowprops=dict(arrowstyle="->", color="#b42318"))
fig.tight_layout()
fig.savefig("figures/fig_pipeline.png", dpi=220)
print("ok")
