import torch as t
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MultipleLocator

# ── Config ──────────────────────────────────────────────────────────────
PATH       = "logs/checkpoint.pth"
VAL_EVERY  = 10      # validation stride (epochs)
EMA_ALPHA  = 0.1     # smoothing strength: lower = smoother
SAVE_PATH  = "metrics.png"
DELTA = 2/128
LAMBDA = 10 if DELTA is None else 10/DELTA

C = {  # Okabe–Ito palette (colourblind-safe)
    "train": "#0072B2", "val": "#E69F00", "gen": "#0072B2",
    "adv": "#D55E00", "rec": "#009E73", "disc": "#CC79A7",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "semibold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": False,
    "legend.fontsize": 9,
})

# ── Data ────────────────────────────────────────────────────────────────
checkpoint = t.load(PATH, map_location="cpu")
h = checkpoint["history"]

G_loss    = np.asarray(h["generator_loss"], dtype=float)
D_loss    = np.asarray(h["discriminator_loss"], dtype=float)
rec_loss  = np.asarray(h["rec_loss"], dtype=float)
adv_loss  = G_loss - LAMBDA*rec_loss

train_mae = np.asarray(h["train_mae"], dtype=float)
train_de  = np.asarray(h["train_delta_e76"], dtype=float)
val_mae   = np.asarray(h["val_lab_mae"], dtype=float)
val_de    = np.asarray(h["val_delta_e76"], dtype=float)
val_de00 = np.asarray(h["val_delta_e00"], dtype=float)

x_train = np.arange(len(G_loss))
x_val   = VAL_EVERY * np.arange(len(val_mae))

# print("Train:", len(x_train))
# print("Val:", len(x_val))

# ── Helpers ─────────────────────────────────────────────────────────────
def ema(y, alpha=EMA_ALPHA):
    out = np.empty_like(y)
    out[0] = y[0]
    for i in range(1, len(y)):
        out[i] = alpha * y[i] + (1 - alpha) * out[i - 1]
    return out

def plot_smooth(ax, x, y, color, label):
    ax.plot(x, y, color=color, alpha=0.25, lw=1)
    ax.plot(x, ema(y), color=color, lw=2, label=label)

def plot_val(ax, x, y, color, label):
    ax.plot(x, y, color=color, ls="--", lw=1.2, marker="o", ms=5,
            mfc="white", mew=1.5, label=label, zorder=3)
    i = np.nanargmin(y)
    ax.scatter(x[i], y[i], s=140, marker="*", color=color,
               edgecolor="black", lw=0.6, zorder=4)
    ax.annotate(f"best {y[i]:.3f} @ {x[i]}", (x[i], y[i]),
                xytext=(8, 10), textcoords="offset points",
                fontsize=8.5, color="0.25")

# ── Figure ──────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 9), constrained_layout=True)
gs = GridSpec(2, 6, figure=fig)

ax_mae = fig.add_subplot(gs[0, 0:3])
ax_de  = fig.add_subplot(gs[0, 3:6])
ax_gen = fig.add_subplot(gs[1, 0:2])
ax_rec = fig.add_subplot(gs[1, 2:4])
ax_dis = fig.add_subplot(gs[1, 4:6])

# Metrics
# Metrics
plot_smooth(ax_mae, x_train, train_mae, C["train"], "Train MAE")
plot_val(ax_mae, x_val, val_mae, C["val"], "Val MAE (Lab)")
ax_mae.set(title="Mean Absolute Error (Lab)", ylabel="MAE")

plot_smooth(ax_de, x_train, train_de, C["train"], "Train ΔE76")
plot_val(ax_de, x_val, val_de, C["val"], "Val ΔE76")
plot_val(ax_de, x_val, val_de00, C["adv"], "Val ΔE00")
ax_de.set(title="Colour Difference", ylabel="ΔE76")

for ax in (ax_mae, ax_de):
    ax.xaxis.set_major_locator(MultipleLocator(10))

# Losses
plot_smooth(ax_gen, x_train, G_loss, C["gen"], "Generator (total)")
plot_smooth(ax_gen, x_train, adv_loss, C["adv"], "Adversarial term")
ax_gen.set(title="Generator Loss", ylabel="Loss")

plot_smooth(ax_rec, x_train, rec_loss, C["rec"], "Reconstruction")
ax_rec.set(title="Reconstruction Loss")

plot_smooth(ax_dis, x_train, D_loss, C["disc"], "Discriminator")
# ax_dis.axhline(0.25, color="0.4", ls=":", lw=1, label="Optimal Value: 0.25")
ax_dis.set(title="Discriminator Loss")

for ax in (ax_mae, ax_de, ax_gen, ax_rec, ax_dis):
    ax.set_xlabel("Epoch")
    ax.set_xlim(0, x_train[-1])
    ax.legend(loc="best")

fig.suptitle("Training Metrics", fontsize=16, fontweight="bold")
fig.text(0.5, -0.01, f"Faint lines: raw values · Bold lines: EMA (α = {EMA_ALPHA})",
         ha="center", fontsize=9, color="0.4")

fig.savefig(SAVE_PATH, dpi=200, bbox_inches="tight")
plt.show()

