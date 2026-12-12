"""Figure for the slides: adding noise (forward) vs denoising (reverse) with our trained DDPM.

Run from the repository root:  python slides/make_diffusion_figure.py
The model code is taken from tds_digit78.ipynb (cells 1, 3, 7), so it stays identical to the experiments.
"""
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torchvision import datasets

nb = json.load(open("tds_digit78.ipynb"))
for i in (1, 3, 7):
    exec("".join(nb["cells"][i]["source"]), globals())

SHOW_T = [0, 20, 40, 60, 80, 100]  # noise levels shown (t = 0 is the clean image, T = 100 is pure noise)
torch.manual_seed(8)

# Forward: a real MNIST 8, noised with q(x^t | x^0)
test = datasets.MNIST("data", train=False, download=True)
idx = int((test.targets == 8).nonzero()[0])
x0 = (test.data[idx].float() / 127.5 - 1)[None, None].to(device)
eps = torch.randn_like(x0)
forward = {t: math.sqrt(ABAR[t]) * x0 + math.sqrt(1 - ABAR[t]) * eps for t in SHOW_T}

# Reverse: one chain from pure noise, nudged towards y = 8 (twisted proposal, K = 1)
task = ClassCond(torch.tensor([8], device=device))
run = torch.zeros(1, dtype=torch.long, device=device)
x = torch.randn(1, 1, 28, 28, device=device)
reverse, guess = {T: x}, {}
for t in range(T, 0, -1):
    st = twisted_stats(x, t, task, run)
    if t in SHOW_T:
        with torch.no_grad():
            guess[t] = denoise(x, t).clamp(-1, 1)
    x = st["mean_tw"] + math.sqrt(VAR[t]) * torch.randn_like(x) if t > 1 else st["mean"]
    if t - 1 in SHOW_T:
        reverse[t - 1] = x
guess[0] = reverse[0]

rows = [
    ("adding noise\n" + r"$q(x^t \mid x^0)$", forward, SHOW_T),
    ("denoising\n" + r"$p_\theta(x^t \mid x^{t+1})$", reverse, SHOW_T[::-1]),
    ("denoised guess\n" + r"$\hat x_\theta(x^t)$", guess, SHOW_T[::-1]),
]
fig, axes = plt.subplots(len(rows), len(SHOW_T), figsize=(1.45 * len(SHOW_T) + 1.4, 1.55 * len(rows)))
for r, (label, imgs, ts) in enumerate(rows):
    for c, t in enumerate(ts):
        ax = axes[r, c]
        ax.imshow(imgs[t][0, 0].detach().float().clamp(-1, 1).cpu(), cmap="gray", vmin=-1, vmax=1)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(f"$t = {t}$", fontsize=9)
    axes[r, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=10, labelpad=8)
fig.tight_layout()
fig.savefig("slides/figures/noise_vs_denoise.pdf", bbox_inches="tight")
fig.savefig("slides/figures/noise_vs_denoise.png", dpi=150, bbox_inches="tight")
print("saved slides/figures/noise_vs_denoise.{pdf,png}")
