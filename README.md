# HMM-SMC-2026

[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)](https://pytorch.org/)
[![Paper](https://img.shields.io/badge/arXiv-2306.17775-b31b1b)](https://arxiv.org/abs/2306.17775)

**HMM-SMC-2026** is a reimplementation of the Twisted Diffusion Sampler (TDS) of
[Wu et al. (NeurIPS 2023)](https://arxiv.org/abs/2306.17775) in plain PyTorch, with experiments on MNIST.
TDS treats conditional generation with a diffusion model as a sequential Monte Carlo problem and samples
$p_\theta(x^0 \mid y)$ exactly as the number of particles grows.

The project was carried out by Katerina Michenina, Kota Okuda, Amirhossein Raufi and Ryunosuke Tanaka
for the course *Hidden Markov Models and Sequential Monte Carlo Methods* (APM_5ST02_AE) at IP Paris / ENSAE.

## Installation

### Dependencies

The notebooks require:

- Python (>= 3.9)
- PyTorch (>= 2.0)
- torchvision (>= 0.15)
- NumPy
- Matplotlib

They run on CUDA, Apple Silicon (MPS) or CPU.

### User installation

```bash
git clone https://github.com/KotaOK-00/HMM-SMC-2026.git
cd HMM-SMC-2026
pip install -r requirements.txt
```

MNIST is downloaded to `data/` on the first run. Sampler outputs are saved to `results/`.

## Usage

The repository contains two notebooks and the trained weights they share.

| Notebook                  | Content                                                                                                                                                                       | Run time                       |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------ |
| `tds_replication.ipynb` | Replication of the paper's MNIST figures, all ten classes: accuracy against the number of particles (Fig. 2b), ESS (Fig. H), samples (Fig. 2a, E), twist scale (Fig. F), inpainting (Fig. I) | about 40 min on an M2 Mac      |
| `tds_digit78.ipynb`     | Full version of the project experiment: conditioning on digit 8 and on the paper's digit 7, 50 independent runs per digit, $K = 1, 2, \dots, 128$, seven samplers. Computes and saves `results/digit78_R50_K128.pt` | about 7 h on an Apple Silicon Mac (MPS) |
| `tds_digit78_K64.ipynb` | Same experiment and same results file, with every plot and table restricted to $K \le 64$. The figures of the slides come from this notebook | a few minutes if the results file exists (otherwise it runs the full computation first) |

- Set `TDS_QUICK=1` to run every cell of `tds_replication.ipynb` in a few minutes.
- In `tds_digit78.ipynb` and `tds_digit78_K64.ipynb`, set `TDS_REPETITION` to change the number of runs per digit (e.g. 2 for a quick check) and `TDS_K_GRID` to change the numbers of particles (default `1,2,4,8,16,32,64,128`). Each configuration is saved to its own file in `results/`.
- `tds_digit78_K64.ipynb` loads the file written by `tds_digit78.ipynb`, so run the full notebook first (or copy `results/digit78_R50_K128.pt`). `K_PLOT_MAX` (Section 3) sets the largest K shown. TDS-IS, IS and Gradient Guidance still draw their groups of K particles from the pool of 128 independent particles per run.
- `checkpoints/` holds the diffusion model (`ddpm_ema.pt`), the classifier that defines the likelihood $p(y \mid x^0)$ (`clf_guide.pt`) and an independently trained classifier used only for evaluation (`clf_eval.pt`).

## Method

The reverse diffusion $x^T \to \dots \to x^0$ is a hidden Markov chain, and the condition $y$ is a single
observation of the final image through a classifier $p(y \mid x^0)$. TDS runs a particle filter on this chain:

- **Twisting functions** $\tilde p_\theta(y \mid x^t) = p(y \mid \hat x_\theta(x^t))$ evaluate the classifier on the denoiser's prediction of the clean image.
- **Twisted proposals** move each particle along the gradient of the log-twist.
- **Importance weights** and **resampling** correct for both approximations.

We compare TDS with three baselines that use the same diffusion model:

| Method            | Proposal                | Weights         | Resampling |
| ----------------- | ----------------------- | --------------- | ---------- |
| TDS               | twisted                 | yes             | yes        |
| TDS-IS            | twisted                 | yes             | no         |
| Gradient Guidance | twisted                 | no              | no         |
| IS                | plain reverse diffusion | final step only | no         |

The samplers follow the authors' code; Section 2 of `tds_replication.ipynb` maps each function to the original one.

`tds_digit78.ipynb` and `tds_digit78_K64.ipynb` add three samplers of our own, all consistent for the same target:

| Method         | Proposal                                    | Weights      | Resampling                     |
| -------------- | ------------------------------------------- | ------------ | ------------------------------ |
| BF             | plain reverse diffusion (bootstrap filter)  | twist ratios | every step                     |
| TDS (adaptive) | twisted                                     | yes          | only when ESS < K/2            |
| TDS (no clip)  | twisted, $\hat x^0 + \text{shift}$ not clipped to $[-1, 1]$ | yes | every step                 |

BF against IS isolates the effect of resampling, and TDS against BF the effect of the gradient nudge.
A fourth variant, TDS with the reverse-step variance $\beta_t$, is computed and saved but not shown, because it did not reduce the collapse of the ESS.

## Results

Classification accuracy with $K = 64$ particles, measured by the independent classifier
(`tds_digit78_K64.ipynb`, 50 runs per digit). The exact target is the accuracy of $p_\theta(x^0 \mid y)$ itself,
estimated by self-normalised importance sampling: it is where TDS converges as $K \to \infty$.

|                   | digit 7 | digit 8 |
| ----------------- | ------- | ------- |
| TDS               | 0.970   | 0.887   |
| TDS (adaptive)    | 0.986   | 0.860   |
| TDS (no clip)     | 0.979   | 0.880   |
| BF                | 0.960   | 0.835   |
| TDS-IS            | 0.979   | 0.911   |
| IS                | 0.926   | 0.772   |
| Gradient Guidance | 0.883   | 0.799   |
| Exact target      | 0.925   | 0.780   |

- IS needs many particles: only about 10% of unconditional samples show the requested digit.
- TDS and TDS-IS are accurate from $K = 1$ and improve with $K$; Gradient Guidance does not depend on $K$.
- Digit 8 is harder than digit 7: the exact target itself reaches only 0.780, because the diffusion model produces many ambiguous 8s.
- The classifier that guides the sampler gives optimistic accuracies, so we also report the independent one.
- A TDS run with $K = 64$ ends with only about 11–12 distinct images out of 64: the ESS collapses at the last weighted step ($\mathrm{ESS}/K \approx 0.07$ at $t = 1$). Variability is therefore reported across runs (±2 standard errors).
- The collapse comes from clipping $\hat x^0 + \text{shift}$ in the proposal mean (as in the authors' code), not from resampling: TDS (no clip) keeps about 63 distinct images out of 64, while TDS (adaptive) collapses like TDS.
- BF starts at the level of IS for $K = 1$ and is close to TDS from $K \approx 8$ on: the gradient nudge matters most with few particles.
- A TDS step costs about twice a BF or IS step, because of the gradient of the classifier.

Section 5 of `tds_replication.ipynb` compares each of the paper's claims with our results. The full tables for every $K$ (up to 128) are in `tds_digit78.ipynb`.

## Differences from the paper

- **Comparisons with bootstrap filter:** on top of the vanilla importance sampling, a bootstrap filter is implemented.
- **Diffusion model:** a DDPM in both cases, with the same schedule (1,000 levels, linear β, respaced to $T = 100$ sampling steps). Ours is a small ε-prediction UNet (1.09M parameters, fixed variance) trained for 6,000 iterations, instead of the guided-diffusion UNet with learned variance trained for 60,000.
- **Classifiers:** small CNNs instead of a ResNet50, with an additional independent classifier for evaluation.
- **Number of runs:** 30 runs over all classes and 50 runs per digit, instead of 1,000.

## Important links

- Paper: [https://arxiv.org/abs/2306.17775](https://arxiv.org/abs/2306.17775)
- Original implementation: [https://github.com/blt2114/twisted_diffusion_sampler](https://github.com/blt2114/twisted_diffusion_sampler) 
- N. Chopin and O. Papaspiliopoulos, *An Introduction to Sequential Monte Carlo*, Springer, 2020.

## Citation

If you use this code, please cite the original paper:

```bibtex
@inproceedings{wu2023practical,
  title     = {Practical and Asymptotically Exact Conditional Sampling in Diffusion Models},
  author    = {Wu, Luhuan and Trippe, Brian L. and Naesseth, Christian A. and Blei, David M. and Cunningham, John P.},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {36},
  pages     = {31372--31403},
  year      = {2023}
}
```
