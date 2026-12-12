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
| `tds_replication.ipynb` | The paper's MNIST figures, all ten classes: accuracy against the number of particles (Fig. 2b), ESS (Fig. H), samples (Fig. 2a, E), twist scale (Fig. F), inpainting (Fig. I) | about 40 min on an M2 Mac      |
| `tds_digit78.ipynb`     | Conditioning on digit 8 and on the paper's digit 7, with 50 independent runs per digit                                                                                        | about 20 min on a Colab T4 GPU |

- Set `TDS_QUICK=1` to run every cell of `tds_replication.ipynb` in a few minutes.
- Set `TDS_R` to change the number of runs per digit in `tds_digit78.ipynb`.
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

## Results

Classification accuracy with $K = 64$ particles, measured by the independent classifier
(`tds_digit78.ipynb`, 50 runs per digit). The exact target is the accuracy of $p_\theta(x^0 \mid y)$ itself,
estimated by self-normalised importance sampling: it is where TDS converges as $K \to \infty$.

|                   | digit 7 | digit 8 |
| ----------------- | ------- | ------- |
| TDS               | 0.969   | 0.913   |
| TDS-IS            | 0.982   | 0.940   |
| IS                | 0.935   | 0.757   |
| Gradient Guidance | 0.893   | 0.793   |
| Exact target      | 0.939   | 0.781   |

- IS needs many particles: only about 10% of unconditional samples show the requested digit.
- TDS and TDS-IS are accurate from $K = 1$ and improve with $K$; Gradient Guidance does not depend on $K$.
- Digit 8 is harder than digit 7: the exact target itself reaches only 0.781, because the diffusion model produces many ambiguous 8s.
- The classifier that guides the sampler gives optimistic accuracies, so we also report the independent one.
- Resampling leaves about 11–13 distinct final images out of 64 in a TDS run, so variability is reported across runs (±2 standard errors).

Section 5 of `tds_replication.ipynb` compares each of the paper's claims with our results.

## Differences from the paper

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
