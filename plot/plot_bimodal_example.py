# Visualizes the most clearly two-peaked case found by check_bimodality.py:
# Russian activations projected onto the French->Russian DiM direction.
# The minor mode is small (GMM weight ~2%) and much lower than the main
# peak, so a linear-density view hides it entirely -- this script uses a
# log-scale y-axis specifically so the minor peak is visible rather than
# flattened to the baseline. This is the concrete evidence behind
# gmm_main_mode_dim's "the within-group structure is often genuinely
# bimodal, not unimodal-plus-outliers" motivation (see
# results/gmm_main_mode.md) -- note the minor mode here is real structure
# per GMM-BIC, but small; it is NOT the same as the ~25-30%-weight minor
# modes reported for the English/French and English/Russian directions in
# gmm_main_mode.md, which are bigger but visually subtler (shoulders, not
# separated peaks) -- this plot trades "representative size" for
# "visually unambiguous two peaks," which is what was asked for here.
#
# Reuses the activations cached by plot_lang_feature_distribution.py /
# check_bimodality.py at results/lang_acts_cache.pt -- no GPU needed.
#
# Usage: python plot_bimodal_example.py

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import gaussian_kde, norm
from sklearn.mixture import GaussianMixture

RESULTS_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "results")
CACHE_PATH = os.path.join(RESULTS_DIR, "lang_acts_cache.pt")


def _panel_real_data(ax):
    acts_by_lang = torch.load(CACHE_PATH)
    fr, ru = acts_by_lang["French"], acts_by_lang["Russian"]

    direction = torch.nn.functional.normalize(ru.mean(dim=0) - fr.mean(dim=0), dim=0)
    proj = (ru @ direction).numpy()

    gmm = GaussianMixture(n_components=2, random_state=0, n_init=20).fit(proj.reshape(-1, 1))
    order = gmm.weights_.argsort()[::-1]
    weights = gmm.weights_[order]
    means = gmm.means_.flatten()[order]
    stds = np.sqrt(gmm.covariances_.flatten()[order])
    bic1 = GaussianMixture(n_components=1, random_state=0).fit(proj.reshape(-1, 1)).bic(proj.reshape(-1, 1))
    bic2 = gmm.bic(proj.reshape(-1, 1))

    grid = np.linspace(proj.min() - 0.5, proj.max() + 0.5, 1000)
    kde_density = gaussian_kde(proj)(grid)

    ax.hist(proj, bins=30, density=True, alpha=0.3, color="#4C72B0", label="Russian activations (histogram)")
    ax.plot(grid, kde_density, color="#4C72B0", linewidth=2, label="KDE (empirical density)")

    colors = ["#DD8452", "#55A868"]
    mixture_density = np.zeros_like(grid)
    for i in range(2):
        component_density = weights[i] * norm.pdf(grid, means[i], stds[i])
        mixture_density += component_density
        ax.plot(grid, component_density, color=colors[i], linewidth=2, linestyle="--",
                 label=f"GMM component {i+1} (w={weights[i]:.1%})")
    ax.plot(grid, mixture_density, color="black", linewidth=1.3, linestyle="-", alpha=0.7, label="GMM mixture (sum)")
    ax.scatter(proj, np.full_like(proj, kde_density.max() * 2e-4), marker="|", color="#4C72B0", alpha=0.5, s=60)

    ax.set_yscale("log")
    ax.set_ylim(bottom=kde_density.max() * 1e-4)
    ax.set_xlabel("projection onto French -> Russian DiM direction")
    ax.set_ylabel("density (log scale)")
    ax.set_title(
        "REAL DATA: Russian FLORES-200 activations\n"
        f"BIC favors k=2 (BIC: k=1={bic1:.0f}, k=2={bic2:.0f}) but shape is a left-skewed\n"
        "tail, not two clean peaks -- real bimodality is often this subtle"
    )
    ax.legend(frameon=False, loc="upper left", fontsize=8)


def _panel_synthetic_textbook(ax, seed=0):
    rng = np.random.default_rng(seed)
    n_main, n_minor = 700, 300
    w_main, w_minor = n_main / (n_main + n_minor), n_minor / (n_main + n_minor)
    mean_main, std_main = 3.0, 1.0
    mean_minor, std_minor = -3.5, 1.0

    samples = np.concatenate([
        rng.normal(mean_main, std_main, n_main),
        rng.normal(mean_minor, std_minor, n_minor),
    ])

    grid = np.linspace(samples.min() - 1, samples.max() + 1, 1000)
    kde_density = gaussian_kde(samples)(grid)

    ax.hist(samples, bins=40, density=True, alpha=0.3, color="#4C72B0", label="synthetic samples (histogram)")
    ax.plot(grid, kde_density, color="#4C72B0", linewidth=2, label="KDE (empirical density)")

    colors = ["#DD8452", "#55A868"]
    dens_main = w_main * norm.pdf(grid, mean_main, std_main)
    dens_minor = w_minor * norm.pdf(grid, mean_minor, std_minor)
    ax.plot(grid, dens_main, color=colors[0], linewidth=2, linestyle="--", label=f"main mode (w={w_main:.0%})")
    ax.plot(grid, dens_minor, color=colors[1], linewidth=2, linestyle="--", label=f"minor mode (w={w_minor:.0%})")
    ax.plot(grid, dens_main + dens_minor, color="black", linewidth=1.3, alpha=0.7, label="mixture (sum)")
    ax.axvline(mean_main, color=colors[0], linewidth=1, linestyle=":", alpha=0.8)
    ax.axvline(mean_minor, color=colors[1], linewidth=1, linestyle=":", alpha=0.8)

    ax.set_xlabel("value")
    ax.set_ylabel("density")
    ax.set_title(
        "SYNTHETIC (for illustration only): two well-separated Gaussians\n"
        f"N(3.0, 1.0) w={w_main:.0%} + N(-3.5, 1.0) w={w_minor:.0%}\n"
        "this is what \"obviously bimodal\" looks like -- our real data rarely does"
    )
    ax.legend(frameon=False, loc="upper left", fontsize=8)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    _panel_real_data(axes[0])
    _panel_synthetic_textbook(axes[1])
    fig.tight_layout()

    out_path = os.path.join(RESULTS_DIR, "bimodal_example_french_projection.png")
    fig.savefig(out_path, dpi=150)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
