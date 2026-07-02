"""Should you trust a 2-D PCA scatter plot?  Check the CEV curve first.

PCA is a dimensionality-reduction technique, yet it is routinely used to
*visualize* high-dimensional data by projecting onto the first two principal
components.  That plot is only trustworthy when PC1 + PC2 capture most of
the variance — which is rare in practice.

This script builds the diagnostic: a cumulative explained variance (CEV)
plot, computed from sklearn's ``explained_variance_ratio_``.  It contrasts:

  * digits (64-D): the first two PCs explain only a small slice of the
    variance, so a 2-D PCA scatter is misleading;
  * a synthetic dataset with ~2 intrinsic dimensions embedded in 30-D:
    two PCs capture nearly everything, so 2-D PCA is safe.

Optionally (``--tsne``) it adds a t-SNE embedding of digits, a technique
actually designed for visualization.

Output: pca_cev_check.png
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits, make_blobs
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

SEED = 0


def make_low_rank_dataset(n_samples: int = 1200, ambient_dim: int = 30):
    """Data that *looks* 30-dimensional but has ~2 intrinsic dimensions."""
    rng = np.random.default_rng(SEED)
    latent, labels = make_blobs(
        n_samples=n_samples, centers=4, n_features=2,
        cluster_std=1.1, random_state=SEED,
    )
    mixing = rng.normal(size=(2, ambient_dim))
    X = latent @ mixing + rng.normal(scale=0.15, size=(n_samples, ambient_dim))
    return X, labels


def cev(X: np.ndarray) -> np.ndarray:
    """Cumulative explained variance ratio across all components."""
    pca = PCA().fit(X)
    return np.cumsum(pca.explained_variance_ratio_)


def components_for(cumulative: np.ndarray, threshold: float = 0.9) -> int:
    return int(np.searchsorted(cumulative, threshold) + 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsne", action="store_true",
                        help="also compute a t-SNE embedding of digits (slower)")
    args = parser.parse_args()

    digits = load_digits()
    X_digits = StandardScaler().fit_transform(digits.data)
    y_digits = digits.target

    X_low, y_low = make_low_rank_dataset()
    X_low = StandardScaler().fit_transform(X_low)

    datasets = [
        ("digits (64-D, high intrinsic dim)", X_digits, y_digits),
        ("synthetic (30-D, ~2 intrinsic dims)", X_low, y_low),
    ]

    n_rows = 3 if args.tsne else 2
    fig, axes = plt.subplots(n_rows, 2, figsize=(11, 4.2 * n_rows))

    print("== Cumulative explained variance check ==")
    for col, (name, X, y) in enumerate(datasets):
        cumulative = cev(X)
        two_pc = cumulative[1]
        n90 = components_for(cumulative, 0.9)
        verdict = "SAFE for 2-D visualization" if two_pc >= 0.8 else \
                  "MISLEADING as a 2-D visualization"
        print(f"{name}")
        print(f"  PC1+PC2 capture {two_pc:6.1%} of variance -> {verdict}")
        print(f"  components needed for 90% variance: {n90}")

        # Row 0: CEV curve.
        ax = axes[0][col]
        ks = np.arange(1, len(cumulative) + 1)
        ax.plot(ks, cumulative, marker=".", lw=1.5)
        ax.axhline(0.9, color="gray", ls="--", lw=1, label="90% variance")
        ax.axvline(2, color="crimson", ls=":", lw=1.5,
                   label=f"2 PCs -> {two_pc:.0%}")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("number of principal components")
        ax.set_ylabel("cumulative explained variance")
        ax.set_title(f"CEV: {name}")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)

        # Row 1: the 2-D PCA projection itself.
        Z = PCA(n_components=2).fit_transform(X)
        ax = axes[1][col]
        sc = ax.scatter(Z[:, 0], Z[:, 1], c=y, s=8, cmap="tab10", alpha=0.7)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title(f"2-D PCA ({two_pc:.0%} of variance) — {verdict.lower()}")
        ax.grid(alpha=0.3)

    if args.tsne:
        from sklearn.manifold import TSNE

        print("Computing t-SNE embedding of digits (this takes a moment)...")
        Z = TSNE(n_components=2, random_state=SEED, init="pca",
                 perplexity=30).fit_transform(X_digits)
        ax = axes[2][0]
        ax.scatter(Z[:, 0], Z[:, 1], c=y_digits, s=8, cmap="tab10", alpha=0.7)
        ax.set_title("digits via t-SNE (designed for visualization)")
        ax.grid(alpha=0.3)
        axes[2][1].axis("off")
        axes[2][1].text(
            0.05, 0.6,
            "Takeaway:\n"
            "- Use the CEV plot to decide how many\n"
            "  PCA components to keep (dim. reduction).\n"
            "- For visualization, prefer t-SNE / UMAP\n"
            "  unless 2 PCs capture most variance.",
            fontsize=11, va="top",
        )

    fig.tight_layout()
    fig.savefig("pca_cev_check.png", dpi=150)
    print("Saved pca_cev_check.png")


if __name__ == "__main__":
    main()
