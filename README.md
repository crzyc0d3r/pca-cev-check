# pca-cev-check

A one-script sanity check that tells you whether a 2-D PCA scatter plot of
your dataset is trustworthy or misleading.

## What this does and why

PCA is, by construction, a *dimensionality reduction* technique — yet it is
constantly repurposed for *visualization* by projecting data onto the first
two principal components. That only makes sense when PC1 and PC2 jointly
capture most of the original variance. Each component only explains a
fraction of the variance (PC1 might carry 40%, PC2 another 25%, and so on),
and in real, high-dimensional data the first two rarely add up to much. If
they capture, say, 55%, the pretty 2-D scatter is throwing away almost half
of the structure and any clusters or gaps you see may be artifacts.

The diagnostic is a **cumulative explained variance (CEV) plot**, built from
`PCA().explained_variance_ratio_` in scikit-learn. This repo:

1. Computes and plots the CEV curve for two datasets:
   - `digits` (64-D, genuinely high intrinsic dimensionality) — 2 PCs
     capture only a small fraction, so the 2-D PCA view is misleading;
   - a synthetic 30-D dataset with ~2 intrinsic dimensions — 2 PCs capture
     nearly all variance, so the 2-D PCA view is safe.
2. Draws the 2-D PCA projections side by side with a verdict for each.
3. Prints how many components you'd need to retain 90% of the variance —
   the *correct* use of the CEV plot: choosing the target dimensionality
   for reduction, not validating pictures.
4. Optionally (`--tsne`) adds a t-SNE embedding of digits, since techniques
   like t-SNE and UMAP are what you should reach for when the goal really
   is visualization.

## Code map

| File | Responsibility |
| --- | --- |
| `main.py` | Everything: builds both datasets, computes CEV curves, renders the comparison figure (`pca_cev_check.png`), prints verdicts and the 90%-variance component counts; `--tsne` flag adds the t-SNE panel. |
| `requirements.txt` | numpy, scikit-learn, matplotlib. |

(Single-file demo, so no architecture diagram needed.)

## Run it

```bash
pip install -r requirements.txt
python main.py          # fast version
python main.py --tsne   # adds the t-SNE panel (slower)
```

## Takeaways

- Before showing anyone a 2-D PCA scatter, check the CEV curve; use it only
  when the first two components explain the bulk of the variance.
- Use the CEV plot for its real job: picking `n_components` given the
  information loss you can tolerate.
- For visualization proper, prefer purpose-built methods such as t-SNE
  (https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html)
  or UMAP (https://github.com/lmcinnes/umap).
