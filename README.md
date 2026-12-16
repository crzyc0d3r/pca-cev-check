# How much variance does a 2D PCA plot retain?

Plot cumulative explained variance (CEV) alongside a two-dimensional
principal component analysis (PCA) projection. Compare the scikit-learn
digits dataset with synthetic data concentrated near two dimensions.

## Reading the plots

For ordered principal components with explained variance ratios $`r_i`$,
the first $`k`$ components retain

```math
\mathrm{CEV}(k)=\sum_{i=1}^k r_i.
```

Read the curve at two components to see how much variance the scatter
plot retains. Then find the first point where the curve reaches 90% to
estimate how many components you need for that target.

The digits projection discards much more variance than the synthetic
projection. Explained variance alone cannot tell whether a cluster is
real or whether nearby points remain neighbors. Use `--tsne` to compare
a second visualization of the digits data.

![How much variance does a 2D PCA plot retain? · Architecture and data flow](docs/architecture.svg)

## Code map

| File | Responsibility |
| --- | --- |
| `main.py` | Everything: builds both datasets, computes CEV curves, renders the comparison figure (`pca_cev_check.png`), prints verdicts and the 90%-variance component counts; `--tsne` flag adds the t-SNE panel. |
| `requirements.txt` | numpy, scikit-learn, matplotlib. |

## Run it

```bash
pip install -r requirements.txt
python main.py          # fast version
python main.py --tsne   # adds the t-SNE panel (slower)
```

## Further reading

- [t-SNE in scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html)
- [UMAP](https://github.com/lmcinnes/umap)
