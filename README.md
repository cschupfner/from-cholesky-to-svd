# From Cholesky to the SVD

**Matrix Decompositions and the Geometry of SPD Matrices — A Primer and Implementation Guide**

Christian Schupfner · Version 1.3, December 2026

[📄 Read the guide (PDF, 63 pages)](From_Cholesky_to_the_SVD_Guide.pdf) ·
[![Open the notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cschupfner/from-cholesky-to-svd/blob/main/from_cholesky_to_svd_companion.ipynb)

---

The guide starts with the Cholesky decomposition and works its way to the singular value decomposition. It connects four ways of looking at the same matrix:

- **Algebra:** factorizations (Cholesky, LDLᵀ, LU, QR, eigen, Schur, SVD)
- **Geometry:** ellipses and ellipsoids, their axes, shadows and slices
- **Probability:** covariance and precision, Gaussian conditioning, Gaussian processes
- **Number theory:** binary quadratic forms, Gauss reduction, lattices

Along the way it covers Gram matrices, PCA and ridge regression, kernels and the Schur product theorem, the Riemannian geometry of the SPD cone, conjugate gradients and low-rank methods, and short outlooks on information theory and physics.

**Who it is for:** students who know basic linear algebra (matrix products, transposes, inverses, a first encounter with eigenvalues) and enough Python to run the listings. These notes grew out of my machine-learning studies in Tübingen.

## What is in this repository

| Path | Content |
|---|---|
| `From_Cholesky_to_the_SVD_Guide.pdf` | The guide |
| `from_cholesky_to_svd_companion.ipynb` | Companion notebook: runs top to bottom in Colab, with interactive widgets, 146 known-answer checks and the exercises |
| `code/` | The Python listings printed in the guide; each runs on its own (`python code/cholesky_pure.py`) |
| `source/guide.tex` | LaTeX source of the guide |
| `source/fig/` | Figures used by the guide |
| `source/scripts/` | Python scripts that generate the figures |
| `source/notebook/` | Script that builds the notebook, and a widget test |

## Using the notebook

Open it in Colab with the badge above and choose *Runtime → Run all*. It needs only NumPy, SciPy, Matplotlib and ipywidgets, which Colab already has. Section references such as **[Guide §14.2]** point to the PDF.

## Building from source

```bash
cd source
python scripts/figs.py           # regenerate a figure set (writes to fig/); repeat for the other scripts
latexmk -pdf guide.tex           # build the PDF (needs a standard TeX Live installation)
cd notebook && python build_nb.py   # rebuild the notebook (needs nbformat)
```

## Corrections and comments

Corrections, questions and suggestions are very welcome. Please open an [issue](https://github.com/cschupfner/from-cholesky-to-svd/issues) and mention the page or section. Fixed versions are numbered 1.1, 1.2, …; the version is printed on the title page and in the footer of every page.

## How this was made

Drafted with the help of Claude (Anthropic); all worked examples and code were checked by running them.

## License

- Text and figures (PDF, LaTeX source, figures): [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/), see [`LICENSE-docs`](LICENSE-docs). You may share and adapt them if you credit the author.
- Code (listings, notebook, scripts): [MIT License](LICENSE).

Quotations in the guide (Germain, Blake, Plato, Heraclitus, Laplace, Saint-Exupéry) are short excerpts from their authors and are not covered by these licenses.

## Citation

> Christian Schupfner, *From Cholesky to the SVD: Matrix Decompositions and the Geometry of SPD Matrices*, Version 1.3, December 2026. https://github.com/cschupfner/from-cholesky-to-svd
