# Antarctic mass-budget ensemble

Code for the figures in *A structured-ensemble Antarctic ice sheet mass budget*.

The figure scripts are in this repository. The data they read are released separately on Zenodo.

## Figures

| Figure | Script | Period |
|--------|--------|--------|
| Figure 2 | `code/figures/fig2.py` | 2005–2017 |
| Figure 3 | `code/figures/fig3.py` | 2005–2023 |
| Figure 4 | `code/figures/fig4.py` | 2005–2017 |
| Figure 5 | `code/figures/fig5.py` | 2005–2023 |
| Figure 6 | `code/figures/fig6.py` | survey comparison |
| Figure A1 | `code/figures/figA1.py` | flux-gate selection |
| Figure A2 | `code/figures/figA2.py` | 2005–2023 |
| Figure A3 | `code/figures/figA3.py` | survey comparison |

Figure 1 and the supplementary maps that depend on large external rasters are not included here.

## Data

Download the Zenodo archive and unpack it so the files sit in `data/`. The archive holds the ensemble time series, the IMBIE aggregates used in the figures, the coastline and basin outlines, the flux-gate grids, and the survey caches used by Figures 6 and A3.

These files are not stored on GitHub. Two of the flux-gate grids are larger than GitHub's 100 MB file limit, and the full set is the Zenodo release.

## IMBIE

The raw IMBIE subregion files are not redistributed. The archive includes only the sheet and subregion aggregates drawn in the figures. The underlying assessments are available from the IMBIE data providers.

## Environment

```bash
conda env create -f environment.yml
conda activate amb_ensemble
```

## Running the figures

From the repository root, after the data are in place:

```bash
python code/figures/fig2.py
python code/figures/fig3.py
python code/figures/fig4.py
python code/figures/fig5.py
python code/figures/fig6.py
python code/figures/figA1.py
python code/figures/figA2.py
python code/figures/figA3.py
```

Each script writes a PNG to `outputs/png`, named as in the paper. Figures 6 and A3 also write the survey statistics to `outputs/`.

## Licence

The code is released under CC0; see `LICENSE`. The derived ensemble products in the Zenodo archive are released for open reuse. Third-party outlines remain under their original terms. Only the figure aggregates of IMBIE are included.
