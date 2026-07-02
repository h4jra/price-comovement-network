# Item-Level Price Co-Movement Network using CPI Data

Course project for **Discrete Structures**. Models consumer items (products) as nodes in a
graph and connects two items if their monthly price-change patterns move similarly across a
large number of cities. Built from three years (2023–2025) of CPI/SPI data covering multiple
Pakistani cities and item categories.

## Overview

- **Nodes:** consumer items (grouped into 7 categories: Food, Tobacco, Fuel & Lighting,
  Household & Personal Care, Clothing & Footwear, Transport, Services & Misc.)
- **Edges:** two items are connected in year *y* if at least `K` cities show cosine similarity
  ≥ `τ` between their monthly price-change vectors for that year.
- **Weighting schemes:** unweighted, weighted by city-agreement count, and weighted by average
  cosine similarity across all cities.

## Pipeline (`src/comovement_network.py`)

1. **Data loading** — reads item/city/year price-change vectors from `data/`.
2. **Cosine similarity** — computes item-pair similarity per city, per year.
3. **Aggregation across cities** — counts how many cities agree (≥ τ) on each item pair, and
   the average similarity across cities.
4. **Graph construction** — builds unweighted and weighted graphs per year (`τ=0.5`, `K=3` by
   default).
5. **Centrality analysis** — degree, closeness, and betweenness centrality per year, plus
   weighted degree.
6. **Temporal analysis** — edge persistence/appearance/disappearance across years, stability of
   top-centrality items, and connected-component evolution.
7. **Category analysis** — within-category and between-category edge density.
8. **Sensitivity analysis** — effect of varying `τ` and `K` on edge count and component
   structure.
9. **Visualization** — generates 6 summary figures (network layouts, centrality bar charts,
   sensitivity curves, temporal edge transitions, category density heatmaps) into `outputs/`.

## Repository Structure

```
.
├── src/
│   └── comovement_network.py       # full analysis pipeline
├── data/
│   ├── Price_Change_Vectors_and_Categories.xlsx   # item price-change vectors + category labels
│   └── SPI_CPI_Combined_2023_2025_Final.xlsx      # raw combined SPI/CPI dataset
├── report/
│   └── Price_CoMovement_Network_Report.docx       # technical report
├── outputs/                        # generated figures (created on run, not tracked in git)
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone <https://github.com/h4jra/price-co-movement-network.git>
cd <price co-movement network>
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
python src/comovement_network.py
```

This prints the full analysis to the console (similarity summaries, centrality tables, temporal
comparisons, category density, sensitivity tables) and saves six figures to `outputs/`:

| File | Description |
|---|---|
| `fig1_unweighted.png` | Unweighted item network per year |
| `fig2_weighted.png` | Weighted (avg cosine similarity) network per year |
| `fig3_centrality.png` | Top-15 items by each centrality measure, per year |
| `fig4_sensitivity.png` | Effect of varying τ and K on edges/components |
| `fig5_temporal.png` | Edge appearance/disappearance and total-edge trends across years |
| `fig6_category.png` | Within/between-category edge density heatmaps |

## Configuration

Key parameters at the top of `src/comovement_network.py`:

```python
TAU = 0.5   # cosine similarity threshold
K   = 3     # minimum number of cities required to agree
```

## Data Source

Data derived from the Pakistan Bureau of Statistics price data portal:
https://www.pbs.gov.pk/price/

## Report

See `report/Price_CoMovement_Network_Report.docx` for full methodology, results, and analysis.


