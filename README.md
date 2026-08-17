# Medical Insurance Cost Analysis

Exploratory analysis and preprocessing of medical insurance charges using the [Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance). The goal is to understand what drives insurance costs (age, BMI, smoking status, region, and dependents) before building a prediction model.

## Dataset

`insurance.csv` contains **1,338** records and **7** columns:

| Column | Type | Description |
| --- | --- | --- |
| `age` | numeric | Age of the primary beneficiary (18–64) |
| `sex` | categorical | `male` / `female` |
| `bmi` | numeric | Body mass index |
| `children` | numeric | Number of dependents (0–5) |
| `smoker` | categorical | `yes` / `no` |
| `region` | categorical | `northeast`, `northwest`, `southeast`, `southwest` |
| `charges` | numeric | Individual medical costs billed by insurance (target) |

There are no missing values. One duplicate row is removed during cleaning, leaving **1,337** records.

Typical ranges from the data:

- Mean age ≈ 39, mean BMI ≈ 30.7
- Mean charges ≈ $13,270 (highly right-skewed; max ≈ $63,770)

## Notebook

`Untitled.ipynb` walks through:

1. **Load data** — read `insurance.csv` into a pandas DataFrame
2. **EDA** — shape, dtypes, summary stats, and missing-value checks
3. **Distributions** — histograms for numeric columns; count plots for `sex`, `smoker`, `children`, and `region`
4. **Outliers and relationships** — box plots and a numeric correlation heatmap
5. **Cleaning** — copy the frame and drop duplicate rows

## Setup

Python 3 with Jupyter. Install dependencies:

```bash
pip install numpy pandas seaborn matplotlib jupyter
```

Then open the notebook:

```bash
jupyter notebook Untitled.ipynb
```

Or run it in VS Code / Cursor with the Jupyter extension. Keep `insurance.csv` in the same directory as the notebook.

## Project layout

```
.
├── Untitled.ipynb    # EDA and preprocessing
├── insurance.csv     # source data
└── README.md
```
