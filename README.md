# Medical Insurance Cost Analysis

Exploratory analysis, preprocessing, and feature engineering for medical insurance charges using the [Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance). The goal is to understand what drives insurance costs and prepare a model-ready feature set.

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
6. **Encoding** — map binary labels and one-hot encode region
7. **Feature engineering** — bin BMI into WHO-style categories and one-hot encode them
8. **Scaling** — standardize `age`, `bmi`, and `children` with `StandardScaler`
9. **Feature selection** — Pearson correlation vs `charges`, then chi-square tests on categorical features
10. **Final frame** — `final_df` with the engineered columns ready for modeling

## Encoding and engineered features

After cleaning, categorical fields are converted to numeric flags:

| Original | Encoded columns | Notes |
| --- | --- | --- |
| `sex` | `is_female` | `female` → 1, `male` → 0 |
| `smoker` | `is_smoker` | `yes` → 1, `no` → 0 |
| `region` | `region_northwest`, `region_southeast`, `region_southwest` | `northeast` is the dropped baseline (`drop_first=True`) |

BMI is cut into categories, then dummy-encoded (`underweight` is the dropped baseline):

| BMI range | Label |
| --- | --- |
| 0–18.5 | `underweight` |
| 18.5–24.9 | `normal` |
| 24.9–29.9 | `overweight` |
| 29.9+ | `obesity` |

Dummy columns: `bmi_category_normal`, `bmi_category_overweight`, `bmi_category_obesity`.

## Feature selection

- **Pearson correlation** ranks each feature against `charges`.
- **Chi-square** bins `charges` into quartiles and tests each categorical flag. At α = 0.05 the notebook keeps `is_smoker`, `region_southeast`, `is_female`, and `bmi_category_obesity`, and marks the other region/BMI dummies as weaker.

`final_df` currently keeps the full engineered set plus `age`, `bmi`, `children`, and `charges`.

## Setup

Python 3 with Jupyter. Install dependencies:

```bash
pip install numpy pandas seaborn matplotlib scipy scikit-learn jupyter
```

Then open the notebook:

```bash
jupyter notebook Untitled.ipynb
```

Or run it in VS Code / Cursor with the Jupyter extension. Keep `insurance.csv` in the same directory as the notebook.

## Project layout

```
.
├── Untitled.ipynb    # EDA, preprocessing, feature engineering
├── insurance.csv     # source data
└── README.md
```
