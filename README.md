# Customer Segmentation Using K-Means Clustering

Segments mall customers by **annual income** and **spending score** using K-Means (Scikit-learn),
with EDA, optimal-K selection (Elbow + Silhouette), a segment report, and a Streamlit dashboard.

## Project structure
```
Customer_Segmentation/
├── dataset/Mall_Customers.csv        # input data
├── notebooks/customer_segmentation.ipynb   # full analysis (Steps 2-9)
├── outputs/
│   ├── charts/                       # saved visualisations
│   ├── segmented_customers.csv       # customers + cluster assignments
│   └── segment_summary.csv           # per-segment statistics
├── app.py                            # Streamlit dashboard
├── requirements.txt
├── generate_sample_data.py           # creates the sample dataset (see note below)
└── README.md
```

## ⚠️ About the dataset
The bundled `dataset/Mall_Customers.csv` is a **synthetic sample** with the same columns and shape (200 rows) as the Kaggle
*Mall Customer Segmentation* dataset, created because Kaggle can't be downloaded automatically.
For genuine results, download the real file from
<https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python>,
put it at `dataset/Mall_Customers.csv`, then re-run the notebook (and the dashboard picks it up automatically).

## Setup & run
```bash
pip install -r requirements.txt

# 1. Analysis notebook
jupyter notebook notebooks/customer_segmentation.ipynb     # Run All

# 2. Dashboard
streamlit run app.py
```

## Method
1. Load and inspect data (shape, missing values, duplicates).
2. EDA: age, gender, income, spending distributions; income-vs-spending scatter; correlation heatmap.
3. Preprocess: drop duplicates/NaNs, select Income + Spending Score, `StandardScaler`.
4. Choose K with the Elbow Method (WCSS) and Silhouette Score (K = 2-10).
5. Fit K-Means (`k-means++`, `random_state=42`) and map centroids back to original units.
6. Name each segment from its **actual centroid** (not a fixed label order).
7. Analyse segments: size, % of total, avg age/income/spending, gender split.
8. Export results and explore them in the dashboard.

## Results (on the bundled sample data)
Best K = **5** (silhouette ≈ 0.62).

| Segment | Customers | Avg income (k$) | Avg spending | Strategy |
|---|---|---|---|---|
| Average Customers | 82 (41%) | 55.6 | 48.2 | Seasonal offers, engagement campaigns |
| Potential Customers | 38 (19%) | 89.4 | 19.0 | Personalised recommendations, promotions |
| Premium Customers | 34 (17%) | 88.6 | 82.9 | Premium offers, loyalty rewards |
| Frequent Spenders | 24 (12%) | 25.3 | 76.8 | Loyalty programmes, suggestions |
| Budget Customers | 22 (11%) | 28.5 | 18.5 | Discounts, coupons |

## Dashboard pages
Overview · Customer Segments · Customer Analysis · Customer Search (by ID) · Business Recommendations.
The sidebar slider lets you change K live.

## Screenshots
Charts are in `outputs/charts/`. Add dashboard screenshots to `outputs/screenshots/` after running the app.
