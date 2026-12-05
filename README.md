# Customer Personality Analysis: Customer Segmentation with K-Means

An unsupervised machine learning project that segments customers into distinct groups based on their income and purchasing behaviour, so marketing and retention strategies can be tailored to each segment. The trained K-Means model and scaler are saved so new customers can be assigned to a segment.

## Dataset

- **File:** `customer_segmentation.csv` (not included in this repository)
- **Source:** [Customer Personality Analysis on Kaggle](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis)
- **Size:** 2,240 rows x 29 columns (2,216 rows after dropping 24 records with missing `Income`)
- **Contents:** customer demographics (birth year, education, marital status, income, kids/teens at home), product spending (wines, fruits, meat, fish, sweets, gold), purchase channels (web, catalog, store, deals), web visits, and campaign responses.

> The data is excluded via `.gitignore`. Download it from the link above and place `customer_segmentation.csv` in the project root (next to the notebook) before running.

## Project Structure

```
Customer Personality Analysis/
├── cust_seg.ipynb          # Main notebook (EDA, clustering, evaluation, export)
├── segmentation.py         # Script for segmenting customers with the saved model
├── kmeans_model.pickle     # Trained K-Means model (K=4)
├── scaler.pickle           # Fitted StandardScaler
├── requirements.txt        # Python dependencies
├── .gitignore
├── README.md
└── customer_segmentation.csv   # Download separately (git-ignored)
```

## Approach

1. **Data cleaning:** dropped 24 rows with missing `Income`.
2. **Feature engineering:**
   - `Age` (from `Year_Birth`)
   - `Total_Children` (`Kidhome` + `Teenhome`)
   - `Total_Spending` (sum of all six product categories)
   - `Customer_Since` (days since enrolment)
   - `AcceptedAny` (accepted at least one campaign)
   - `Age_Group` (binned age)
3. **EDA:** distributions of age, income and spending; income by education; spending by marital status; correlation heatmap; average spending by education.
4. **Feature selection & scaling:** `Income`, `Total_Spending`, `NumWebPurchases`, `NumStorePurchases`, `NumWebVisitsMonth`, standardised with `StandardScaler`.
5. **Choosing K:** elbow method (inertia) and silhouette score for K = 2 to 10.
6. **Final model:** K-Means with **K = 4** (`random_state=42`, `n_init=10`).
7. **Visualisation:** 2-D PCA projection of the clusters.
8. **Export:** model and scaler saved with `joblib`.

## Results

Average feature values per cluster:

| Cluster | Customers | Avg. income | Avg. total spending | Web purchases | Store purchases | Web visits / month | Profile |
|---|---|---|---|---|---|---|---|
| 0 | 1,050 | 34,578 | 105 | 2.1 | 3.2 | 6.5 | Low income, low spend, frequent web browsers |
| 1 | 611 | 75,695 | 1,256 | 4.5 | 8.5 | 2.5 | High income, highest spend, store-focused, few web visits |
| 3 | 554 | 58,767 | 843 | 7.4 | 7.7 | 6.3 | Upper-mid income, high spend, heavy online buyers |
| 2 | 1 | 666,666 | 62 | 3.0 | 3.0 | 6.0 | Single extreme income outlier |

**Suggested actions**
- **Cluster 1 (premium):** loyalty programs, premium and in-store offers.
- **Cluster 3 (digital-first):** online promotions, email and web campaigns.
- **Cluster 0 (budget):** discounts and deal-driven offers to lift spend.

**Note:** Cluster 2 contains one customer with an income of 666,666, a data outlier that K-Means isolated into its own cluster. Removing or capping such outliers before clustering would give a cleaner split.

## Getting Started

```bash
# 1. Clone the repository
git clone https://github.com/Saurabh28032001/<repo-name>.git
cd <repo-name>

# 2. Create and activate a virtual environment
python -m venv cpa
# Windows
cpa\Scripts\activate
# macOS / Linux
source cpa/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download customer_segmentation.csv (see Dataset section) into this folder

# 5. Launch the notebook
jupyter notebook cust_seg.ipynb
```

## Using the Saved Model

```python
import joblib
import pandas as pd

model = joblib.load("kmeans_model.pickle")
scaler = joblib.load("scaler.pickle")

new_customer = pd.DataFrame([{
    "Income": 58000,
    "Total_Spending": 900,
    "NumWebPurchases": 7,
    "NumStorePurchases": 8,
    "NumWebVisitsMonth": 6,
}])

segment = model.predict(scaler.transform(new_customer))[0]
print(segment)
```

## Tech Stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, joblib, Jupyter

## Possible Improvements

- Remove or cap income outliers before clustering
- Compare K-Means with Hierarchical, DBSCAN or Gaussian Mixture clustering
- Include more features (age, children, campaign response) and compare segment quality
- Wrap `segmentation.py` in a small Streamlit or FastAPI app

## Author

**Saurabh Singh**
[GitHub](https://github.com/Saurabh28032001) | [LinkedIn](https://linkedin.com/in/saurabh-singh-a9697418b)
