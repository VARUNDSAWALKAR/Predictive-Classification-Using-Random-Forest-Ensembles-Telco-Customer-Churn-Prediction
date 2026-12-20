# Dataset Source & Download Instructions

- **Dataset Name:** Telco Customer Churn
- **Kaggle Link:** https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- **Original File:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Size:** 7,043 rows × 21 columns (~977 KB)
- **Target Variable:** `Churn` (`Yes` = 1,869 [26.54%], `No` = 5,174 [73.46%])

## How to Download

### Option 1: Kaggle Website
1. Visit https://www.kaggle.com/datasets/blastchar/telco-customer-churn
2. Click **Download** to obtain `WA_Fn-UseC_-Telco-Customer-Churn.csv`.
3. Place the CSV inside this `data/` directory.

### Option 2: Kaggle CLI
```bash
pip install kaggle
kaggle datasets download -d blastchar/telco-customer-churn -p data/ --unzip
```

### Option 3: Google Colab Auto-Load
The notebook `notebooks/telco_churn_random_forest.ipynb` automatically downloads the canonical IBM/Kaggle CSV mirror if the local file is not found.
