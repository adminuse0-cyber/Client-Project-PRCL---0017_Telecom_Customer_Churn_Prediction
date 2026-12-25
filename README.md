# Telecom Customer Churn Prediction (`PRCL-0017`)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Pipeline-orange?logo=scikit-learn&logoColor=white)
![MySQL](https://img.shields.io/badge/MySQL-SQLAlchemy%20%7C%20PyMySQL-4479A1?logo=mysql&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

An end-to-end Machine Learning and Data Science project built to predict customer churn for a telecom service provider, generate churn risk scores, assign binary `CHURN-FLAG` labels, and prioritize subscribers for retention campaigns.

---

## Business Problem & Objectives

Customer acquisition in the telecom industry is significantly more expensive than customer retention. Using subscriber demographics and service usage metrics, this project delivers four core business outcomes:

1. **Churn Pattern Discovery (EDA):** Analyze demographic and usage patterns (`age`, `state`, `telecom_partner`, `calls_made`, `sms_sent`, `data_used`, `estimated_salary`, and customer tenure) associated with churn.
2. **Churn Probability & Risk Scoring:** Predict churn probabilities (`0%`–`100%`) and segment subscribers into structured risk tiers (`High`, `Medium`, `Low`).
3. **Binary Churn Flagging (`CHURN-FLAG`):** Generate actionable `YES (1)` / `NO (0)` flags to identify at-risk customers.
4. **Retention Campaign Prioritization:** Rank customers by churn risk score and map each tier to a recommended retention action.

---

## Dataset Overview

* **Source:** Remote MySQL Database (`project_telecom.telecom_churn_data`) with automatic local CSV backup (`telecom_churn_backup.csv`)
* **Records & Columns:** `243,553` records × `14` columns
* **Data Completeness:** `0` missing values, `0` duplicate rows, `0` duplicate `customer_id`s
* **Target Distribution (`churn`):**
  * **No Churn (`0`):** `194,726` (`79.95%`)
  * **Churn (`1`):** `48,827` (`20.05%`)

| Column | Data Type | Description |
| :--- | :--- | :--- |
| `customer_id` | `int64` | Unique subscriber ID (excluded from modeling; retained for reporting) |
| `telecom_partner` | `object` | Telecom provider (`Reliance Jio`, `Vodafone`, `BSNL`, `Airtel`) |
| `gender` | `object` | Subscriber gender (`F`, `M`) |
| `age` | `int64` | Subscriber age (`18`–`74` years) |
| `state` | `object` | State of residence (`28` unique states) |
| `city` | `object` | City of residence (`6` unique cities) |
| `pincode` | `int64` | Postal code |
| `date_of_registration` | `object` | Account registration date |
| `num_dependents` | `int64` | Number of dependents (`0`–`4`) |
| `estimated_salary` | `int64` | Estimated annual salary |
| `calls_made` | `int64` | Number of calls made |
| `sms_sent` | `int64` | Number of SMS sent |
| `data_used` | `int64` | Mobile data consumed |
| `churn` | `int64` | **Target Variable:** `1` = Churn, `0` = No Churn |

---

## Project Workflow

### 1. Data Ingestion & Quality Audit
* Connected directly to the remote MySQL server via `SQLAlchemy` (`URL.create`) and `PyMySQL` to safely handle special characters in credentials.
* Audited usage columns and identified negative anomalies: `calls_made` (`2.76%`), `sms_sent` (`3.03%`), and `data_used` (`2.48%`).

### 2. Feature Engineering & Preprocessing
* **Tenure Features:** Derived `tenure_days`, `tenure_months`, `reg_year`, and `reg_month` from `date_of_registration` using the latest registration date as the reference point (preventing future leakage).
* **Anomaly Handling:** Created a `has_negative_usage` indicator flag and clipped negative usage metrics to `0`.
* **Behavioral Ratios:** Engineered `total_interactions`, `data_per_call`, `salary_per_dependent`, `calls_per_month`, and `data_per_month`.
* **Leakage-Free Pipeline:** Split data using a **Stratified 80/20 Train-Test Split** (`194,842` train / `48,711` test) and wrapped `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` inside a `scikit-learn` `ColumnTransformer` and `Pipeline`.

### 3. Model Comparison (5-Fold Stratified Cross-Validation)
Evaluated 5 classification models using `class_weight="balanced"` where applicable to address the 80/20 class imbalance:

| Model | CV Accuracy | CV Precision | CV Recall | CV F1-Score | CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 0.5082 | 0.2027 | 0.4952 | 0.2875 | **0.5030** |
| **Extra Trees** | 0.5548 | 0.2021 | 0.4143 | 0.2716 | 0.5024 |
| **Gradient Boosting** | 0.7995 | 0.2000 | 0.0000 | 0.0001 | 0.5023 |
| **Decision Tree** | 0.4563 | 0.2008 | 0.5749 | 0.2954 | 0.5011 |
| **Logistic Regression** | 0.5073 | 0.1997 | 0.4846 | 0.2828 | 0.5001 |

### 4. Hyperparameter Tuning & Holdout Evaluation
Tuned the top baseline model (**Random Forest**) using `GridSearchCV` (3-Fold Stratified CV optimizing `roc_auc`):
* **Best Parameters:** `n_estimators=150`, `max_depth=10`, `min_samples_leaf=5`
* **Best Tuned CV ROC-AUC:** `0.5027`

**Holdout Test Set Performance (`48,711` samples):**
* **Accuracy:** `0.5234`
* **Precision:** `0.2015`
* **Recall:** `0.4649`
* **F1-Score:** `0.2812`
* **ROC-AUC:** `0.5010`
* **PR-AUC:** `0.2002`

---

## Key Analytical Insights & Recommendations

* **Data Signal Finding:** Across all 5 model families and EDA correlation checks, churn exhibits near-uniform distribution across demographics (`age`, `gender`, `state`, `telecom_partner`) and basic usage counters, resulting in ~`0.50` ROC-AUC. This indicates that basic static demographic and aggregate usage fields alone do not carry strong predictive separation for churn in this dataset.
* **Business Recommendation:** To achieve production-grade churn prediction, integrate longitudinal and service-experience telemetry such as **monthly usage drop trends**, **customer support complaint counts**, **billing/recharge delays**, **plan/tariff switches**, and **network drop rates**.
* **Retention Operations:** Customers are scored (`0`–`100`), assigned `CHURN-FLAG` (`YES`/`NO`), and segmented into `High`, `Medium`, and `Low` risk tiers for prioritized outreach.

---

## Tech Stack

* **Language:** Python 3.x
* **Database:** MySQL, SQLAlchemy, PyMySQL
* **Data Processing:** Pandas, NumPy
* **Visualization:** Matplotlib, Seaborn
* **Machine Learning:** Scikit-Learn (`Pipeline`, `ColumnTransformer`, `StratifiedKFold`, `GridSearchCV`, `permutation_importance`)
* **Environment:** Jupyter Notebook / Anaconda

---

## How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/adminuse0-cyber/](https://github.com/adminuse0-cyber/)<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install dependencies:**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn sqlalchemy pymysql
   ```

3. **Configure database credentials:**
   Set your MySQL credentials via environment variables (or update the connection block locally—avoid committing real passwords to public repositories).

4. **Run the notebook:**
   ```bash
   jupyter notebook PRCL-0017_Telecom_Customer_Churn_Prediction_3.ipynb
   ```
   Execute **Kernel → Restart & Run All** to reproduce all EDA plots, model evaluations, and retention outputs.

---

## Author

**Krish Kukadiya**  
* **Portfolio:** [krishkukadiya.netlify.app](https://krishkukadiya.netlify.app/)  
* **LinkedIn:** [linkedin.com/in/krish-kukadiya-71465a28a](https://www.linkedin.com/in/krish-kukadiya-71465a28a)  
* **GitHub:** [github.com/adminuse0-cyber](https://github.com/adminuse0-cyber)
