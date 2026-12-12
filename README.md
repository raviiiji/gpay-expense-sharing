# Google Pay-Inspired Expense Sharing System (Data Science & Fairness Engine)

[![Live App on Vercel](https://img.shields.io/badge/Live%20Demo-Vercel-000000?logo=vercel)](https://gpay-expense-sharing.vercel.app)
[![Report PDF](https://img.shields.io/badge/Project%20Report-PDF-1A73E8)](https://gpay-expense-sharing.vercel.app/Google_Pay_Expense_Sharing_Report.pdf)

- **Live Web App (Vercel):** https://gpay-expense-sharing.vercel.app
- **Project Report (PDF):** https://gpay-expense-sharing.vercel.app/Google_Pay_Expense_Sharing_Report.pdf

A modular, data-science-driven expense sharing and settlement platform inspired by **Google Pay (GPay) Groups & UPI Splits**. Built with Python, Pandas, NumPy, Scikit-learn, NetworkX, SciPy, Matplotlib, Seaborn, and ReportLab, it pairs **exact integer-paise fairness apportionment** with **graph-based debt simplification**, **anomaly detection**, **user persona clustering**, and **missed-payment risk prediction**.

---

## 1. Repository Structure

```text
├── main.py                                       # End-to-end pipeline & sample I/O runner
├── pyproject.toml                                # Project metadata & pytest configuration
├── requirements.txt                              # Python dependencies
├── README.md                                     # Full documentation & project report
├── data/
│   ├── raw_transactions.csv                      # Messy raw ledger (FX, duplicates, refunds, anomalies)
│   └── cleaned_transactions.csv                  # Validated & standardized dataset
├── src/gpay_split/
│   ├── __init__.py
│   ├── models.py                                 # Typed dataclasses & enums
│   ├── data_generator.py                         # Reproducible synthetic GPay dataset generator
│   ├── preprocessing.py                          # Cleaning, FX normalization, deduplication, imputation
│   ├── splitter.py                               # Multi-mode splitter, Hamilton fairness, refunds, reliability
│   ├── settlement.py                             # Pairwise vs. Min-Cash-Flow graph debt simplification
│   ├── analytics.py                              # Fairness indices, Isolation Forest, K-Means, Risk model
│   ├── visualizer.py                             # 6 publication-grade analytical figures (300 DPI)
│   └── report_generator.py                       # Automated PDF report builder (ReportLab)
├── outputs/
│   ├── charts/                                   # 6 PNG visualizations
│   ├── group_analytics.csv                       # Group-level spend & transfer savings
│   ├── user_analytics.csv                        # User balances, reliability & personas
│   ├── detected_anomalies.csv                    # Flagged outlier transactions
│   ├── overdue_obligations.csv                   # Unpaid/partial obligations awaiting settlement
│   ├── settlement_summary.csv                    # Simplified UPI transfer plan
│   ├── sample_io_walkthrough.json                # Sample inputs & outputs for all edge cases
│   └── pipeline_metrics.json                     # Aggregated ML, fairness & preprocessing metrics
├── reports/
│   └── Google_Pay_Expense_Sharing_Report.pdf     # Formal PDF project report with charts & tables
└── tests/                                        # Pytest unit & integration test suite
```

---

## 2. Quickstart & Reproduction

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full end-to-end pipeline (data -> preprocessing -> ML -> charts -> PDF report)
python main.py

# 3. Run automated unit & integration tests
python -m pytest -v
```

---

## 3. Methodology: Expense Splitting & Fairness Logic

### 3.1 Supported Splitting Modes
All monetary values are converted to **exact integer minor units** (`1 INR = 100 paise`) prior to arithmetic, completely eliminating IEEE-754 floating-point drift. Every transaction strictly enforces the **zero-sum conservation invariant**:

$$\sum_{u \in P} (\text{paid\_by}_u - \text{owed\_share}_u) = 0$$

| Mode | Use Case | Apportionment Rule |
| :--- | :--- | :--- |
| **`equal`** | Shared meals, cabs, utilities | Equal weights $w_u = 1$ via Hamilton apportionment |
| **`weighted`** | Room-size rent tiers, item counts | Proportional to weights $w_u / \sum w_j$ |
| **`percentage`** | Custom trip/couple shares | Validates $\sum p_u = 100\% \pm 0.5\%$ and apportions |
| **`exact`** | Itemized receipt totals | Exact paise allocation; FX-rescaled when needed |
| **`multi_payer`** | Multiple friends split upfront bill | Combines arbitrary `paid_by` dictionary with any split mode |

### 3.2 Eliminating Penny/Paisa Rounding Drift (Hamilton Fair Tie-Breaker)
Splitting non-divisible amounts (e.g., `₹1,000.00 / 3 = ₹333.333...`) creates a 1-paisa remainder. Naive implementations always charge the extra paisa to the first participant alphabetically (`Aarav`), accumulating systematic bias over time.

Our engine implements **Hamilton's Largest Remainder Method** augmented with a **cumulative millipaise residual tracker**:
1. Compute exact rational share $q_u = A \cdot w_u / \sum w_j$ and floor $f_u = \lfloor q_u \rfloor$.
2. Rank participants by descending fractional remainder $(q_u - f_u)$.
3. Break remainder ties by selecting the participant with the **lowest cumulative signed rounding surcharge** so far, updating each user's signed residual by $(a_u - q_u) \times 1000$ millipaise.

**Observed Benchmark (299 transactions):**
- **Naive Alphabetical Tie-Break:** Max `|bias| = 39.21 paise`, Std Dev `σ = 17.22 paise`.
- **Hamilton Fair Tie-Break:** Max `|bias| = 0.76 paise`, Std Dev `σ = 0.32 paise` (**98.1% reduction in rounding dispersion**).

---

## 4. Dataset Details & Data Preprocessing Pipeline

The raw dataset (`data/raw_transactions.csv`, **307 rows**) simulates 6 months (June–November 2026) of multi-group UPI & card spending across 10 users (`Aarav` through `Jaya`) and 4 groups (`Roommates_Apt4B`, `Goa_Trip_2026`, `Office_Lunch_Squad`, `Weekend_Roadtrip`).

### Preprocessing Audit Summary (`307 raw -> 299 cleaned rows`)
1. **Currency & FX Normalization (`16` rows):** Parses messy strings (`"₹1,450.50"`, `"INR 820"`, `"$45.00"`, `"EUR 30.00"`) and normalizes foreign currencies to `INR` (`USD=84.0`, `EUR=91.0`), proportionally rescaling `paid_by_json` and `exact` split maps so post-FX totals stay zero-sum.
2. **Corrupt / Zero-Value Filtering (`2` rows dropped):** Removes unparseable amounts (`"N/A"`) and zero-rupee failed UPI pings (`"0.00"`).
3. **Deduplication (`6` duplicates removed):** Drops accidental webhook retries sharing `(group_id, tx_type, payer, description, amount_inr)` within a `300s` window.
4. **Text Standardization & Imputation:** Normalizes whitespace/casing across users and categories; imputes **`11` missing categories** via description keyword matching and **`9` missing participant lists** from group rosters.
5. **Refund Linking (`5` refunds):** Links `tx_type = "refund"` events to `parent_tx_id`, inheriting the parent transaction's original split weights.
6. **Outlier Flagging (`9` statistical outliers):** Flags group-level IQR upper-fence (`Q3 + 1.5·IQR`) and Z-score (`> 2.5`) spikes.

---

## 5. Handling of Special Edge Cases

1. **Uneven Multi-Payer Contributions:** A bill paid jointly (e.g., Aarav pays `₹8,500` and Bhavna pays `₹3,500` of a `₹12,000` villa split `25/25/30/20%`) credits both payers against their respective consumed shares (`Aarav +₹5,500`, `Bhavna +₹500`, `Farah -₹3,600`, `Gaurav -₹2,400`).
2. **Full & Partial Refunds:** Refunds reverse the *original* split proportions rather than defaulting to equal splits. Both `paid_by` (merchant refund receiver) and `owed_share` are negated so combined net balances converge cleanly to the true post-refund obligation.
3. **Missed, Partial & Overdue Payments:** Tracks per-debtor status (`settled`, `partial`, `missed`, `pending`), `settled_ratio`, and `days_to_settle`, computing:
   - Real-time **Unsettled Overdue Exposure** (`₹272,128.34` total across all unsettled/partial entries).
   - A **0–100 Payment Reliability Score** classifying users into *Trusted* (`>= 85`), *Moderate Risk* (`65–85`), and *High Missed-Payment Risk* (`< 65`).
4. **Graph-Based Debt Simplification:** Converts raw bilateral debt cycles into a minimal set of at most $N - 1$ transfers via exact-pair cancellation followed by max-heap greedy Min-Cash-Flow optimization, preserving exact net balances.

---

## 6. Key Data Science & ML Insights

### 6.1 Spending & Debt Simplification Summary
- **Transfer Reduction:** Across all 4 groups, Min-Cash-Flow simplification reduces required UPI payments from **`48` raw pairwise transfers to `18` simplified transfers (-62.5%)** (`Goa_Trip_2026` alone drops from `15` to `5` transfers, `-66.7%`).
- **Contribution Parity:** Jain's Fairness Index on user `paid / consumed` parity is **`0.9017`**.

### 6.2 Machine Learning Models (Scikit-learn)
1. **Anomaly Detection (Isolation Forest + IQR):** Flags **`14` anomalous transactions** (`outputs/detected_anomalies.csv`), surfacing injected outliers such as `GPAY-ANOM-02` (`₹68,900`, `Goa_Trip_2026`, Z=`6.45`), `GPAY-ANOM-01` (`₹46,500`, `Office_Lunch_Squad`, Z=`8.83`), `GPAY-ANOM-03` (`₹34,200`, `Weekend_Roadtrip`, Z=`4.94`), and `GPAY-ANOM-04` (`₹29,800`, `Roommates_Apt4B`).
2. **K-Means User Behavioral Personas (PCA variance explained: `84.9%`):**
   - **Anchor Payers (`Aarav`, `Bhavna`):** Avg `paid/consumed = 1.21`, avg reliability `91.9`, avg settlement delay `2.08` days.
   - **Balanced Settlers (`Farah`, `Diya`, `Jaya`, `Chirag`, `Hina`):** Avg `paid/consumed = 0.93`, avg reliability `87.4`, avg delay `3.35` days.
   - **Late / High-Risk Settlers (`Ishaan`, `Eshan`, `Gaurav`):** Avg reliability `57.8` (Ishaan `47.6`, Eshan `58.2`), avg delay `9.55` days.
3. **Missed/Late Payment Risk Classifier (Logistic Regression, 5-Fold Stratified CV):** Achieves **`ROC-AUC = 0.7182 ± 0.0541`** across `291` closed expenses. Top positive risk drivers: `participant_count` (`+0.575`), `log_amount` (`+0.330`), and `max_debtor_missed_rate` (`+0.323`).

### Visual Analytics
| Group & Category Spend | User Cashflow & Net Balances |
| :---: | :---: |
| ![Category & Group Spend](outputs/charts/01_spending_by_category_and_group.png) | ![User Cashflow](outputs/charts/02_user_cashflow_and_balances.png) |

| Monthly Trends & Anomalies | Debt Simplification Network |
| :---: | :---: |
| ![Trends & Anomalies](outputs/charts/03_monthly_spending_trends.png) | ![Debt Network](outputs/charts/04_debt_simplification_network.png) |

| Fairness & Reliability Dashboard | User Personas (K-Means + PCA) |
| :---: | :---: |
| ![Fairness & Reliability](outputs/charts/05_fairness_and_reliability_dashboard.png) | ![User Clustering](outputs/charts/06_user_clustering_pca.png) |

---

## 7. Sample Inputs & Outputs

Full JSON output is stored in [`outputs/sample_io_walkthrough.json`](outputs/sample_io_walkthrough.json).

1. **Equal Split with Rotating Rounding (`3 x ₹1,000.00` among `Aarav, Bhavna, Chirag`):**
   - Tx 1: `Aarav: ₹333.34, Bhavna: ₹333.33, Chirag: ₹333.33`
   - Tx 2: `Aarav: ₹333.33, Bhavna: ₹333.34, Chirag: ₹333.33`
   - Tx 3: `Aarav: ₹333.33, Bhavna: ₹333.33, Chirag: ₹333.34`
   - Result: Every participant absorbed `+1 paisa` exactly once (`cumulative bias = 1 millipaise` each).
2. **Weighted Rent (`₹46,000.00`, weights `{Aarav: 1.3, Bhavna: 1.3, Chirag: 1.0, Diya: 1.0}`):**
   - Owed: `Aarav: ₹13,000, Bhavna: ₹13,000, Chirag: ₹10,000, Diya: ₹10,000`.
3. **Multi-Payer + Percentage Split (`₹12,000.00`, paid `Aarav ₹8,500 + Bhavna ₹3,500`, split `25/25/30/20%`):**
   - Net deltas: `Aarav: +₹5,500, Bhavna: +₹500, Farah: -₹3,600, Gaurav: -₹2,400`.
4. **Proportional Partial Refund (`₹4,000.00` refunded to `Aarav` on the transaction above):**
   - Refund delta: `Aarav: -₹3,000, Bhavna: +₹1,000, Farah: +₹1,200, Gaurav: +₹800`.
   - Combined net balance: `Aarav: +₹2,500, Bhavna: +₹1,500, Farah: -₹2,400, Gaurav: -₹1,600` (exact ₹8,000 net expense).
5. **Debt Simplification (`{Aarav: +4500, Bhavna: +1500, Chirag: -2000, Diya: -1500, Eshan: -2500}`):**
   - Simplified transfers (`3` transfers instead of `6`): `Diya -> Bhavna: ₹1,500`, `Eshan -> Aarav: ₹2,500`, `Chirag -> Aarav: ₹2,000`.

---

## 8. Challenges Encountered & Future Improvements

### Challenges Encountered
- **FX Rounding Drift on Exact Splits:** Converting `USD`/`EUR` exact-split transactions to `INR` introduced small discrepancies (up to ~40 paise) between the converted total and pre-FX exact amounts. Resolved by proportionally rescaling exact-split maps during preprocessing.
- **Co-Debtor Guilt-by-Association:** Evaluating settlement reliability solely from transaction-level status initially penalized reliable co-debtors whenever a frequent defaulter was in the same split. Resolved by tracking per-debtor settlement status (`debtor_settlement_json`) alongside aggregate status.

### Future Improvements
- **Smart UPI Reminder Scheduling:** Trigger personalized Google Pay reminder nudges before due dates using the Logistic Regression risk probability.
- **Itemized Receipt OCR Integration:** Extract line items, GST, and tip allocations directly from uploaded bills into `weighted`/`exact` split parameters.
- **ILP-Based Subset-Sum Transfer Minimization:** Upgrade greedy Min-Cash-Flow with an optional Integer Linear Program solver for NP-hard exact minimum transfer counts on large groups.
