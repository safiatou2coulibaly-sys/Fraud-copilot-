# Medicare Fraud Detection AI Copilot

A conversational AI analyst for exploring Medicare provider billing anomalies. Ask natural-language questions and get analyst-style answers backed by a trained machine learning model and 1.2 million real provider records.

**Live demo:** *(add your Streamlit Cloud URL here after deployment)*

---

## What It Does

- Scores every Medicare provider in the 2024 CMS dataset using an **Isolation Forest** anomaly model trained on 21 billing-pattern features
- Assigns each provider an **anomaly score (0–1)** and a **risk tier** (High / Medium / Low)
- Surfaces a **Claude-powered chat interface** where analysts can ask questions in plain English
- Claude uses **tool use** to query the scored dataset in real time and return grounded, data-backed answers

---

## Example Questions

| Question | What happens |
|---|---|
| "Show me the top 10 riskiest providers in Florida" | Returns a ranked table filtered to FL |
| "Tell me about NPI 1234567890" | Pulls full provider profile with risk badge |
| "What's the fraud risk breakdown for cardiologists?" | Aggregates High/Medium/Low counts for the specialty |
| "Which signals does the model use to detect fraud?" | Explains the top 10 Isolation Forest features |
| "Which Texas internists should I investigate first?" | Filters + ranks by state and specialty |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Data | CMS Medicare Physician & Other Practitioners 2024, OIG LEIE exclusions |
| Feature engineering | pandas |
| Anomaly model | scikit-learn Isolation Forest |
| AI chat | Anthropic Claude (`claude-sonnet-4-5`) with tool use |
| Frontend | Streamlit |
| Deployment | Streamlit Community Cloud |

---

## Project Structure

```
fraud-copilot/
├── app/
│   └── main.py                  # Streamlit chat interface
├── src/
│   ├── build_features.py        # Phase 1: ETL + feature engineering
│   ├── train_model.py           # (archived) XGBoost supervised approach
│   └── train_anomaly_model.py   # Phase 2: Isolation Forest training
├── models/
│   ├── anomaly_model.pkl        # Trained Isolation Forest
│   └── scaler.pkl               # StandardScaler fitted on training data
├── data/
│   └── processed/
│       ├── providers_features.csv   # Provider-level feature matrix
│       └── providers_scored.csv     # Features + anomaly_score + risk_tier
├── .streamlit/
│   └── config.toml              # Theme + server config
├── requirements.txt
└── .env                         # Local secrets (not committed)
```

---

## Local Setup

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/fraud-copilot.git
cd fraud-copilot
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Add your Anthropic API key

```bash
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env
```

### 3. Download the data and train the model

The raw data files are not committed (too large). To reproduce the pipeline:

1. Download the [CMS Medicare Physician & Other Practitioners 2024 dataset](https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-provider-and-service)
2. Download the [OIG LEIE exclusions list](https://oig.hhs.gov/exclusions/exclusions_list.asp)
3. Update the file paths in `src/build_features.py`
4. Run the pipeline:

```bash
python src/build_features.py       # ~3-4 min — builds providers_features.csv
python src/train_anomaly_model.py  # ~2 min — builds providers_scored.csv + model files
```

### 4. Launch the app

```bash
streamlit run app/main.py
```

---

## Deployment to Streamlit Community Cloud

1. Push this repo to GitHub (the `.gitignore` already excludes `.env`, secrets, model files, and data)
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → select your repo
3. Set **Main file path** to `app/main.py`
4. Under **App Settings → Secrets**, add:
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   ```
5. Deploy — Streamlit Cloud installs `requirements.txt` automatically

> **Note:** `models/` and `data/processed/` must be committed for the deployed app to work, or you can use [Git LFS](https://git-lfs.github.com/) for the large files. The `.pkl` and `.csv` files are excluded by default in `.gitignore` — remove those exclusions before your final push.

---

## How the Model Works

The **Isolation Forest** algorithm detects anomalies by randomly partitioning the feature space. Providers that are isolated quickly (require fewer splits) are more anomalous — they exist in sparse regions of the billing-pattern distribution.

**Top features driving anomaly scores:**

| Feature | Why it matters |
|---|---|
| `charge_to_payment_ratio` | Unusually high submitted charges vs Medicare payment signals upcoding |
| `payment_per_bene` | Outlier payments per patient suggest over-utilization |
| `services_per_bene` | Excessive services per patient is a known fraud pattern |
| `n_unique_hcpcs` | Very narrow code sets can indicate billing mills |
| `hcpcs_diversity` | Repetitive billing across many patients is a red flag |

**Risk tiers:**
- 🔴 **High** — top 1% most anomalous (~12,000 providers)
- 🟡 **Medium** — top 10% (~108,000 providers)
- 🟢 **Low** — remaining 89%

---

## Data Sources

- **CMS Medicare Physician & Other Practitioners by Provider and Service (2024)**
  Public data published by the Centers for Medicare & Medicaid Services.
  [data.cms.gov](https://data.cms.gov)

- **OIG List of Excluded Individuals/Entities (LEIE)**
  Published by the HHS Office of Inspector General.
  [oig.hhs.gov](https://oig.hhs.gov/exclusions/)

---

## Disclaimer

This tool is a **portfolio project** built for educational and demonstration purposes. It is not intended for use in actual fraud investigations or compliance decisions. Anomaly scores reflect statistical outliers in billing patterns, not confirmed fraud.
