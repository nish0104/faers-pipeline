# 💊 FDA Drug Adverse Event Analysis Pipeline

> Analyze millions of FDA adverse event reports to detect dangerous drug combinations and side effect signals — using real pharmacovigilance methods.

![Python](https://img.shields.io/badge/Python-3.13-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?style=flat-square)
![FDA FAERS](https://img.shields.io/badge/FDA_FAERS-Free_API-green?style=flat-square)
![NetworkX](https://img.shields.io/badge/NetworkX-Graph_Analysis-orange?style=flat-square)

---

## 🧠 What This Project Does

The FDA Adverse Event Reporting System (FAERS) contains millions of reports of bad drug reactions submitted by doctors, patients, and pharmaceutical companies. This project builds an end-to-end pipeline that:

1. **Fetches** adverse event reports from the free FDA FAERS API
2. **Cleans & structures** drug + reaction data
3. **Detects signals** using Reporting Odds Ratio (ROR) — the standard pharmacovigilance method
4. **Maps drug interactions** as an interactive network graph
5. **Serves insights** through a Streamlit dashboard

---

## 🏗️ Project Structure

```
faers-pipeline/
├── data/
│   ├── raw/          # Raw API responses
│   ├── cleaned/      # Structured drug-reaction pairs
│   └── analysis/     # ROR signals, network data
├── src/
│   ├── ingestion/    # FDA FAERS API client
│   ├── cleaning/     # Data cleaning & structuring
│   ├── analysis/     # Disproportionality analysis (ROR)
│   └── visualization/# Network graph builder
├── pipeline.py       # Master orchestrator
├── app.py            # Streamlit dashboard
└── requirements.txt
```

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Data Source | FDA FAERS API (free, no key) |
| ETL | Python, Pandas |
| Statistics | Scipy, Numpy |
| Network Analysis | NetworkX |
| Visualization | Plotly, Pyvis |
| Dashboard | Streamlit |

---

## ⚙️ Setup

```bash
git clone https://github.com/nish0104/faers-pipeline.git
cd faers-pipeline
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python pipeline.py --drug "aspirin" --limit 1000
streamlit run app.py
```

---

## 📊 Key Features

- **ROR Signal Detection** — finds statistically significant drug-reaction pairs
- **Drug Interaction Network** — visual map of dangerous drug combinations
- **Severity Analysis** — filters by hospitalization, death, life-threatening events
- **Any Drug** — search any drug name from the FDA database

---

## 👩‍💻 Author

**Nishthaben Vaghani**
- Portfolio: [nishthaben-vaghani.vercel.app](https://nishthaben-vaghani.vercel.app)
- GitHub: [@nish0104](https://github.com/nish0104)
