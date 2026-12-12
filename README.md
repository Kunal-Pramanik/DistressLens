<div align="center">

# 🔍 DistressLens

### Explainable Corporate Bankruptcy Risk · Imbalance-aware · Cost-based
*Predicts which companies are at risk of bankruptcy from their financial ratios, and is honest about how well it does it.*

<br>

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipelines-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-weighted-2E8B57)
![SHAP](https://img.shields.io/badge/SHAP-explanations-8E24AA)
![Vercel](https://img.shields.io/badge/Deployed%20on-Vercel-000000?logo=vercel&logoColor=white)
![Tests](https://img.shields.io/badge/tests-5%20passing-brightgreen)

**[🌐 Live Dashboard](https://distresslens-web.vercel.app)** &nbsp;·&nbsp;
**[🏆 Results](#-results)** &nbsp;·&nbsp;
**[🔬 Method](#-method)** &nbsp;·&nbsp;
**[🚀 Quick Start](#-getting-started)**

</div>

---

## 📑 Table of Contents

1. [Overview](#-overview)
2. [Why v2: What Was Wrong With v1](#-why-v2-what-was-wrong-with-v1)
3. [Results](#-results)
4. [Workflow](#-workflow)
5. [Method](#-method)
6. [Dashboard](#-dashboard)
7. [Data](#-data)
8. [Tech Stack](#-tech-stack)
9. [Project Structure](#-project-structure)
10. [Getting Started](#-getting-started)
11. [Deployment](#-deployment)
12. [Testing](#-testing)
13. [Limitations & Next Steps](#-limitations--next-steps)
14. [Author](#-author)

---

## 🔎 Overview

Lenders, investors and suppliers need to know which companies might fail before it happens. This project scores **6,819 Taiwanese companies** on **94 financial ratios** and flags the ones to review.

It is built around three ideas:

| | Idea | Why it matters |
|---|---|---|
| ⚖️ | **Imbalance-aware evaluation** | Only 3.2% of firms go bankrupt, so accuracy is meaningless. Models are compared with **PR-AUC** and **recall** |
| 💰 | **Cost-based decision threshold** | Missing a bankruptcy costs far more than reviewing a healthy firm. The threshold is set to **minimise expected cost**, not left at 0.5 |
| 🔍 | **Explainable scores** | Every firm's score is broken down into the ratios that raised or lowered it (**SHAP**) |

---

## 🧯 Why v2: What Was Wrong With v1

v1 reported **97% accuracy** and looked finished. A proper audit found four problems:

| # | Problem in v1 | Effect | Fix in v2 |
|---|---|---|---|
| 1 | Judged by accuracy at 3% prevalence | A model that never predicts bankruptcy scores 96.8% | PR-AUC + recall, with confidence intervals |
| 2 | Default 0.5 threshold | **Caught only 8 of 44** bankrupt firms in the test set | Threshold chosen by expected cost on out-of-fold predictions |
| 3 | Features selected using the whole dataset, test rows included | Optimistic results (leakage) | No selection step; every choice made on training folds only |
| 4 | The saved model was not the evaluated model | Deployed model never tested | The exact model scored on the test set is the one saved |

---

## 🏆 Results

> Held-out test set: **1,364 firms, 44 bankrupt**. Never used to choose the model or the threshold.

| | v1 (RF, threshold 0.5) | **v2 (LightGBM, threshold 0.11)** |
|---|:---:|:---:|
| Bankruptcies caught | 8 / 44 | **36 / 44** |
| Recall (95% CI) | 18.2% (10–32%) | **81.8% (68–91%)** |
| False alarms (of 1,320 healthy firms) | 3 | 94 |
| Precision | 72.7% | 27.7% |
| Accuracy | 97.1% | 92.5% |
| Expected cost (missed = 10, false alarm = 1) | 363 | **174 (−52%)** |
| PR-AUC | 0.512 | **0.524** |
| ROC-AUC | 0.944 | **0.952** |

**How to read this:** v2 gives up a little accuracy and raises more false alarms, but it catches **4.5× as many** of the companies that actually failed and cuts the expected cost of mistakes by half. The cost ratio is a business assumption. The dashboard lets you change it and see the effect live.

### Model comparison: 5-fold cross-validation on the training set

| Model | CV PR-AUC | CV ROC-AUC | Test recall @0.5 | Test recall @cost threshold |
|---|:---:|:---:|:---:|:---:|
| v1 Random Forest | 0.438 ± 0.068 | 0.933 | 18.2% | 72.7% |
| Logistic regression (balanced) | 0.404 ± 0.042 | 0.934 | 81.8% | 63.6% |
| Random Forest (balanced) | 0.414 ± 0.085 | 0.931 | 38.6% | 79.5% |
| **LightGBM (weighted)** ✅ | **0.463 ± 0.065** | **0.940** | 59.1% | **81.8%** |

**Key insight:** the **threshold matters more than the algorithm**. v1's own Random Forest goes from 18% to 73% recall once its threshold is set by cost. LightGBM adds the best ranking quality on top of that.

<p align="center">
  <img src="docs/dashboard_preview.png" alt="DistressLens dashboard" width="85%">
</p>

---

## 🔄 Workflow

```mermaid
flowchart TB
    A["📄 6,819 firms · 94 ratios<br/>3.2% bankrupt"] --> B["Audit<br/>drop constant column · flag mixed-scale ratios"]
    B --> C{"Stratified split"}
    C -- "80%" --> D["Training set"]
    C -- "20%" --> T["🔒 Test set<br/>untouched until the end"]
    subgraph CV["5-fold stratified cross-validation (training set only)"]
        direction LR
        M1["v1 Random Forest"]
        M2["Logistic regression<br/>quantile transform · balanced"]
        M3["Random Forest<br/>balanced"]
        M4["LightGBM<br/>class-weighted"]
    end
    D --> CV
    CV --> S["Pick best model<br/>by out-of-fold PR-AUC"]
    S --> TH["Pick threshold<br/>minimise 10·missed + 1·false alarm"]
    TH --> F["Refit on full training set"]
    F --> E["Evaluate once on test set"]
    T --> E
    E --> X["SHAP explanations<br/>per firm"]
    E --> SV["💾 Save the evaluated model"]
    X --> W["🌐 Dashboard on Vercel"]
    SV --> P["predict.py<br/>score new firms"]

    classDef data fill:#E3F2FD,stroke:#1E88E5,color:#0D47A1
    classDef lock fill:#FFEBEE,stroke:#E53935,color:#B71C1C
    classDef model fill:#F3E5F5,stroke:#8E24AA,color:#4A148C
    classDef pick fill:#FFF3E0,stroke:#FB8C00,color:#E65100
    classDef out fill:#E8F5E9,stroke:#43A047,color:#1B5E20
    class A,B,C,D data
    class T lock
    class M1,M2,M3,M4 model
    class S,TH,F,E pick
    class X,SV,W,P out
    style CV fill:#FBF5FC,stroke:#CE93D8
```

---

## 🔬 Method

**1. Data audit.** The 94 ratios come from company financial statements. `Net Income Flag` is constant and is dropped. Some ratio columns mix two scales: most firms are in [0, 1], but some show values around 10⁹–10¹⁰ (24,927 cells in total). Tree models are unaffected by this; the linear model uses a **rank-based quantile transform** instead of standard scaling.

**2. Leak-free comparison.** A stratified 80/20 split keeps the test set aside. On the training set, **5-fold stratified cross-validation** produces **out-of-fold probabilities**: every firm is scored by a model that never saw it. Models are ranked by **PR-AUC**, which measures how well bankrupt firms are ranked above healthy ones when positives are rare.

**3. Handling the imbalance.** Class weights (`class_weight="balanced"` or `scale_pos_weight ≈ 30`) make each bankrupt firm count as much as about 30 healthy ones during training.

**4. Cost-based threshold.** For every threshold from 0.01 to 0.99, on the out-of-fold predictions:

$$\text{expected cost}(t) = C_{\text{miss}} \times \text{missed bankruptcies}(t) + C_{\text{alarm}} \times \text{false alarms}(t)$$

With $C_{\text{miss}} : C_{\text{alarm}} = 10 : 1$, the minimum is at **t = 0.11**. The ratio lives in `config.yaml`.

**5. One final test.** The chosen model is refitted on the full training set, scored **once** on the test set, and that exact object is saved with its threshold. Recall gets a **95% Wilson interval**, because 44 bankrupt firms is a small sample.

**6. Explanations.** LightGBM's built-in **TreeSHAP** (`pred_contrib=True`) splits each firm's score into per-ratio contributions that add up exactly to the model output. The strongest drivers overall are interest-rate burden, the quick ratio, borrowing dependency, cash relative to current liabilities, and return on assets.

---

## 🌐 Dashboard

A static site with no server. `run.py` writes `web/data/results.json`, and the page reads it.

| Tab | What you can do |
|---|---|
| **Overview** | v1 vs v2 confusion matrices on the same test set; the most important drivers |
| **Threshold explorer** | Move the threshold and change the cost ratio; recall, precision, caught, false alarms and cost update live |
| **Model comparison** | Cross-validation table and precision–recall curves for all four models |
| **Explain a company** | Filter to flagged, bankrupt, missed or false-alarm firms; see which ratios drove each score |
| **Data** | Class balance, audit, mixed-scale columns |
| **Method** | The evaluation protocol in plain words |

---

## 📂 Data

| | |
|---|---|
| **Dataset** | [Taiwanese Bankruptcy Prediction](https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction), UCI Machine Learning Repository |
| **Source** | Taiwan Economic Journal, 1999–2009 |
| **Size** | 6,819 firms × 95 financial ratios (94 used) |
| **Target** | `Bankrupt?` (1 = went bankrupt under Taiwan Stock Exchange rules) |
| **Balance** | 6,599 solvent · **220 bankrupt (3.23%)** |
| **Quality** | No missing values, no duplicates; 1 constant column; mixed-scale ratio columns |

---

## 🛠 Tech Stack

| Layer | Tools |
|---|---|
| Language | Python 3.10+ |
| Modelling | scikit-learn (pipelines, CV, metrics), LightGBM |
| Explainability | TreeSHAP (LightGBM `pred_contrib`) |
| Data | pandas, NumPy |
| Dashboard | HTML, CSS, JavaScript, Plotly.js. No build step |
| Deployment | Vercel |
| Testing / CI | pytest, GitHub Actions |

---

## 🗂 Project Structure

```text
DistressLens/
├── run.py                    # compare models → pick threshold → test → save → export
├── predict.py                # score new companies with the saved model
├── config.yaml               # split, folds, cost ratio, paths
├── bankruptcy/
│   ├── data.py               # loading + data audit
│   ├── modeling.py           # candidates, out-of-fold CV, cost curve, metrics
│   └── explain.py            # SHAP values, global importance, top reasons
├── models/
│   ├── model.joblib          # the evaluated model + threshold + feature list
│   └── model_card.json       # metrics, settings, data audit
├── outputs/model_comparison.csv
├── web/                      # static dashboard (deploy on Vercel)
│   ├── index.html · app.js · style.css · vercel.json
│   └── data/results.json
├── notebooks/EDA.ipynb       # exploratory analysis
├── data/taiwanese_bankruptcy.csv
├── tests/test_model.py
└── .github/workflows/ci.yml
```

---

## 🚀 Getting Started

```bash
git clone https://github.com/Kunal-Pramanik/DistressLens.git
cd DistressLens
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

python run.py                                  # ~1 minute; prints the comparison and final results
python -m http.server -d web 8000              # dashboard at http://localhost:8000
python predict.py path/to/companies.csv        # writes companies_scored.csv with risk_score + flag
```

---

## 🌍 Deployment

On [Vercel](https://vercel.com): **Add New → Project** → import this repo → **Root Directory:** `web` → **Framework Preset:** Other → **Deploy**. After re-running `run.py`, commit and push; Vercel redeploys automatically.

---

## ✅ Testing

```bash
pytest -q
```

The tests check data loading and the constant-column drop, that the threshold really minimises expected cost, the cost arithmetic, that out-of-fold scoring cannot memorise (random labels give chance-level AUC), and the recall calculation.

---

## 🚧 Limitations & Next Steps

- **Small positive sample.** 44 bankrupt firms in the test set, so recall's 95% interval is 68–91%. Repeated cross-validation would narrow it.
- **The cost ratio is assumed.** 10:1 is illustrative; in practice it comes from loss-given-default and review costs.
- **Scores are not calibrated probabilities** because of class weighting. Next step: isotonic calibration.
- **One period, one market** (Taiwan, 1999–2009). An out-of-time test would show how well it generalises.
- **Next:** probability calibration, out-of-time validation, monotonic constraints for interpretability.

---

## 👤 Author

**Kunal Pramanik**
 M.Sc. Data Science, Dhirubhai Ambani University (DA-IICT), Gandhinagar

[![GitHub](https://img.shields.io/badge/GitHub-Kunal--Pramanik-181717?logo=github)](https://github.com/Kunal-Pramanik)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-kunal--pramanik-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/kunal-pramanik-5aa131267)
[![Email](https://img.shields.io/badge/Email-202518001%40dau.ac.in-D14836?logo=gmail&logoColor=white)](mailto:202518001@dau.ac.in)

<div align="center"><sub><a href="#-distresslens">⬆ Back to top</a></sub></div>
