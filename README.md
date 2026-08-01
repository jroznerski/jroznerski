<h1 align="center">Hi, I'm Jakub 👋</h1>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&pause=1000&color=7C3AED&center=true&vCenter=true&width=500&lines=Data+Scientist+%F0%9F%87%B5%F0%9F%87%B1;Building+production-grade+ML+systems;XGBoost+%C2%B7+FastAPI+%C2%B7+Docker+%C2%B7+SHAP;From+EDA+to+deployed+APIs" alt="Typing SVG" />
</p>

<p align="center">
  <a href="https://www.linkedin.com/in/jakub-roznerski-2a4b1423b/"><img src="https://img.shields.io/badge/LinkedIn-Jakub%20Roznerski-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" /></a>
  <a href="https://github.com/jroznerski?tab=repositories"><img src="https://img.shields.io/badge/Projects-see%20below-7c3aed?style=for-the-badge&logo=github" /></a>
  <img src="https://img.shields.io/badge/Open%20to-Opportunities-10b981?style=for-the-badge" />
</p>

<p align="center">
  <img src="https://komarev.com/ghpvc/?username=jroznerski&color=7c3aed&style=flat-square&label=Profile+Views" />
</p>

---

## 🧠 About Me

I work across the full data science lifecycle — from exploratory analysis and statistical hypothesis testing to training ML models, building REST APIs, and shipping interactive dashboards.

My work focuses on:
- **Rigorous statistics** — hypothesis testing with proper effect sizes, not just p-values
- **Production mindset** — models that serve real predictions, not just notebooks
- **Clear communication** — dashboards and docs that translate findings into decisions

---

## 🛠 Tech Stack

**Languages & Core**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![SQL](https://img.shields.io/badge/SQL-4479A1?style=flat-square&logo=postgresql&logoColor=white)
![Bash](https://img.shields.io/badge/Bash-4EAA25?style=flat-square&logo=gnu-bash&logoColor=white)

**ML & Data Science**

![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-FF6600?style=flat-square&logo=xgboost&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-explainability-7c3aed?style=flat-square)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat-square&logo=scipy&logoColor=white)

**Deep Learning & NLP**

![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![PySpark](https://img.shields.io/badge/PySpark-E25A1C?style=flat-square&logo=apachespark&logoColor=white)

**APIs & Deployment**

![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-E92063?style=flat-square&logo=pydantic&logoColor=white)

**Statistical Analysis**

![Hypothesis Testing](https://img.shields.io/badge/Hypothesis%20Testing-χ²%20·%20t--test%20·%20Mann--Whitney-3b82f6?style=flat-square)
![Effect Sizes](https://img.shields.io/badge/Effect%20Sizes-Cohen's%20d%20·%20Cramér's%20V-3b82f6?style=flat-square)

---

## 🚀 Featured Projects

### 🛡️ [ChurnGuard — Customer Churn Intelligence Platform](https://github.com/jroznerski/ChurnGuard)

> End-to-end ML system predicting customer churn in real time

| Component | Details |
|---|---|
| **Pipeline** | Data ingestion → feature engineering → XGBoost (CV AUC 0.75) → SHAP |
| **Hypothesis Testing** | 5 statistical tests (χ², Welch t-test, Mann-Whitney U) with effect sizes |
| **API** | FastAPI REST — single & batch prediction, model metrics, live test results |
| **Dashboard** | Streamlit 4-page app — overview, hypothesis tests, live prediction, model performance |
| **Infrastructure** | Docker Compose, GitHub Actions CI, pytest (28 tests) |

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-FF6600?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white)

---

### 🔍 [Vehicle Insurance Claim Fraud Detection](https://github.com/jroznerski/vehicle-claim-fraud-detection)

> End-to-end ML pipeline for detecting fraudulent insurance claims, served via a production-ready REST API

| Component | Details |
|---|---|
| **Dataset** | 15,420 claims · ~6% fraud rate · heavily imbalanced (Kaggle) |
| **Pipeline** | `SimpleImputer → SMOTE → XGBClassifier` — full pipeline serialised to `.pkl`, no preprocessing at inference |
| **Feature Engineering** | Ordinal encoding for ordered categoricals, claim delay feature, `PolicyNumber` leak removed |
| **Tuning** | GridSearchCV · 5-fold stratified CV · CV Average Precision 0.26 |
| **Explainability** | SHAP TreeExplainer (global + per-prediction) · logistic regression (statsmodels) for coefficient analysis · χ² feature significance test |
| **API** | FastAPI REST — returns fraud probability + binary flag at configurable threshold |
| **Deployment** | Docker (`python:3.11-slim`) · threshold 0.091 chosen as precision/recall tradeoff for manual review flagging |

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-FF6600?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-explainability-7c3aed?style=flat-square)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white)

---

### 🏠 [Property Pricing PL — Warsaw Apartment Price Predictor](https://github.com/jroznerski/property-pricing-pl)

> Production-style ML system predicting Warsaw apartment prices, refreshed weekly with live Otodom data

| Component | Details |
|---|---|
| **Data** | ~19 months of Polish real estate listings (Aug 2023 – Jun 2024) + weekly live scraping |
| **Pipeline** | Feature engineering → model training → automated weekly refresh |
| **Scope** | End-to-end: data collection, preprocessing, modelling, deployment |

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)

---

## 📁 More Projects

### 📊 Statistical Analysis & Experimentation

| Project | Description | Stack |
|---|---|---|
| [ab_testing](https://github.com/jroznerski/ab_testing) | Frequentist A/B test for an e-commerce page redesign — Z-test, Welch t-test, power analysis, effect sizes | Python · SciPy · Jupyter |
| [esg_risk_ml_project](https://github.com/jroznerski/esg_risk_ml_project) | ESG risk classification using Random Forest | Python · scikit-learn |
| [credit_score_classification](https://github.com/jroznerski/credit_score_classification) | Credit score classification with precision/recall analysis | Python · scikit-learn |
| [default_rate_calculation](https://github.com/jroznerski/default_rate_calculation) | Default rate vs. macroeconomic factors in a hypothetical Polish bank | Python · pandas |

### 🧬 Deep Learning & Computer Vision

| Project | Description | Stack |
|---|---|---|
| [brest_cancer_prediction](https://github.com/jroznerski/brest_cancer_prediction) | Master's thesis — IDC detection from histopathology images with SVC, CNN & EfficientNetB0 | TensorFlow · Keras · scikit-learn |
| [smokers_detection](https://github.com/jroznerski/smokers_detection) | Binary CNN classifier for smoker vs. non-smoker image detection | TensorFlow · Keras |
| [reuters](https://github.com/jroznerski/reuters) | Multi-class neural network classifier for Reuters news articles | TensorFlow · Keras |

### 🗣️ NLP & Text Classification

| Project | Description | Stack |
|---|---|---|
| [roberta_fake_job](https://github.com/jroznerski/roberta_fake_job) | Fake job posting detection using RoBERTa | HuggingFace · PyTorch |
| [NLP_word_embeddings](https://github.com/jroznerski/NLP_word_embeddings) | Word embedding experiments with Word2Vec and GloVe | Python · Gensim |
| [NLP_intro](https://github.com/jroznerski/NLP_intro) | Sentiment analysis on the Sentimental_Data dataset | Python · NLTK |

### 🔧 Regression & Classical ML

| Project | Description | Stack |
|---|---|---|
| [vehicles](https://github.com/jroznerski/vehicles) | Polynomial regression + Ridge regularization on a vehicles dataset (R²=0.93) | Python · scikit-learn |
| [stroke_predict](https://github.com/jroznerski/stroke_predict) | Stroke likelihood prediction from patient health features | Python · scikit-learn |
| [pointed-gun-at-person_model](https://github.com/jroznerski/pointed-gun-at-person_model) | ML classifier for Phoenix PD incidents involving drawn firearms | Python · scikit-learn |

### ⚙️ Data Engineering & APIs

| Project | Description | Stack |
|---|---|---|
| [vietnam_war_pyspark](https://github.com/jroznerski/vietnam_war_pyspark) | PySpark analysis of Vietnam War bombing operations (1955–1975) | PySpark · Python |
| [NIST_API](https://github.com/jroznerski/NIST_API) | Script for downloading vulnerability reports from the NVD API | Python |
| [Gmail_API](https://github.com/jroznerski/Gmail_API) | Gmail API client for authenticating and downloading email attachments | Python |

---

## 📊 GitHub Stats

<p align="center">
  <img src="https://github-profile-trophy.vercel.app/?username=jroznerski&theme=tokyonight&no-frame=true&row=1&column=6" alt="GitHub Trophies" />
</p>

<p align="center">
  <img src="https://streak-stats.demolab.com?user=jroznerski&theme=tokyonight&hide_border=true" alt="GitHub Streak" />
</p>

---

<p align="center">
  <i>Always open to interesting data science problems and collaborations.</i><br><br>
  <a href="https://www.linkedin.com/in/jakub-roznerski-2a4b1423b/">
    <img src="https://img.shields.io/badge/Connect%20on%20LinkedIn-0A66C2?style=flat-square&logo=linkedin&logoColor=white" />
  </a>
</p>
