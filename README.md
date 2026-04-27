# 🛡️ CCFD: Credit Card Fraud Detection Chatbot (ARIA)

> **ARIA** — *Advanced Risk Intelligence Agent*: An interactive, explainable LLM-powered assistant for real-time banking fraud investigation.  
> **Master Qualité Logiciel 2025-2026** | Supervised by **Pr. Naoufal Rtayli** | Author: **Douae El Yousfi**

---

## 📖 Project Overview

Traditional fraud detection systems output a risk score but act as **black boxes**, leaving analysts to investigate thousands of alerts without context or prioritization. This project bridges the gap between machine learning and human decision-making by combining a **Random Forest stacking pipeline** with a **locally-run LLM (Mistral-7B)** to create **ARIA** — a chatbot that holds structured, auditable dialogues with fraud analysts.

### 🔍 Core Problem Addressed
- ⚖️ Extreme class imbalance (0.17% fraud in ULB dataset) biases naive classifiers
- 📦 ML models detect anomalies but cannot explain *why* they flag a transaction
- 🚨 Analysts face alert fatigue with no interactive prioritization or customer context
- 💬 Lack of real-time dialogue tools for collaborative investigation

### 🎯 Objectives
1. ✅ **Complete ML Pipeline**: Train & compare 6 algorithms on imbalanced real data using RF probability stacking
2. 🧠 **Context Engineering**: Build dynamic prompts in 5 informational blocks, fully reconstructed at each dialogue turn
3. 🤖 **LLM Chatbot (ARIA)**: Mistral-7B (4-bit NF4 quantization) for local, real-time interactive investigation
4. 📊 **Evaluation Framework**: Measure session quality via convergence speed, verdict accuracy, and ground-truth alignment

---

## 🏗️ Architecture & Workflow

The system follows a modular 5-layer dependency injection design:

```
[SecurityDataEngine] → [LocalLLMEngine] → [ContextEngineer]
                              ↓
                   [InvestigationSession] → [SessionLogger]
```

| Layer | Responsibility |
|-------|----------------|
| **A. SecurityDataEngine** | Loads/balances datasets, enforces fraud presence via `assert()`, reuses trained RF model for real-time scoring |
| **B. LocalLLMEngine** | Runs Mistral-7B-Instruct in 4-bit (NF4) via Hugging Face `bitsandbytes`; `temperature=0.15`, `repetition_penalty=1.1` |
| **C. ContextEngineer** | Assembles 5 dynamic prompt blocks, computes historical deviation %, auto-detects balance wipe patterns |
| **D. SessionLogger** | Logs every turn, detects verdicts via keyword scanning, computes metrics, saves auditable JSON transcripts |
| **E. InvestigationSession** | Orchestrates the dialogue loop, handles `freeze` / `quit` commands, maintains stateless LLM context |

---

## 📊 Datasets

| Dataset | Transactions | Fraud Cases | Fraud Rate | Features |
|---------|-------------|-------------|------------|----------|
| **ULB** (Real) | 284,807 | 492 | 0.17% | V1–V28 (PCA) + Time + Amount |
| **PaySim** (Synthetic) | 6,354,407 | 8,213 | 0.13% | Type, Amount, Balances, Step |

> 🔗 **Download**: [ULB Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | [PaySim Mobile Money](https://www.kaggle.com/datasets/ealaxi/paysim1)

---

## 📈 Results & Metrics

### 🔹 Machine Learning Pipeline
| Model | F1 | Precision | Recall | ROC-AUC | PR-AUC | MCC |
|-------|----|-----------|--------|---------|--------|-----|
| **PyTorch NN** ⭐ | **0.8791** | **0.9524** | 0.8163 | 0.9572 | **0.8590** | **0.8815** |
| Keras NN | 0.8603 | 0.9506 | 0.7857 | 0.9572 | 0.8590 | 0.8640 |
| MLP (sklearn) | 0.8588 | 0.9620 | 0.7755 | 0.9572 | 0.8590 | 0.8635 |
| Random Forest | 0.8457 | 0.9610 | 0.7551 | 0.9572 | 0.8590 | 0.8517 |
| LightGBM | 0.8457 | 0.9610 | 0.7551 | 0.9438 | 0.8393 | 0.8517 |
| XGBoost | 0.4875 | 0.3346 | 0.8980 | 0.9389 | 0.3006 | 0.5471 |

### 🔹 ARIA Chatbot Investigation Metrics
| Metric | Value |
|--------|-------|
| **Correct Verdicts** | 14 / 16 (**87.5%** accuracy) |
| **False Positives** | 0 / 5 (**0%**) |
| **False Negatives** | 2 / 11 (18.2%) |
| **Avg Turns to Convergence** | 2.1 |
| **Session Duration** | ~178s avg |

---

##  Key Innovations

### 1. Dynamic Context Engineering (5 Blocks)
At every LLM call, the prompt is fully rebuilt from:
1. **Transaction Data** → RF risk score, colored risk level, transaction type signal
2. **Customer History** → Historical deviation % with explicit anomaly flags
3. **Investigation Protocol** → 5-step reasoning constraint (Analyze → Question → Synthesize → Decide → Close)
4. **Account Status** → Real-time `ACTIVE` / `FROZEN` state
5. **Fraud Signals** → Auto-detected balance wipe (`oldbalanceOrg > 0 & newbalanceOrig == 0`), first-transaction flags

### 2. PaySim Structural Insights Hardcoded
- `TRANSFER` transactions carry a **76.8% fraud rate** → injected as a strong prior in Block 1
- **97.6% of PaySim fraud cases** exhibit a complete balance wipe → auto-detected & flagged

### 3. Local LLM Optimization
- **4-bit NF4 quantization** reduces Mistral-7B from 14 GB → ~4 GB VRAM
- Double quantization saves ~330 MB additional memory
- Runs entirely on Kaggle T4 GPU without external APIs

---

## 🚀 Quick Start

```bash
# 1. Clone repository
git clone https://github.com/duaael/CCFD-Fraud-Detection-Chatbot.git
cd CCFD-Fraud-Detection-Chatbot

# 2. Create virtual environment & install dependencies
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Download datasets
#    Place `creditcard.csv` and `PS_20174392768_1499311728.csv` in the `data/` folder

# 4. Launch the notebook
jupyter notebook notebooks/CCFD_ARIA_Chatbot.ipynb
```

## ⚠️ Limitations & Future Work

| Limitation | Mitigation / Next Steps |
|------------|------------------------|
| **LLM Sycophancy** → ARIA can be persuaded by convincing but false analyst narratives | 🔹 Implement RAG to inject similar confirmed fraud cases as factual anchors |
| **7B Parameter Limit** → Struggles with complex multi-hop reasoning | 🔹 Upgrade to Mixtral-8x7B or LLaMA-3-70B for stronger factual grounding |
| **Terminal-Only Interface** → Not analyst-friendly for production | 🔹 Build Gradio/Streamlit web UI with role-based access & dashboard |
| **Keyword-Based Verdict Detection** → Brittle to linguistic variation | 🔹 Replace with semantic intent classifier or regex-fuzzy matching |


## 👤 Author & Credits

**Douae El Yousfi**  
Master Qualité Logiciel | 2025-2026  
🎓 Supervised by **Pr. Naoufal Rtayli**

> *"The main contribution of this project is not a marginal improvement in detection score. It is an end-to-end architecture that transforms fraud detection from a black-box alert system into an explainable, interactive, and measurable investigation process."*

---

🔗 **Live Kaggle Notebook**: [Open in Kaggle](https://www.kaggle.com/code/douaeelyousfi/chatbot)  
