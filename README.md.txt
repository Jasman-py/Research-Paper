# Multilingual Sentiment and Language Classification

This repository contains experiments on **sentiment analysis** and **language identification** across five languages:  
**English, Hindi, Punjabi, Hinglish, and Punglish.**

We benchmark three modeling approaches under multiple dataset regimes:

- **Model 1:** TF–IDF + Logistic Regression  
- **Model 2:** LSTM (with learned embeddings)  
- **Model 3:** Distil-mBERT (transformer fine-tuning)

---

## 🚀 Overview

- **Tasks:**
  - Sentiment classification → {negative, neutral, positive}  
  - Language identification → {english, hindi, hinglish, punglish, punjabi}  

- **Cases:**
  1. Synthetic training → Synthetic evaluation  
  2. Synthetic training → Real evaluation  
  3. Synthetic + 100 real samples → Real evaluation  

- **Key Findings:**
  - Logistic Regression excels on synthetic data but fails under real-world shift.  
  - LSTM struggles with small, noisy data and heavy code-switching.  
  - Distil-mBERT generalizes better to real data but still requires domain adaptation.  

---

## 📊 Results (Final Eval Accuracy)

| Model              | Case 1 (Syn→Syn) | Case 2 (Syn→Real) | Case 3 (Syn+Real→Real) |
|--------------------|-----------------|------------------|-----------------------|
| TF–IDF + LR (Sentiment) | **1.00** | 0.55 | 0.55 |
| LSTM (Sentiment)        | 0.68 | 0.19 | 0.16 |
| Distil-mBERT (Sentiment)| **1.00** | 0.49 | 0.48 |
| TF–IDF + LR (Language)  | 0.96 | 0.64 | 0.64 |
| LSTM (Language)         | 0.46 | 0.27 | 0.36 |
| Distil-mBERT (Language) | 0.96 | 0.61 | 0.63 |

---




