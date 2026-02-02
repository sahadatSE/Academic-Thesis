# 🛡️ AI-Shield  
### A Hybrid SBERT and LLM-Inspired Feature Framework for Detecting AI-Paraphrased Plagiarism

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![ML](https://img.shields.io/badge/Machine%20Learning-NLP-green)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)
![License](https://img.shields.io/badge/License-Academic-lightgrey)

---

## 📌 Overview

**AI-Shield** is a lightweight and interpretable framework for detecting **AI-paraphrased plagiarism** in text.  
Unlike traditional plagiarism detectors that rely on lexical overlap, AI-Shield combines:

- **Semantic similarity** using Sentence-BERT (SBERT)
- **LLM-inspired linguistic and structural signals**
- **Hybrid machine learning classifiers**

The framework is designed to detect plagiarism where **meaning is preserved but wording is significantly altered**, a common behavior of modern generative AI systems.

---

## ✨ Key Contributions

- 🔹 Hybrid SBERT + linguistic feature framework  
- 🔹 Effective detection of AI-paraphrased plagiarism  
- 🔹 Interpretable features with importance analysis  
- 🔹 Robust evaluation using stratified cross-validation  
- 🔹 Lightweight (no LLM calls at inference time)

---

## 🧠 Methodology at a Glance


### Feature Categories
- **Semantic Features**  
  - SBERT cosine similarity

- **LLM-Inspired Linguistic Features**  
  - Token length ratio  
  - Lexical overlap (Jaccard similarity)  
  - Character-level similarity  
  - Lexical diversity shifts  
  - Punctuation & digit changes  

---

## 📂 Project Structure


---

## 📊 Experimental Results (Summary)

| Model | Accuracy | F1 | ROC-AUC |
|-----|---------|----|--------|
| SBERT Baseline | ~0.63 | ~0.70 | ~0.76 |
| Hybrid (LogReg) | ~0.83 | ~0.82 | ~0.90 |
| **Hybrid (Random Forest, 5-fold CV)** | **~0.87** | **~0.86** | **~0.93** |

> Results are reported as **mean ± standard deviation** using stratified 5-fold cross-validation.

---

## ⚙️ Setup Instructions

### 1️⃣ Create Virtual Environment
```bash
python -m venv .venv
.venv\Scripts\activate     # Windows

---

## ✅ What this README does well
- Clean visual hierarchy  
- Easy-to-follow commands  
- Matches your actual pipeline  
- Reviewer-friendly tone  
- GitHub-ready design  

If you want next, I can:
- **polish it for GitHub stars** (badges, gifs, diagrams)
- **align it with Springer supplementary material**
- **shorten it for anonymous submission**
- **add a reproducibility checklist section**

Just tell me 👍
