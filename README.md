# 🧠 DecodeLabs — AI Track Portfolio

### Industrial Training | Batch 2026

Three production-grade AI projects, built from the ground up — covering the full reasoning stack from deterministic logic to supervised learning to recommendation engines.

---

## 📁 Projects

| # | Project | What It Builds | Core Tech |
|---|---------|---------------|-----------|
| 1 | [**RuleBot**](./project_1/) | Deterministic AI Chatbot | Dictionary lookup · O(1) `.get()` · IPO pipeline |
| 2 | [**Iris Classifier**](./project_2/) | Supervised ML Pipeline | KNN · StandardScaler · Confusion Matrix · F1 Score |
| 3 | [**Tech Stack Recommender**](./project_3/) | Content-Based Recommendation Engine | TF-IDF · Cosine Similarity · Career Matching |

---

## 🏗️ The Architecture — One Skeleton, Three Systems

```
Project 1: "hello" ──[exact key match]──▶ "Hi there!"
           Intelligence: Deterministic. You write the rules.

Project 2: [5.1, 3.5, 1.4, 0.2] ──[Euclidean distance]──▶ "Iris Setosa"
           Intelligence: Learned. The machine derives the rules from data.

Project 3: ["Python", "ML", "Docker"] ──[TF-IDF + Cosine]──▶ "ML Engineer (72%)"
           Intelligence: Predictive. The system anticipates what you need.
```

Same IPO (Input → Process → Output) pipeline across all three. What changes: input representation, distance metric, output interpretation.

---

## ⚡ Quick Start

```bash
# Project 1 — no dependencies
python project_1/chatbot.py

# Project 2
pip install -r project_2/requirements.txt
python project_2/classifier.py

# Project 3
pip install -r project_3/requirements.txt
python project_3/recommender.py
```

---

## 🛠️ Tech Stack

- **Language:** Python 3.9+
- **ML:** scikit-learn (KNN, TF-IDF, StandardScaler, cosine similarity)
- **Data:** pandas, numpy
- **Visualization:** matplotlib, seaborn
- **Dependencies:** Zero for Project 1. Minimal for Projects 2 & 3.

---

<p align="center">
  <strong>From rules to learning to prediction. The complete AI foundation.</strong><br>
  <em>DecodeLabs Industrial Training · AI Track · Batch 2026</em>
</p>
