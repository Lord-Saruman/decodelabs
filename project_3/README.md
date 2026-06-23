# 🎯 Tech Stack Recommender — Content-Based AI Recommendation Engine

### The Math Behind Netflix, Spotify, and LinkedIn — Built From Scratch.

> **DecodeLabs Industrial Training** · AI Track · Batch 2026 · Project 3 (Capstone)

---

## 🧠 What This Actually Is

This is the most commercially valuable layer of modern AI. Recommendation engines drive **35% of Amazon's revenue**, **80% of Netflix watch time**, and **50% of YouTube views**. They don't wait to be asked. They position the right item in front of the right person at the right moment.

This project builds that engine from the ground up. You input your skills. The system maps them into a high-dimensional mathematical space, measures angular alignment against 29 job roles, and surfaces the career paths that fit you best — ranked, scored, and explained.

No user history. No collaborative data. No neural networks. Just **TF-IDF + Cosine Similarity** — the same foundational math that powers every recommendation system at scale.

---

## ⚡ Quick Start

```bash
pip install -r requirements.txt
python recommender.py
```

> **Requirements:** Python 3.9+ · scikit-learn · pandas · numpy

---

## 🏗️ Architecture — The 4-Step Ranking Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                TECH STACK RECOMMENDER PIPELINE                       │
│                                                                       │
│  User: ["Python", "Machine Learning", "Docker"]                      │
│     │                                                                 │
│     ▼                                                                 │
│  ┌────────────────┐                                                   │
│  │ STEP 1: INGEST │  Capture ≥3 skills · Normalize to canonical form │
│  └───────┬────────┘                                                   │
│          ▼                                                            │
│  ┌────────────────┐                                                   │
│  │ STEP 2: SCORE  │  TF-IDF vectorize → Cosine similarity vs all    │
│  └───────┬────────┘                                                   │
│          ▼                                                            │
│  ┌────────────────┐                                                   │
│  │ STEP 3: SORT   │  Descending by similarity score                  │
│  └───────┬────────┘                                                   │
│          ▼                                                            │
│  ┌────────────────┐                                                   │
│  │ STEP 4: OUTPUT │  Top-3 matches + explanations + skill gaps       │
│  └────────────────┘                                                   │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🔢 The Math Stack — 3 Layers

### Layer 1: Vector Mapping
Machines can't process "Python" or "Docker" as strings. Every skill is mapped to a position in a **shared vocabulary space** — a mathematical arena where both the user and every job role exist as numerical vectors.

### Layer 2: TF-IDF Weighting
Not all skills are created equal. "Python" appears in 80% of roles — matching on it is noise. "Quantum Computing" appears in 1 role — matching on it is **signal**. TF-IDF amplifies rare, distinctive skills and dampens common ones.

```
TF-IDF(t, d) = Term Frequency(t, d) × log(Total Docs / Docs containing t)
```

### Layer 3: Cosine Similarity
Euclidean distance is magnitude-sensitive — a role with 10 skills looks "far" from a user with 3, even if they point in the exact same direction. Cosine measures the **angle**, not the length:

```
cos(θ) = (A · B) / (||A|| × ||B||)
```

| Score | Meaning |
|-------|---------|
| **0.8 – 1.0** | Strong match — aligned skill DNA |
| **0.4 – 0.7** | Moderate — meaningful overlap |
| **0.1 – 0.3** | Weak — tangential connection |
| **0.0** | Orthogonal — zero shared signal |

---

## 📊 The Dataset — 29 Curated Roles

`raw_skills.csv` covers the full modern tech landscape. Each role has 5–10 carefully selected skill tags designed for meaningful cosine similarity spread:

| Domain | Roles |
|--------|-------|
| 🤖 **AI/ML** | Data Scientist · ML Engineer · AI Research Scientist · NLP Engineer · Computer Vision Engineer |
| 📊 **Data** | Data Engineer · Data Analyst · Business Intelligence Analyst |
| ⚙️ **Backend** | Backend Developer · Full Stack Developer · API Developer |
| 🎨 **Frontend** | Frontend Developer · UI/UX Designer |
| ☁️ **DevOps/Cloud** | DevOps Engineer · Cloud Architect · Site Reliability Engineer · Platform Engineer |
| 🔒 **Security** | Cybersecurity Analyst · Penetration Tester · Security Engineer |
| 📱 **Mobile** | Mobile Developer |
| 🔧 **Systems** | Embedded Systems Engineer · Systems Architect |
| 📋 **Management** | Technical Product Manager · Engineering Manager |
| 🌐 **Emerging** | Blockchain Developer · Game Developer · Robotics Engineer · Quantum Computing Researcher |

---

## 🛡️ Pitfalls We Avoid

| # | Pitfall | Consequence | Our Fix |
|---|---------|------------|---------|
| 1 | **Fit vectorizer on roles only** | User-exclusive tokens silently dropped | Fit on combined corpus (roles + user) |
| 2 | **Inconsistent casing** | "Machine Learning" ≠ "machine learning" → cosine = 0 | `normalize()` on every string before vectorization |
| 3 | **Euclidean instead of Cosine** | Magnitude bias — long vectors win unfairly | `cosine_similarity` — angle-based, magnitude-invariant |
| 4 | **Forgot to flatten** | 2D matrix can't be sorted directly | `.flatten()` on cosine output |
| 5 | **Ascending sort** | Worst matches displayed first | `argsort()[::-1]` for descending |
| 6 | **Cold start crash** | All-zero scores → division error | Trending fallback with graceful messaging |

---

## 🚀 Features — The Full Stack

### ✅ Core Engine (FR-01 → FR-10)
- CLI skill ingestion with ≥3 minimum enforcement
- Load + validate `raw_skills.csv` (29 roles)
- `normalize()` on all strings — canonical vocabulary
- Shared vocabulary space (user + items vectorized together)
- `TfidfVectorizer` → `cosine_similarity`
- Top-3 ranked output with scores (decimal + percentage)
- Graceful handling of unknown skills (no crash)

### ✅ Extended Features (FR-11 → FR-15)
- Full ranked list of all 29 roles
- Overlapping skills shown per match
- Cold start bypass via minimum skill validation
- Trending fallback on zero-score scenarios
- Re-run loop — try different skills without restarting

### 🔥 Stretch Goals — All 5 Implemented

| Level | Feature | What It Does |
|-------|---------|-------------|
| **L1** | Explanation Layer | Shows TF-IDF weights of each overlapping skill — makes the recommendation **explainable** |
| **L2** | Skill Gap Analysis | "To fully qualify as ML Engineer, consider learning: TensorFlow, MLOps, PyTorch" — turns recommendations into **roadmaps** |
| **L3** | Score Distribution | ASCII bar chart of all 29 role scores — see how strong your top match is relative to everything |
| **L4** | Dataset Expansion | 29 roles across AI/ML, data, backend, frontend, DevOps, cloud, security, mobile, embedded, management, blockchain, game dev, robotics, quantum |
| **L5** | Item-to-Item Similarity | "More like this" — pick any role and find the 3 most similar alternatives. Same cosine math, role-to-role instead of user-to-role |

---

## 🖥️ Sample Session

```
───────────────────────────────────────────────────────
  TECH STACK RECOMMENDER v1.0
  Powered by TF-IDF + Cosine Similarity
  DecodeLabs AI Track | Batch 2026
───────────────────────────────────────────────────────

  Dataset loaded: 29 job roles from raw_skills.csv

  Skill 1: Python
       → Logged: 'python'
  Skill 2: Machine Learning
       → Logged: 'machine learning'
  Skill 3: Docker
       → Logged: 'docker'

═══════════════════════════════════════════════════════
  YOUR TOP CAREER PATH MATCHES
═══════════════════════════════════════════════════════

  #1  ML Engineer
      Match Score: 0.7234 (72.3%)
      Matched on:  python, machine learning, docker
      TF-IDF Weights:
        docker                user=0.577  role=0.289
        machine               user=0.408  role=0.204
        learning              user=0.408  role=0.204

      ⚡ Skill Gap (to fully qualify):
         Consider learning: TensorFlow, PyTorch, Deep Learning, MLOps, Kubernetes

  #2  Data Scientist
      Match Score: 0.5891 (58.9%)
      Matched on:  python, machine learning

  #3  AI Research Scientist
      Match Score: 0.5534 (55.3%)
      Matched on:  python, machine learning

═══════════════════════════════════════════════════════
  FULL SCORE DISTRIBUTION
═══════════════════════════════════════════════════════

   1. ML Engineer                    ████████████████████████████████████████  0.7234 ◄
   2. Data Scientist                 ████████████████████████████████          0.5891 ◄
   3. AI Research Scientist          ██████████████████████████████            0.5534 ◄
   4. Robotics Engineer              █████████████████████                     0.3812
   5. Data Engineer                  ████████████████████                      0.3654
   ...
  29. Blockchain Developer                                                     0.0000
```

---

## 🔗 The Complete AI Reasoning Stack

By Project 3, you've built the full conceptual ladder:

```
Project 1: "hello" ──[exact key match]──▶ "Hi there!"
           Mechanism: String equality in a dictionary
           Intelligence type: Deterministic. Zero ambiguity.

Project 2: [5.1, 3.5, 1.4, 0.2] ──[Euclidean distance]──▶ "Setosa"
           Mechanism: Proximity in metric feature space
           Intelligence type: Learned from labeled history.

Project 3: ["Python", "ML", "Docker"] ──[TF-IDF + Cosine]──▶ "ML Engineer (72%)"
           Mechanism: Angular alignment in high-dimensional TF-IDF space
           Intelligence type: Predicts what you need before you articulate it.
```

Same IPO skeleton across all three. What changed: input representation, distance metric, output interpretation. This isn't a coincidence — it's the architecture of virtually every AI system that exists.

**The next step?** Neural collaborative filtering — where instead of handcrafted TF-IDF vectors, a neural network learns the optimal embedding space directly from interaction data. But the cosine similarity in embedding space is identical. You already understand the geometry.

---

<p align="center">
  <strong>From skills to career paths. Mathematically. Instantly.</strong><br>
  <em>DecodeLabs AI Track · Batch 2026 · Capstone Project</em>
</p>
