# PRD: AI Recommendation Logic — The Tech Stack Recommender
**DecodeLabs Industrial Training — AI Track | Project 3**
**Batch:** 2026 | **Status:** Active | **Priority:** P0 (Definitive domain mastery milestone)

---

## 1. Overview

### 1.1 Summary

Build a content-based recommendation engine that ingests a user's raw skills, transforms them into weighted TF-IDF vectors, computes cosine similarity against a dataset of job roles, and returns a ranked Top-N list of career path recommendations — all without a single labeled training example or user history.

This is the capstone of the DecodeLabs AI foundation track. Project 1 taught you to encode rules. Project 2 taught you to learn from labeled history. Project 3 teaches you to **predict what a user wants** before they can articulate it themselves.

### 1.2 The Paradigm Shift: Passive → Active

The brief frames this as a fundamental change in *algorithmic intent*:

| Mode | What you're doing | Commercial function |
|------|-------------------|---------------------|
| Passive Classification (P1, P2) | Labeling what already exists | Organizing data |
| Active Prediction (P3) | Anticipating what a user needs | Driving retention & revenue |

Recommendation engines — Netflix, Amazon, Spotify, LinkedIn — are the most commercially valuable layer of modern AI. This is the first system you build that *generates direct commercial value*, not just analytical output. The engine doesn't wait to be asked. It positions the right item in front of the right person at the right moment.

### 1.3 The Capstone: Tech Stack Recommender

The specific application you are building: a CLI tool that takes a user's current skills (minimum 3), maps them against a dataset of job roles and their required skills (`raw_skills.csv`), and returns the **Top 3 most aligned career paths** using TF-IDF + Cosine Similarity.

Input: `["Python", "Machine Learning", "Docker"]`
Output:
```
1. ML Engineer          | Match: 0.94
2. Data Scientist       | Match: 0.87
3. DevOps Engineer      | Match: 0.61
```

---

## 2. Problem Statement

Modern digital environments generate paralyzing noise — thousands of job roles, tech paths, tools, courses. A new engineer cannot rationally evaluate all options. The system must do the matching *for them*, objectively, mathematically, without bias.

The deeper engineering problem: human language is qualitative. "Python" and "ML" and "Docker" mean nothing to a distance function. They must be transformed into numerical arrays in a shared mathematical space before any similarity computation can occur. This transformation — and the choice of *how* to measure similarity after it — is the entire engineering problem this project solves.

---

## 3. Goals

### 3.1 Primary Goals

- Accept minimum 3 skill inputs from the user.
- Transform user input and job role dataset into TF-IDF weighted vectors in a shared vocabulary space.
- Compute cosine similarity between the user vector and every job role vector.
- Sort results by descending similarity score.
- Output the Top 3 matches with their similarity scores.
- Handle the vocabulary mismatch problem — shared tag normalization is mandatory.

### 3.2 Non-Goals

- No collaborative filtering — this uses only item attributes, not user behavior history.
- No user accounts or persistent sessions.
- No neural embeddings (Word2Vec, BERT) — TF-IDF only.
- No web interface — CLI is the deliverable.

---

## 4. Architecture

### 4.1 The Full System

```
┌─────────────────────────────────────────────────────────────────────┐
│                  TECH STACK RECOMMENDER PIPELINE                     │
│                                                                       │
│  ┌──────────────────┐                                                 │
│  │  INPUT           │  User provides ≥3 skills as raw strings         │
│  │  (User State)    │  → Explicit profile tags                        │
│  └────────┬─────────┘                                                 │
│           │                                                           │
│           ▼                                                           │
│  ┌──────────────────┐                                                 │
│  │  VECTORIZATION   │  TF-IDF transforms raw_skills.csv + user input  │
│  │  (Shared Space)  │  → Both mapped to identical vocabulary          │
│  └────────┬─────────┘                                                 │
│           │                                                           │
│           ▼                                                           │
│  ┌──────────────────────────────────────────────────────┐            │
│  │  PROCESS — THE 4-STEP RANKING PIPELINE               │            │
│  │                                                       │            │
│  │  Step 1: INGESTION  → User vector constructed         │            │
│  │  Step 2: SCORING    → Cosine sim against all roles    │            │
│  │  Step 3: SORTING    → Descending by score             │            │
│  │  Step 4: FILTERING  → Truncate to Top-N               │            │
│  └────────┬─────────────────────────────────────────────┘            │
│           │                                                           │
│           ▼                                                           │
│  ┌──────────────────┐                                                 │
│  │  OUTPUT          │  Top-N ranked list with similarity scores       │
│  │  (Top-N List)    │  displayed cleanly to the user                  │
│  └──────────────────┘                                                 │
└─────────────────────────────────────────────────────────────────────┘
```

### 4.2 Why Content-Based, Not Collaborative

Two paradigms exist. The brief makes a deliberate choice:

| Dimension | Collaborative Filtering | Content-Based Filtering |
|-----------|------------------------|------------------------|
| Data required | Massive historical interaction matrix (who liked what) | Only item attribute metadata |
| Cold start resilience | Fails completely on new items | New items work immediately (just need tags) |
| Independence | Requires other users' behavior | Works in isolation per user |
| Privacy | Requires cross-user data sharing | Fully self-contained |
| Deployability for this project | Impossible without historical data | Buildable from day one |

Content-based wins here because you have no historical interaction data. You only have `raw_skills.csv` — a dataset of job roles and their skills. That's enough. Item attributes are the engine.

---

## 5. The Math Stack

This project has three layers of mathematics, each building on the previous. You need to understand all three — not just call the library.

### 5.1 Layer 1: Vector Mapping (The Language Bridge)

Machines cannot process qualitative strings. "Python" means nothing arithmetically. The solution: build a **shared vocabulary space** — a master list of every unique skill tag across all job roles and user inputs — and represent every entity as a binary (or weighted) position vector within it.

```
Vocabulary: [Python, Java, SQL, Docker, ML, Cloud, Kubernetes, Git]
              [  0,    1,   2,     3,   4,     5,          6,   7]

User input: ["Python", "ML", "Docker"]
User vector: [1, 0, 0, 1, 1, 0, 0, 0]

DevOps role: ["Docker", "Kubernetes", "Cloud", "Git"]
Role vector:  [0, 0, 0, 1, 0, 1, 1, 1]
```

**Critical constraint from the brief:** Item features and user features must use **identical vocabulary** — not close vocabulary, not synonyms, identical strings. "Web Design" and "Frontend Development" are the same concept but different keys. The similarity math cannot bridge that gap. Your preprocessing must enforce a canonical tag set.

### 5.2 Layer 2: TF-IDF Weighting (Beyond 1s and 0s)

Binary vectors are naive. They treat "software" (appears in every role) the same as "Kubernetes" (appears in 2% of roles). A match on "software" is noise. A match on "Kubernetes" is signal. TF-IDF quantifies this.

**Term Frequency (TF):**
```
TF(t, d) = (count of term t in document d) / (total terms in document d)
```
Rewards terms that are central to a specific item.

**Inverse Document Frequency (IDF):**
```
IDF(t) = log( Total Documents / Documents containing term t )
```
Penalizes terms that appear across many documents. The logarithm provides a dampening effect — the penalty scales gradually, not linearly, keeping values comparable.

**TF-IDF score:**
```
TF-IDF(t, d) = TF(t, d) × IDF(t)
```

In practice, using scikit-learn's `TfidfVectorizer`:
- A tag like "Python" that appears in 80% of job roles → low IDF → low weight
- A tag like "Quantum Computing" that appears in 1 role → high IDF → high weight

The result: your similarity engine is pulled toward *distinctive* matches, not generic overlap.

### 5.3 Layer 3: Cosine Similarity (Why Not Euclidean)

Euclidean distance measures the straight-line geometric distance between two vectors. It is sensitive to **magnitude**. A job role with 20 skill tags will have a large magnitude vector. A role with 3 tags will have a small one. Two vectors pointing in identical directions (same skill orientation) will have a high Euclidean distance if one is long and one is short — completely misleading.

Cosine similarity measures the **angle** between two vectors, not the distance. Magnitude is divided out entirely:

```
cos(θ) = (A · B) / (||A|| × ||B||)
```

Where `A · B` is the dot product and `||A||`, `||B||` are the vector magnitudes (L2 norms).

**Score interpretation:**

| Score | Meaning |
|-------|---------|
| 1.0 | Perfect alignment — identical interest orientation |
| 0.5-0.9 | Strong to moderate match |
| 0.1-0.4 | Weak match |
| 0.0 | Orthogonal — no shared characteristics |
| -1.0 | Opposite orientation (can't occur with TF-IDF since values are non-negative) |

Because TF-IDF produces non-negative values, the cosine score sits naturally in [0, 1] — making it interpretable as a percentage match. Clean, intuitive, production-grade.

---

## 6. Dataset Specification

### 6.1 raw_skills.csv — The Item Catalog

This file is the "item database" of your recommendation engine. Each row is a job role; each role has an associated set of skill tags.

**Minimum required schema:**

```csv
role,skills
Data Scientist,"Python,SQL,Machine Learning,Statistics,Data Analysis,Pandas,NumPy"
ML Engineer,"Python,Machine Learning,TensorFlow,PyTorch,Deep Learning,MLOps,Docker"
DevOps Engineer,"Docker,Kubernetes,AWS,CI/CD,Linux,Git,Terraform,Ansible"
Backend Developer,"Python,Java,SQL,APIs,REST,Docker,Microservices,Git"
Cloud Architect,"AWS,Azure,GCP,Kubernetes,Terraform,Cloud,Networking,Security"
Data Engineer,"Python,SQL,Spark,Kafka,ETL,Data Pipelines,Airflow,AWS"
Frontend Developer,"JavaScript,React,CSS,HTML,TypeScript,Node.js,UI/UX,APIs"
Cybersecurity Analyst,"Network Security,Penetration Testing,Linux,Python,Firewalls,SIEM,Compliance"
AI Research Scientist,"Python,Machine Learning,Deep Learning,Research,Statistics,Papers,PyTorch"
Full Stack Developer,"Python,JavaScript,React,SQL,APIs,Docker,AWS,Git"
```

**Construction rules:**
- A minimum of 8 job roles — more is better for meaningful ranking spread.
- Skills must be comma-separated within the `skills` column.
- All skill strings must be normalized to the exact same casing convention. Choose one — `Title Case` or `lowercase` — and enforce it everywhere, in both the CSV and in user input preprocessing.
- You may construct this CSV manually or programmatically — either is valid.

### 6.2 Vocabulary Normalization

Before vectorization, normalize all input:
```python
def normalize(skill: str) -> str:
    return skill.strip().lower().replace('-', ' ')
```

Apply to both CSV skills and user inputs before any vectorization. This ensures "Machine Learning", "machine learning", and "machine-learning" all map to the same token.

---

## 7. The 4-Step Ranking Pipeline (Detailed)

### Step 1: Ingestion — Capture User State

```python
def get_user_skills(min_skills: int = 3) -> list[str]:
    print(f"\nEnter at least {min_skills} skills (one per line). Empty line to finish.")
    skills = []
    while True:
        skill = input(f"  Skill {len(skills)+1}: ").strip()
        if not skill:
            if len(skills) >= min_skills:
                break
            print(f"  [!] Minimum {min_skills} skills required.")
        else:
            skills.append(normalize(skill))
    return skills
```

The user profile is the union of these inputs expressed as a single pseudo-document: `"python machine learning docker"`.

### Step 2: Scoring — TF-IDF + Cosine Similarity

The `TfidfVectorizer` is fit on the entire corpus (all job role skill strings combined with the user input string). This ensures a shared vocabulary. Then cosine similarity is computed pairwise.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Each role's skills become one string
role_docs = df['skills'].apply(lambda s: ' '.join([normalize(x) for x in s.split(',')]))
user_doc  = ' '.join(user_skills)

# Combine into a single corpus — user profile is appended last
corpus = list(role_docs) + [user_doc]

# Fit TF-IDF on the combined corpus
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(corpus)

# User vector is the last row; role vectors are all preceding rows
user_vector  = tfidf_matrix[-1]
role_vectors = tfidf_matrix[:-1]

# Score every role against user
scores = cosine_similarity(user_vector, role_vectors).flatten()
```

### Step 3: Sorting — Descending by Score

```python
sorted_indices = scores.argsort()[::-1]   # descending
```

### Step 4: Filtering — Top-N Output

```python
TOP_N = 3
top_roles    = df['role'].iloc[sorted_indices[:TOP_N]].values
top_scores   = scores[sorted_indices[:TOP_N]]
```

---

## 8. Functional Requirements

### 8.1 Core Requirements (badge)

| ID | Requirement | Detail |
|----|-------------|--------|
| FR-01 | Accept ≥3 user skills via CLI | Loop until minimum met |
| FR-02 | Load `raw_skills.csv` | ≥8 job roles with skill tags |
| FR-03 | Normalize all skill strings | Consistent casing, strip whitespace |
| FR-04 | Shared vocabulary space | User + items vectorized together |
| FR-05 | TF-IDF vectorization | `TfidfVectorizer` on combined corpus |
| FR-06 | Cosine similarity scoring | `cosine_similarity` for all roles |
| FR-07 | Descending sort by score | Highest match ranked #1 |
| FR-08 | Top-3 output displayed | With role name AND score value |
| FR-09 | Scores displayed as percentages or 0-1 decimal | Human-readable format |
| FR-10 | No crashes on unknown skills | Skills not in vocabulary → graceful zero contribution |

### 8.2 Extended Requirements (portfolio quality)

| ID | Requirement | Detail |
|----|-------------|--------|
| FR-11 | Show all scores, not just top 3 | Full ranked list option |
| FR-12 | Display skills driving the match | Show overlapping tags between user + role |
| FR-13 | Cold start bypass | Minimum skill validation prevents zero vector |
| FR-14 | Trending fallback | If user input produces all-zero scores, suggest highest-skill-count roles |
| FR-15 | Re-run loop | After results, ask if user wants to try different skills |

---

## 9. Full Implementation Blueprint

```python
# recommender.py
# Project 3: AI Recommendation Logic — Tech Stack Recommender
# DecodeLabs Industrial Training | Batch 2026

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────

DATASET_PATH = 'raw_skills.csv'
TOP_N        = 3
MIN_INPUTS   = 3


# ─────────────────────────────────────────────
# UTILS
# ─────────────────────────────────────────────

def normalize(skill: str) -> str:
    """Enforce canonical vocabulary: lowercase, stripped, hyphens removed."""
    return skill.strip().lower().replace('-', ' ')


def skills_str(skills_csv: str) -> str:
    """Convert comma-separated skill string to normalized space-separated doc."""
    return ' '.join([normalize(s) for s in skills_csv.split(',')])


# ─────────────────────────────────────────────
# PHASE 1: INPUT — Ingestion
# ─────────────────────────────────────────────

def ingest_user_skills() -> list[str]:
    """
    Capture minimum MIN_INPUTS skills from user.
    Returns list of normalized skill strings.
    """
    print("\n" + "─" * 50)
    print("  TECH STACK RECOMMENDER v1.0")
    print("  Powered by TF-IDF + Cosine Similarity")
    print("─" * 50)
    print(f"\n  Enter your skills (minimum {MIN_INPUTS}).")
    print("  Press Enter on an empty line when done.\n")

    skills = []
    while True:
        raw = input(f"  Skill {len(skills) + 1}: ").strip()
        if not raw:
            if len(skills) >= MIN_INPUTS:
                break
            print(f"  [!] Need at least {MIN_INPUTS} skills. Keep going.\n")
        else:
            normalized = normalize(raw)
            skills.append(normalized)
            print(f"      → Logged: '{normalized}'")

    print(f"\n  Profile locked: {skills}")
    return skills


# ─────────────────────────────────────────────
# PHASE 1: INPUT — Load Dataset
# ─────────────────────────────────────────────

def load_dataset(path: str) -> pd.DataFrame:
    """Load job roles from CSV. Validate schema."""
    df = pd.read_csv(path)
    assert 'role' in df.columns and 'skills' in df.columns, \
        "CSV must have 'role' and 'skills' columns."
    print(f"\n  Dataset loaded: {len(df)} job roles")
    return df


# ─────────────────────────────────────────────
# PHASE 2: PROCESS — Vectorize + Score
# ─────────────────────────────────────────────

def vectorize(df: pd.DataFrame, user_skills: list[str]) -> tuple:
    """
    Build TF-IDF matrix over shared vocabulary.
    User profile + all job roles vectorized together.
    Returns: (tfidf_matrix, vectorizer, user_vector, role_vectors)
    """
    # Convert role skills to normalized documents
    role_docs = df['skills'].apply(skills_str).tolist()
    user_doc  = ' '.join(user_skills)

    # Combine — user is appended LAST
    corpus = role_docs + [user_doc]

    # Fit TF-IDF on the full corpus (shared vocabulary)
    vectorizer   = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)

    user_vector  = tfidf_matrix[-1]          # last row = user
    role_vectors = tfidf_matrix[:-1]         # all preceding = job roles

    return tfidf_matrix, vectorizer, user_vector, role_vectors


def score_roles(user_vector, role_vectors) -> np.ndarray:
    """
    Step 2: Compute cosine similarity between user vector and all role vectors.
    Returns 1D array of scores, one per role.
    """
    return cosine_similarity(user_vector, role_vectors).flatten()


# ─────────────────────────────────────────────
# PHASE 3: OUTPUT — Sort + Filter + Display
# ─────────────────────────────────────────────

def get_top_n(df: pd.DataFrame, scores: np.ndarray, n: int = TOP_N) -> list[dict]:
    """
    Step 3 & 4: Sort descending, filter to Top-N.
    Returns list of {rank, role, score} dicts.
    """
    sorted_idx = scores.argsort()[::-1]
    results = []
    for rank, idx in enumerate(sorted_idx[:n], start=1):
        results.append({
            'rank':  rank,
            'role':  df['role'].iloc[idx],
            'score': scores[idx],
        })
    return results


def get_overlap(user_skills: list[str], role_skills_csv: str) -> list[str]:
    """Return the intersection of user skills and role skills for display."""
    role_set = {normalize(s) for s in role_skills_csv.split(',')}
    return [s for s in user_skills if s in role_set]


def display_results(results: list[dict], df: pd.DataFrame, user_skills: list[str]):
    """Render the Top-N recommendation list with match explanation."""
    print("\n" + "═" * 50)
    print("  YOUR TOP CAREER PATH MATCHES")
    print("═" * 50)

    for r in results:
        role_row = df[df['role'] == r['role']].iloc[0]
        overlap  = get_overlap(user_skills, role_row['skills'])
        pct      = r['score'] * 100

        print(f"\n  #{r['rank']}  {r['role']}")
        print(f"      Match Score: {r['score']:.4f} ({pct:.1f}%)")
        if overlap:
            print(f"      Matched on:  {', '.join(overlap)}")
        else:
            print(f"      Matched on:  (no exact tag matches — vector angle still relevant)")

    print("\n" + "─" * 50)

    # Cold start warning
    if all(r['score'] == 0.0 for r in results):
        print("  [COLD START DETECTED] None of your skills matched our vocabulary.")
        print("  Showing globally popular roles as fallback:\n")
        fallback = df.nlargest(3, df['skills'].apply(lambda s: len(s.split(','))))
        for i, (_, row) in enumerate(fallback.iterrows(), 1):
            print(f"  #{i} {row['role']} (trending)")


# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────

def main():
    df = load_dataset(DATASET_PATH)

    while True:
        # Step 1: Ingestion
        user_skills = ingest_user_skills()

        # Step 2: Scoring
        _, _, user_vector, role_vectors = vectorize(df, user_skills)
        scores = score_roles(user_vector, role_vectors)

        # Steps 3 & 4: Sorting + Filtering
        results = get_top_n(df, scores, n=TOP_N)

        # Output
        display_results(results, df, user_skills)

        # Re-run option
        again = input("\n  Try different skills? (y/n): ").strip().lower()
        if again != 'y':
            print("\n  Session complete. Build something with what you know.\n")
            break


if __name__ == '__main__':
    main()
```

---

## 10. Critical Pitfalls

### Pitfall 1: Fitting Vectorizer on Roles Only (Vocabulary Mismatch)

```python
# WRONG — user skills that aren't in role docs won't exist in vocabulary
vectorizer.fit(role_docs)
user_vec = vectorizer.transform([user_doc])   # unknown tokens → silently ignored

# CORRECT — fit on the full corpus so user tokens enter the shared space
vectorizer.fit(role_docs + [user_doc])
```

### Pitfall 2: Inconsistent Normalization

```python
# SILENT FAILURE — these are different tokens to TF-IDF
role_skills  = "Machine Learning"   # Title Case
user_skill   = "machine learning"   # lowercase
# Result: cosine = 0.0 despite semantic match

# FIX — normalize everything before vectorization
normalize("Machine Learning") == normalize("machine learning") == "machine learning"
```

### Pitfall 3: Using Euclidean Distance Instead of Cosine

```python
# WRONG for text vectors — magnitude-sensitive, misleading
from sklearn.metrics.pairwise import euclidean_distances
scores = euclidean_distances(user_vector, role_vectors)

# CORRECT — angle-based, magnitude-invariant
from sklearn.metrics.pairwise import cosine_similarity
scores = cosine_similarity(user_vector, role_vectors).flatten()
```

### Pitfall 4: Forgetting to Flatten the Similarity Output

```python
# cosine_similarity returns a 2D matrix (1 x n_roles)
scores = cosine_similarity(user_vector, role_vectors)
# scores.shape → (1, 10) — can't argsort directly

scores = cosine_similarity(user_vector, role_vectors).flatten()
# scores.shape → (10,) — correct
```

### Pitfall 5: Sorting Ascending Instead of Descending

```python
# WRONG — returns worst matches first
top_indices = scores.argsort()[:TOP_N]

# CORRECT — reverse for descending
top_indices = scores.argsort()[::-1][:TOP_N]
```

---

## 11. The Cold Start Problem

### What It Is

A zero-vector user profile destroys all cosine similarity computations. Any item vector multiplied by a zero vector produces zero for every role — the engine is blind.

Two variants:
- **User Cold Start:** User enters skills not in the dataset vocabulary → all tokens get IDF weight of zero → all similarity scores = 0.0
- **Item Cold Start:** A new job role added without tags → no vector representation → invisible to the engine

### Mitigation Strategies

Content-based filtering is inherently immune to Item Cold Start (new items just need tags, no interaction history required). For User Cold Start:

| Strategy | Implementation |
|----------|----------------|
| Minimum input enforcement | Require ≥3 skills before running; prevents sparse profiles |
| Vocabulary validation | Warn user if an input skill has zero vocabulary hits; suggest corrections |
| Trending fallback | If all scores = 0.0, surface the most skill-rich roles as popularity-based fallback |
| Onboarding survey | Present a curated tag list for the user to select from, guaranteeing vocabulary alignment |

The brief is explicit: enforcing `MIN_INPUTS = 3` is the first and simplest cold start bypass. A 3-skill profile has enough vector density that at least some similarity signal will exist, assuming normalized vocabulary.

---

## 12. File Structure

```
project_3/
├── recommender.py     # Main application
├── raw_skills.csv     # Job role dataset (≥8 roles, ≥5 skills each)
├── requirements.txt   # Dependencies
└── README.md          # Setup, run instructions, sample output
```

```
# requirements.txt
scikit-learn>=1.3.0
pandas>=2.0.0
numpy>=1.24.0
```

---

## 13. Acceptance Criteria

| # | Test Case | Expected Result |
|---|-----------|-----------------|
| 1 | User enters 2 skills, presses Enter | System rejects, prompts for more |
| 2 | User enters exactly 3 skills | System proceeds to compute |
| 3 | User skill "Python" matches role skills "Python" | Non-zero cosine score for that role |
| 4 | User skill "machine learning" vs role "Machine Learning" | Same score as exact match after normalization |
| 5 | Scores displayed in descending order | Rank #1 has highest score |
| 6 | Exactly Top 3 results displayed | Not 2, not 4 |
| 7 | Each result shows role name + score | No results without both fields |
| 8 | User enters all-unknown skills | Cold start gracefully handled, no crash |
| 9 | `python recommender.py` runs clean | No import errors, no runtime crashes |
| 10 | Dataset has ≥8 roles | Ranking has meaningful spread |

---

## 14. The Conceptual Lineage — Across All Three Projects

By this point in the track, you've built the entire AI reasoning stack from the ground up:

```
Project 1: Dictionary lookup
  "hello" ──[key match]──▶ "Hi there!"
  Mechanism: Exact key-value resolution

Project 2: KNN Classification
  [5.1, 3.5, 1.4, 0.2] ──[Euclidean distance]──▶ "Iris Setosa"
  Mechanism: Distance in metric feature space

Project 3: Content-Based Recommendation
  ["Python", "ML", "Docker"] ──[TF-IDF + Cosine]──▶ "ML Engineer (94%)"
  Mechanism: Angular alignment in high-dimensional TF-IDF space
```

Each project has been the same IPO skeleton. What changed is the input representation, the distance metric, and the output interpretation. This is not a coincidence — it's the architecture of virtually every AI system that exists.

The next natural step (beyond this track) is **neural collaborative filtering** — where instead of handcrafted TF-IDF vectors, a neural network learns the optimal embedding space directly from interaction data. But the cosine similarity in embedding space is identical. You already understand the geometry.

---

## 15. Stretch Goals (Portfolio Differentiation)

**Level 1 — Explanation Layer**
For each recommended role, display which specific skills drove the match. Show the TF-IDF weight of each overlapping skill. This makes the recommendation *explainable* — a critical requirement in production AI.

**Level 2 — Skill Gap Analysis**
For the #1 recommended role, show which required skills the user is *missing*. Output: `"To fully qualify as ML Engineer, consider adding: TensorFlow, MLOps, PyTorch"`. This turns a recommendation into a roadmap.

**Level 3 — Score Distribution**
Print all role scores, not just top 3. Visualize the score distribution with a simple ASCII bar chart. This lets the user understand how strong their top match is relative to everything else.

**Level 4 — Dataset Expansion**
Build `raw_skills.csv` with 20+ roles covering the full tech landscape — AI/ML, security, DevOps, frontend, backend, cloud, embedded systems, data engineering. A richer catalog produces better recommendation resolution and is a stronger portfolio artifact.

**Level 5 — Item-to-Item Similarity**
Given a job role the user already likes, find the 3 most similar other roles. Same cosine similarity — but now comparing role vectors to role vectors, not user vectors to role vectors. This is the "more like this" feature on every streaming platform.

---

## 16. Submission Checklist

- [ ] `recommender.py` runs with `python recommender.py`
- [ ] `raw_skills.csv` present with ≥8 job roles
- [ ] Minimum 3 skills enforced at input
- [ ] All strings normalized before vectorization
- [ ] `TfidfVectorizer` used (not binary vectors)
- [ ] `cosine_similarity` used (not Euclidean)
- [ ] User vector and role vectors share the same vocabulary space
- [ ] Results sorted descending by score
- [ ] Top 3 displayed with role name and numerical score
- [ ] Cold start scenario handled without crash
- [ ] `README.md` with setup and sample output
- [ ] Submitted to DecodeLabs for quality verification
