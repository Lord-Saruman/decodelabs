# recommender.py
# Project 3: AI Recommendation Logic — Tech Stack Recommender
# DecodeLabs Industrial Training | AI Track | Batch 2026
#
# Pipeline: User Skills → TF-IDF → Cosine Similarity → Top-N Ranked Matches
# Method:   Content-Based Filtering (no user history required)
# Math:     TF-IDF weighting + Cosine similarity in shared vocabulary space

import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ──────────────────────────────────────────────
#  Constants
# ──────────────────────────────────────────────

DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'raw_skills.csv')
TOP_N = 3
MIN_INPUTS = 3
BAR_WIDTH = 40  # Max width of ASCII bar chart bars


# ──────────────────────────────────────────────
#  Utility: Normalization (FR-03)
# ──────────────────────────────────────────────

def normalize(skill: str) -> str:
    """Enforce canonical vocabulary: lowercase, stripped, hyphens → spaces.

    Ensures 'Machine Learning', 'machine learning', 'machine-learning'
    all resolve to 'machine learning'. Without this, TF-IDF treats them
    as different tokens and cosine similarity breaks silently.
    """
    return skill.strip().lower().replace('-', ' ')


def skills_to_doc(skills_csv: str) -> str:
    """Convert comma-separated skill string to a normalized space-separated document.

    Each role's skills become one 'document' for TF-IDF vectorization.
    """
    return ' '.join([normalize(s) for s in skills_csv.split(',')])


# ──────────────────────────────────────────────
#  PHASE 1 — INPUT: Load Dataset (FR-02)
# ──────────────────────────────────────────────

def load_dataset(path: str) -> pd.DataFrame:
    """Load job roles from CSV and validate schema.

    Args:
        path: Path to raw_skills.csv

    Returns:
        DataFrame with 'role' and 'skills' columns.
    """
    if not os.path.exists(path):
        print(f"  [ERROR] Dataset not found: {path}")
        print("  Make sure raw_skills.csv is in the same directory as recommender.py.")
        raise SystemExit(1)

    df = pd.read_csv(path)

    if 'role' not in df.columns or 'skills' not in df.columns:
        print("  [ERROR] CSV must have 'role' and 'skills' columns.")
        raise SystemExit(1)

    print(f"\n  Dataset loaded: {len(df)} job roles from raw_skills.csv")
    return df


# ──────────────────────────────────────────────
#  PHASE 1 — INPUT: User Skill Ingestion (FR-01, FR-13)
# ──────────────────────────────────────────────

def ingest_user_skills() -> list[str]:
    """Capture minimum MIN_INPUTS skills from the user via CLI.

    Skills are normalized on entry. Empty line finishes input
    (only accepted if minimum threshold is met).

    Returns:
        List of normalized skill strings.
    """
    print(f"\n  Enter your skills (minimum {MIN_INPUTS}).")
    print("  Type one skill per line. Press Enter on an empty line when done.\n")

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
            print(f"       → Logged: '{normalized}'")

    print(f"\n  Profile locked: {skills}")
    return skills


# ──────────────────────────────────────────────
#  PHASE 2 — PROCESS: Vectorize (FR-04, FR-05)
# ──────────────────────────────────────────────

def vectorize(df: pd.DataFrame, user_skills: list[str]):
    """Build TF-IDF matrix over a shared vocabulary space.

    User profile and all job roles are vectorized TOGETHER in one corpus.
    This ensures the vocabulary is shared — user tokens that don't appear
    in any role still get a column (and vice versa).

    Critical: Fitting on roles only would silently drop user-exclusive tokens.

    Args:
        df: DataFrame with 'skills' column
        user_skills: List of normalized user skill strings

    Returns:
        vectorizer: Fitted TfidfVectorizer
        tfidf_matrix: Full TF-IDF matrix (roles + user)
        user_vector: Sparse vector for the user (last row)
        role_vectors: Sparse matrix for all roles (all preceding rows)
    """
    # Convert each role's skills to a normalized document
    role_docs = df['skills'].apply(skills_to_doc).tolist()

    # User profile as a single document
    user_doc = ' '.join(user_skills)

    # Combine — user profile appended LAST
    corpus = role_docs + [user_doc]

    # Fit TF-IDF on the combined corpus (shared vocabulary)
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)

    user_vector = tfidf_matrix[-1]       # Last row = user
    role_vectors = tfidf_matrix[:-1]     # All preceding = job roles

    vocab_size = len(vectorizer.get_feature_names_out())
    print(f"\n  Vectorized: {len(role_docs)} roles + 1 user profile")
    print(f"  Vocabulary size: {vocab_size} unique terms")

    return vectorizer, tfidf_matrix, user_vector, role_vectors


# ──────────────────────────────────────────────
#  PHASE 2 — PROCESS: Score (FR-06)
# ──────────────────────────────────────────────

def score_roles(user_vector, role_vectors) -> np.ndarray:
    """Compute cosine similarity between user vector and all role vectors.

    Cosine measures the ANGLE between vectors, not the distance.
    This makes it magnitude-invariant — a role with 20 skills and a user
    with 3 skills are compared purely on orientation alignment.

    Returns:
        1D numpy array of similarity scores, one per role, range [0, 1].
    """
    scores = cosine_similarity(user_vector, role_vectors).flatten()
    return scores


# ──────────────────────────────────────────────
#  PHASE 2 — PROCESS: Rank (FR-07, FR-08)
# ──────────────────────────────────────────────

def get_ranked_results(df: pd.DataFrame, scores: np.ndarray, n: int = TOP_N) -> list[dict]:
    """Sort roles by descending similarity score and return Top-N.

    Args:
        df: DataFrame with role data
        scores: 1D array of cosine similarity scores
        n: Number of top results to return

    Returns:
        List of dicts: {rank, role, score, skills_csv}
    """
    sorted_idx = scores.argsort()[::-1]  # Descending

    results = []
    for rank, idx in enumerate(sorted_idx[:n], start=1):
        results.append({
            'rank': rank,
            'role': df['role'].iloc[idx],
            'score': scores[idx],
            'skills_csv': df['skills'].iloc[idx],
            'idx': idx,
        })

    return results


# ──────────────────────────────────────────────
#  Stretch L1: Explanation Layer
# ──────────────────────────────────────────────

def get_skill_weights(vectorizer, tfidf_matrix, user_skills: list[str],
                      role_idx: int) -> list[tuple[str, float, float]]:
    """For overlapping skills, show their TF-IDF weights in both vectors.

    Returns list of (skill, user_weight, role_weight) tuples for
    skills that appear in both the user profile and the role.
    """
    feature_names = vectorizer.get_feature_names_out()
    user_vec = tfidf_matrix[-1].toarray().flatten()
    role_vec = tfidf_matrix[role_idx].toarray().flatten()

    weights = []
    for skill in user_skills:
        # A skill may be multi-word; check each token
        tokens = skill.split()
        for token in tokens:
            if token in feature_names:
                feat_idx = list(feature_names).index(token)
                if user_vec[feat_idx] > 0 and role_vec[feat_idx] > 0:
                    weights.append((token, user_vec[feat_idx], role_vec[feat_idx]))

    # Deduplicate and sort by role weight descending
    seen = set()
    unique_weights = []
    for w in weights:
        if w[0] not in seen:
            seen.add(w[0])
            unique_weights.append(w)

    unique_weights.sort(key=lambda x: x[2], reverse=True)
    return unique_weights


# ──────────────────────────────────────────────
#  Stretch L2: Skill Gap Analysis
# ──────────────────────────────────────────────

def get_skill_gap(user_skills: list[str], role_skills_csv: str) -> list[str]:
    """Find skills required by a role that the user doesn't have.

    Returns list of missing skill strings (original casing from CSV).
    """
    role_skills_raw = [s.strip() for s in role_skills_csv.split(',')]
    user_set = set(user_skills)  # Already normalized
    missing = [s for s in role_skills_raw if normalize(s) not in user_set]
    return missing


def get_overlap(user_skills: list[str], role_skills_csv: str) -> list[str]:
    """Find skills that appear in both user profile and role."""
    role_set = {normalize(s) for s in role_skills_csv.split(',')}
    return [s for s in user_skills if s in role_set]


# ──────────────────────────────────────────────
#  PHASE 3 — OUTPUT: Display Results (FR-08, FR-09, FR-12)
# ──────────────────────────────────────────────

def display_results(results: list[dict], df: pd.DataFrame, user_skills: list[str],
                    vectorizer, tfidf_matrix):
    """Render Top-N recommendations with match explanation.

    Shows:
    - Rank, role name, score (decimal + percentage)
    - Overlapping skills (FR-12)
    - TF-IDF weights of overlapping skills (Stretch L1)
    - Skill gap for #1 result (Stretch L2)
    - Cold start fallback if all scores = 0 (FR-14)
    """
    print("\n" + "═" * 55)
    print("  YOUR TOP CAREER PATH MATCHES")
    print("═" * 55)

    # Check cold start (FR-10, FR-14)
    if all(r['score'] == 0.0 for r in results):
        print("\n  [COLD START DETECTED]")
        print("  None of your skills matched our vocabulary.")
        print("  Showing globally popular roles as fallback:\n")
        # Fallback: roles with the most skills
        df_copy = df.copy()
        df_copy['skill_count'] = df_copy['skills'].apply(lambda s: len(s.split(',')))
        fallback = df_copy.nlargest(3, 'skill_count')
        for i, (_, row) in enumerate(fallback.iterrows(), 1):
            print(f"    #{i}  {row['role']}  (trending — {row['skill_count']} skills)")
        print("\n  Tip: Try skills like 'Python', 'JavaScript', 'Docker', 'SQL', 'AWS'.")
        print("─" * 55)
        return

    for r in results:
        overlap = get_overlap(user_skills, r['skills_csv'])
        pct = r['score'] * 100

        print(f"\n  #{r['rank']}  {r['role']}")
        print(f"      Match Score: {r['score']:.4f} ({pct:.1f}%)")

        if overlap:
            print(f"      Matched on:  {', '.join(overlap)}")
        else:
            print(f"      Matched on:  (no exact tag match — vector angle still relevant)")

        # Stretch L1: TF-IDF weights for overlapping skills
        weights = get_skill_weights(vectorizer, tfidf_matrix, user_skills, r['idx'])
        if weights:
            print(f"      TF-IDF Weights:")
            for token, u_w, r_w in weights[:5]:  # Top 5
                print(f"        {token:<20s}  user={u_w:.3f}  role={r_w:.3f}")

        # Stretch L2: Skill gap for #1 result
        if r['rank'] == 1:
            gap = get_skill_gap(user_skills, r['skills_csv'])
            if gap:
                print(f"\n      ⚡ Skill Gap (to fully qualify):")
                print(f"         Consider learning: {', '.join(gap)}")

    print("\n" + "─" * 55)


# ──────────────────────────────────────────────
#  Stretch L3: ASCII Score Distribution (FR-11)
# ──────────────────────────────────────────────

def display_all_scores(df: pd.DataFrame, scores: np.ndarray):
    """Print all role scores as a ranked ASCII bar chart.

    Visualizes the full score distribution so the user can see
    how strong their top match is relative to everything else.
    """
    sorted_idx = scores.argsort()[::-1]
    max_score = scores.max() if scores.max() > 0 else 1.0

    print("\n" + "═" * 55)
    print("  FULL SCORE DISTRIBUTION")
    print("═" * 55 + "\n")

    max_name_len = max(len(df['role'].iloc[i]) for i in sorted_idx)

    for rank, idx in enumerate(sorted_idx, start=1):
        role_name = df['role'].iloc[idx]
        score = scores[idx]
        bar_len = int((score / max_score) * BAR_WIDTH) if max_score > 0 else 0
        bar = "█" * bar_len
        marker = " ◄" if rank <= TOP_N else ""

        print(f"  {rank:>2}. {role_name:<{max_name_len}}  {bar:<{BAR_WIDTH}}  {score:.4f}{marker}")

    print(f"\n  ◄ = Top {TOP_N} recommendations")
    print("─" * 55)


# ──────────────────────────────────────────────
#  Stretch L5: Item-to-Item Similarity
# ──────────────────────────────────────────────

def find_similar_roles(df: pd.DataFrame, role_name: str, role_vectors, n: int = 3):
    """Find the N most similar roles to a given role.

    Same cosine similarity math — but now comparing role-to-role vectors
    instead of user-to-role. This is the 'more like this' feature.

    Args:
        df: DataFrame with role data
        role_name: Name of the role to find similarities for
        role_vectors: TF-IDF matrix of all role vectors
        n: Number of similar roles to return
    """
    # Find the role index (case-insensitive match)
    matches = df[df['role'].str.lower() == role_name.lower()]

    if matches.empty:
        print(f"\n  [!] Role '{role_name}' not found in dataset.")
        print("  Available roles:")
        for _, row in df.iterrows():
            print(f"    - {row['role']}")
        return

    role_idx = matches.index[0]
    target_vector = role_vectors[role_idx]

    # Cosine similarity against all other roles
    sims = cosine_similarity(target_vector, role_vectors).flatten()
    sims[role_idx] = -1  # Exclude self-match

    sorted_idx = sims.argsort()[::-1]

    print(f"\n  ═══ ROLES SIMILAR TO: {df['role'].iloc[role_idx]} ═══\n")

    for rank, idx in enumerate(sorted_idx[:n], start=1):
        sim_role = df['role'].iloc[idx]
        score = sims[idx]

        # Find shared skills
        role_a_skills = {normalize(s) for s in df['skills'].iloc[role_idx].split(',')}
        role_b_skills = {normalize(s) for s in df['skills'].iloc[idx].split(',')}
        shared = role_a_skills & role_b_skills

        print(f"  #{rank}  {sim_role}")
        print(f"      Similarity: {score:.4f} ({score*100:.1f}%)")
        if shared:
            print(f"      Shared skills: {', '.join(sorted(shared))}")
        print()

    print("─" * 55)


# ──────────────────────────────────────────────
#  MAIN LOOP
# ──────────────────────────────────────────────

def main():
    """Orchestrate the Tech Stack Recommender pipeline.

    Flow:
    1. Load dataset
    2. Loop: Ingest skills → Vectorize → Score → Rank → Display
    3. Post-results menu: re-run, similar roles, or quit
    """
    print("\n" + "─" * 55)
    print("  TECH STACK RECOMMENDER v1.0")
    print("  Powered by TF-IDF + Cosine Similarity")
    print("  DecodeLabs AI Track | Batch 2026")
    print("─" * 55)

    df = load_dataset(DATASET_PATH)

    while True:
        # ── Phase 1: Input ──────────────────────
        user_skills = ingest_user_skills()

        # ── Phase 2: Process ────────────────────
        vectorizer, tfidf_matrix, user_vector, role_vectors = vectorize(df, user_skills)
        scores = score_roles(user_vector, role_vectors)

        # ── Phase 3: Output ─────────────────────
        results = get_ranked_results(df, scores, TOP_N)
        display_results(results, df, user_skills, vectorizer, tfidf_matrix)

        # Stretch L3: Full score distribution
        display_all_scores(df, scores)

        # ── Post-Results Menu (FR-15) ───────────
        print("\n  Options:")
        print("    (r) Re-run with different skills")
        print("    (s) Find similar roles to a pick")
        print("    (q) Quit")

        choice = input("\n  Choice: ").strip().lower()

        if choice == 's':
            # Stretch L5: Item-to-item similarity
            print("\n  Available roles:")
            for _, row in df.iterrows():
                print(f"    - {row['role']}")
            role_pick = input("\n  Enter role name: ").strip()
            find_similar_roles(df, role_pick, role_vectors)

            # After showing similar roles, offer to continue
            again = input("\n  Try different skills? (y/n): ").strip().lower()
            if again != 'y':
                print("\n  Session complete. Build something with what you know.\n")
                break

        elif choice == 'r':
            continue

        else:
            print("\n  Session complete. Build something with what you know.\n")
            break


# ──────────────────────────────────────────────
#  Entry Point
# ──────────────────────────────────────────────

if __name__ == '__main__':
    main()
