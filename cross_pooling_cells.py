# ============================================================================
# CROSS-ENCODER POOLING — CIRCULARITY ROBUSTNESS CHECK
# ============================================================================
# Idea: Decouple the gold pool from the retriever. Retrieve with encoder X,
# but build the relevance pool with encoder Y (the OTHER encoder). If the
# headline metrics survive this swap, they are not solely an artifact of
# same-encoder pooling.
#
# Honest scope: This provides PARTIAL independence only. MiniLM and mE5 share
# architecture, objective, and training paradigm, so they are correlated
# judges, not independent ones. The fully-independent check remains the
# expert human evaluation. Frame accordingly in the paper.
#
# Design: change ONLY the encoder used for the semantic-neighbor step of gold
# construction. Keep root-match bonus (+0.3), per-scholar stratification, and
# N=20 identical to the main experiments.
# ============================================================================

# ─────────────────────────────────────────────────────────────────────────
# CELL 1 — Setup: load both encoders' document embeddings + shared structures
# ─────────────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import time
from collections import defaultdict

SAVE_DIR = '/drive/MyDrive/'

# These .npy files should already exist from your main experiments.
# Each is the (18708 x dim) matrix of L2-normalized passage embeddings.
# Adjust filenames if yours differ.
EMB_FILES = {
    'ar': {
        'mE5':    SAVE_DIR + 'doc_embs_ar_e5base.npy',
        'MiniLM': SAVE_DIR + 'doc_embs_ar_minilm.npy',
    },
    'en': {
        'mE5':    SAVE_DIR + 'doc_embs_en_e5base.npy',
        'MiniLM': SAVE_DIR + 'doc_embs_en_minilm.npy',
    },
}

# Query embedding files: (n_questions x dim) for each encoder/language.
# If you don't have these saved, see CELL 1b below to regenerate them.
QUERY_EMB_FILES = {
    'ar': {
        'mE5':    SAVE_DIR + 'query_embs_ar_e5base.npy',
        'MiniLM': SAVE_DIR + 'query_embs_ar_minilm.npy',
    },
    'en': {
        'mE5':    SAVE_DIR + 'query_embs_en_e5base.npy',
        'MiniLM': SAVE_DIR + 'query_embs_en_minilm.npy',
    },
}

# Metadata pickles (scholar, surah, ayah per passage) — already used in main exp
import pickle
META_FILES = {
    'ar': SAVE_DIR + 'tafsir_metadata_ar.pkl',
    'en': SAVE_DIR + 'tafsir_metadata_en.pkl',
}

# Question lists (must be in SAME ORDER used to build the query embeddings)
QUESTION_FILES = {
    'ar': SAVE_DIR + 'quranic_tafsir_retrieval_ar_e5base.csv',
    'en': SAVE_DIR + 'quranic_tafsir_retrieval_en_e5base.csv',
}

def load_lang(lang):
    """Load metadata, both doc-embedding matrices, both query-embedding matrices."""
    with open(META_FILES[lang], 'rb') as f:
        metadata = pickle.load(f)
    doc_embs = {enc: np.load(path) for enc, path in EMB_FILES[lang].items()}
    q_embs   = {enc: np.load(path) for enc, path in QUERY_EMB_FILES[lang].items()}
    questions = pd.read_csv(QUESTION_FILES[lang])['question'].unique().tolist()
    # sanity: embeddings normalized?
    for enc, M in doc_embs.items():
        norms = np.linalg.norm(M, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-3):
            print(f"  ⚠️  {lang}/{enc} doc embeddings not unit-normalized; normalizing now.")
            doc_embs[enc] = M / norms[:, None]
    for enc, M in q_embs.items():
        norms = np.linalg.norm(M, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-3):
            q_embs[enc] = M / norms[:, None]
    print(f"✅ {lang}: {len(metadata)} passages | "
          f"doc encoders={list(doc_embs)} | "
          f"{len(questions)} questions")
    return metadata, doc_embs, q_embs, questions

print("Loading Arabic...")
meta_ar, docE_ar, qE_ar, Q_ar = load_lang('ar')
print("Loading English...")
meta_en, docE_en, qE_en, Q_en = load_lang('en')


# ─────────────────────────────────────────────────────────────────────────
# CELL 1b — (ONLY IF NEEDED) Regenerate query embeddings
# Run this ONLY if the query_embs_*.npy files don't exist.
# Requires the encoders loaded. Skip if you already saved query embeddings.
# ─────────────────────────────────────────────────────────────────────────
"""
from sentence_transformers import SentenceTransformer

encoders = {
    'mE5':    SentenceTransformer('intfloat/multilingual-e5-base'),
    'MiniLM': SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'),
}

def embed_queries(questions, model, is_e5):
    # mE5 expects "query: " prefix; MiniLM does not.
    texts = [("query: " + q) if is_e5 else q for q in questions]
    embs = model.encode(texts, normalize_embeddings=True,
                        show_progress_bar=True, batch_size=32)
    return embs.astype('float32')

for lang, qlist in [('ar', Q_ar), ('en', Q_en)]:
    for enc, model in encoders.items():
        out = QUERY_EMB_FILES[lang][enc]
        embs = embed_queries(qlist, model, is_e5=(enc == 'mE5'))
        np.save(out, embs)
        print(f"saved {out}  shape={embs.shape}")
"""


# ─────────────────────────────────────────────────────────────────────────
# CELL 2 — Gold-pool construction (parameterized by the GOLD encoder)
# Mirrors the paper's algorithm EXACTLY, changing only which encoder
# provides the semantic-neighbor similarities.
# ─────────────────────────────────────────────────────────────────────────
N_GOLD = 20          # same as paper
ROOT_BONUS = 0.3     # same as paper

def build_gold_pool(q_idx, question, gold_doc_embs, gold_q_embs,
                    metadata, scholars, root_verse_lookup_fn):
    """
    Build the relevance pool for one query using a SPECIFIC encoder's
    embeddings (gold_doc_embs / gold_q_embs). Everything else matches
    the paper: +0.3 root-match bonus, per-scholar stratification, N=20.

    root_verse_lookup_fn(question) -> set of (surah, ayah) verse coords
      that match the query's expanded root signature. This is encoder-
      INDEPENDENT (comes from QAC), shared across all conditions.
    """
    q_vec = gold_q_embs[q_idx]
    sims = gold_doc_embs @ q_vec                      # cosine (normalized)

    # encoder-independent root-match bonus
    root_verses = root_verse_lookup_fn(question)
    combined = sims.copy()
    if root_verses:
        for i, m in enumerate(metadata):
            if (m['surah'], m['ayah']) in root_verses:
                combined[i] += ROOT_BONUS

    # per-scholar stratification
    per = int(np.ceil(N_GOLD / len(scholars)))
    seen = defaultdict(int)
    gold = set()
    for idx in np.argsort(combined)[::-1]:
        m = metadata[idx]
        s = m['scholar']
        if seen[s] < per:
            gold.add((s, m['surah'], m['ayah']))
            seen[s] += 1
        if len(gold) >= N_GOLD or all(seen[x] >= per for x in scholars):
            break
    return gold


# ─────────────────────────────────────────────────────────────────────────
# CELL 3 — Retrieval (parameterized by the RETRIEVAL encoder)
# This is your real system pipeline. We reuse your existing retrieve logic.
# Below is a faithful re-implementation of variant C (full pipeline) that
# scores per-scholar with the hybrid score and applies the diversity re-rank.
# If you prefer, replace the body with a call to your existing retrieve_full().
# ─────────────────────────────────────────────────────────────────────────
ALPHA = 0.7
TOP_K = 5
N_PER = 3

def retrieve_full(q_idx, question, ret_doc_embs, ret_q_embs,
                  metadata, scholar_to_indices, root_verse_lookup_fn):
    q_vec = ret_q_embs[q_idx]
    root_verses = root_verse_lookup_fn(question)

    candidates = []
    for scholar, idx_list in scholar_to_indices.items():
        idx_arr = np.array(idx_list)
        sims = ret_doc_embs[idx_arr] @ q_vec
        order = np.argsort(sims)[::-1][:N_PER * 2]
        for local in order:
            gi = idx_arr[local]
            m = metadata[gi]
            sem = float(sims[local])
            root = 1.0 if (m['surah'], m['ayah']) in root_verses else 0.0
            score = ALPHA * root + (1 - ALPHA) * sem
            candidates.append((score, m))
    candidates.sort(key=lambda x: x[0], reverse=True)

    # diversity-aware greedy selection (scholar penalty)
    selected, counts, remaining = [], defaultdict(int), list(candidates)
    while len(selected) < TOP_K and remaining:
        best_i, best_s = None, -1e18
        for i, (s, m) in enumerate(remaining):
            adj = s / (1.0 + counts[m['scholar']])
            if adj > best_s:
                best_s, best_i = adj, i
        sc, m = remaining.pop(best_i)
        selected.append(m)
        counts[m['scholar']] += 1
    return [(m['scholar'], m['surah'], m['ayah']) for m in selected]


# ─────────────────────────────────────────────────────────────────────────
# CELL 4 — Metrics
# ─────────────────────────────────────────────────────────────────────────
def metrics(results, gold, k=TOP_K):
    hits = [1 if r in gold else 0 for r in results]
    p_at_k = sum(hits) / k
    mrr = 0.0
    for i, h in enumerate(hits):
        if h:
            mrr = 1.0 / (i + 1)
            break
    sd = len(set(r[0] for r in results)) / k
    return p_at_k, mrr, sd


# ─────────────────────────────────────────────────────────────────────────
# CELL 5 — Run the 2x2 design and report
# Diagonal = circular (matches your headline). Off-diagonal = cross-pooled.
# ─────────────────────────────────────────────────────────────────────────

# You must provide an encoder-independent root lookup. This should be the
# SAME function your main pipeline uses (QAC-based). Wrap it so it takes a
# question string and returns a set of (surah, ayah) tuples.
#
#   def root_lookup(question):
#       root, _, _ = extract_concept_root(question)
#       if not root: return set()
#       expanded = expand_root_family(root)        # Layer 2
#       verses = set()
#       for r in expanded:
#           verses |= set(get_verses_by_root(r))
#       return verses
#
# Paste your real implementation here:
def root_lookup(question):
    raise NotImplementedError(
        "Wire this to your existing extract_concept_root + get_verses_by_root. "
        "See the comment block above CELL 5."
    )

def scholar_index(metadata):
    s2i = defaultdict(list)
    for i, m in enumerate(metadata):
        s2i[m['scholar']].append(i)
    return s2i

def run_condition(lang, ret_enc, gold_enc, metadata, docE, qE, questions):
    """One cell of the 2x2: retrieve with ret_enc, judge with gold_enc."""
    scholars = sorted({m['scholar'] for m in metadata})
    s2i = scholar_index(metadata)
    P, M, S = [], [], []
    for qi, q in enumerate(questions):
        results = retrieve_full(qi, q, docE[ret_enc], qE[ret_enc],
                                metadata, s2i, root_lookup)
        gold = build_gold_pool(qi, q, docE[gold_enc], qE[gold_enc],
                               metadata, scholars, root_lookup)
        p, mr, sd = metrics(results, gold)
        P.append(p); M.append(mr); S.append(sd)
    return np.mean(P), np.mean(M), np.mean(S)

def run_2x2(lang, metadata, docE, qE, questions):
    encs = ['mE5', 'MiniLM']
    print(f"\n{'='*64}\n  {lang.upper()} — 2x2 cross-pooling\n{'='*64}")
    table = {}
    for ret in encs:
        for gold in encs:
            p, mr, sd = run_condition(lang, ret, gold, metadata, docE, qE, questions)
            table[(ret, gold)] = (p, mr, sd)
            tag = "CIRCULAR" if ret == gold else "cross-pooled"
            print(f"  retrieve={ret:6s} | gold={gold:6s} [{tag:12s}]  "
                  f"P@5={p:.3f}  MRR={mr:.3f}  SD={sd:.3f}")
    # Focus comparison: for each retriever, how much does swapping the judge move things?
    print(f"\n  --- Effect of swapping the JUDGE (circularity sensitivity) ---")
    for ret in encs:
        same = table[(ret, ret)]
        other_gold = 'MiniLM' if ret == 'mE5' else 'mE5'
        cross = table[(ret, other_gold)]
        dP, dM, dS = cross[0]-same[0], cross[1]-same[1], cross[2]-same[2]
        print(f"  retrieve={ret:6s}: ΔP@5={dP:+.3f}  ΔMRR={dM:+.3f}  ΔSD={dS:+.3f}  "
              f"(gold {ret}→{other_gold})")
    return table

# Execute
table_ar = run_2x2('ar', meta_ar, docE_ar, qE_ar, Q_ar)
table_en = run_2x2('en', meta_en, docE_en, qE_en, Q_en)

# Save
import json
out = {
    'arabic':  {f"ret={r}|gold={g}": dict(zip(['P@5','MRR','SD'], v))
                for (r, g), v in table_ar.items()},
    'english': {f"ret={r}|gold={g}": dict(zip(['P@5','MRR','SD'], v))
                for (r, g), v in table_en.items()},
}
with open(SAVE_DIR + 'cross_pooling_results.json', 'w') as f:
    json.dump(out, f, indent=2)
print(f"\n💾 saved {SAVE_DIR}cross_pooling_results.json")
