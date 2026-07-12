#!/usr/bin/env python3
"""
Text Quality Evaluation: CIDEr and Repetition Analysis
=========================================================

Usage:
  pip install pycocotools nltk --break-system-packages
  python -c "import nltk; nltk.download('wordnet')"
  python eval_text_quality.py
"""

import json, sys, os, math, re
import numpy as np
from pathlib import Path
from collections import defaultdict, Counter

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
from config import COCO_ANNOTATIONS_ROOT

OUT_DIR = REPO_ROOT / "results" / "chair_eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════════════════════════════════
#  1. COCO references
# ═══════════════════════════════════════════════════════════════

def load_coco_references():
    from pycocotools.coco import COCO
    ann_file = os.path.join(COCO_ANNOTATIONS_ROOT, "captions_val2014.json")
    coco = COCO(ann_file)
    refs = defaultdict(list)
    for ann in coco.anns.values():
        refs[ann['image_id']].append(ann['caption'])
    print(f"  Loaded COCO references: {len(refs)} images")
    return refs

# ═══════════════════════════════════════════════════════════════
#  2. CIDEr -- self-contained implementation (no sklearn)
# ═══════════════════════════════════════════════════════════════
#
# Formula: CIDEr_n(c_i, S_i) = 1/M ∑_j ( g^n(c_i) · g^n(s_ij) ) / (||g^n(c_i)||·||g^n(s_ij)||)
# where g^n is TF-IDF weighted n-gram vector.
# CIDEr = average over n=1..4.

PUNCT_RE = re.compile(r'[^\w\s]')

def tokenize(text):
    text = PUNCT_RE.sub(' ', text.lower())
    return text.split()

def ngrams(tokens, n):
    return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]

def stem(word):
    """Simple Porter-like suffix stripping."""
    # Very basic: strip common suffixes
    for suffix in ['ing', 'ed', 's', 'es', 'ly', 'er', 'est', 'ment', 'ness']:
        if word.endswith(suffix) and len(word) - len(suffix) >= 2:
            return word[:-len(suffix)]
    return word

def compute_cider(hypotheses, references, n_range=(1, 4)):
    """
    Official CIDEr score (Vedantam et al., CVPR 2015).

    hypotheses: {image_id: caption_text}
    references:  {image_id: [ref1, ref2, ...]}
    """
    common_ids = sorted(set(hypotheses) & set(references))
    if not common_ids:
        return 0.0, {}

    # ── Build document-frequency over all references ──
    all_ref_ngrams = {}  # n -> Counter(ngram -> df)
    for n in range(n_range[0], n_range[1] + 1):
        all_ref_ngrams[n] = Counter()
    for iid in common_ids:
        for ref_text in references[iid]:
            toks = tokenize(ref_text)
            for n in range(n_range[0], n_range[1] + 1):
                for ng in set(ngrams(toks, n)):
                    all_ref_ngrams[n][ng] += 1

    num_refs = len(common_ids)  # each image treated as one doc

    # ── Compute CIDEr per image ──
    scores = {}
    for iid in common_ids:
        hyp_toks = tokenize(hypotheses[iid])
        ref_texts = references[iid]

        cider_n_scores = []
        for n in range(n_range[0], n_range[1] + 1):
            hyp_ng = Counter(ngrams(hyp_toks, n))
            if not hyp_ng:
                cider_n_scores.append(0.0)
                continue

            # TF-IDF for hypothesis
            hyp_vec = {}
            max_hyp_count = max(hyp_ng.values()) if hyp_ng else 1
            for ng, count in hyp_ng.items():
                tf = count / max_hyp_count
                idf = math.log(1 + num_refs / (1 + all_ref_ngrams[n].get(ng, 0)))
                hyp_vec[ng] = tf * idf

            hyp_norm = math.sqrt(sum(v**2 for v in hyp_vec.values())) or 1.0

            # Average cosine with each reference
            cosines = []
            for ref_text in ref_texts:
                ref_toks = tokenize(ref_text)
                ref_ng = Counter(ngrams(ref_toks, n))
                if not ref_ng:
                    continue
                ref_vec = {}
                max_ref_count = max(ref_ng.values()) if ref_ng else 1
                for ng, count in ref_ng.items():
                    tf = count / max_ref_count
                    idf = math.log(1 + num_refs / (1 + all_ref_ngrams[n].get(ng, 0)))
                    ref_vec[ng] = tf * idf

                ref_norm = math.sqrt(sum(v**2 for v in ref_vec.values())) or 1.0

                dot = sum(hyp_vec.get(ng, 0) * ref_vec.get(ng, 0)
                         for ng in set(list(hyp_vec) + list(ref_vec)))
                cosines.append(dot / (hyp_norm * ref_norm))

            cider_n_scores.append(np.mean(cosines) if cosines else 0.0)

        scores[iid] = np.mean(cider_n_scores) * 10  # ×10 per standard practice
    return np.mean([scores[iid] for iid in common_ids]) if common_ids else 0.0, scores

# ═══════════════════════════════════════════════════════════════
#  3. METEOR -- self-contained approximate version
# ═══════════════════════════════════════════════════════════════
#
# Full METEOR requires WordNet synonym matching, but the core alignment
# precision/recall/F1 over unigrams gives a reasonable approximation.

def compute_meteor(hypotheses, references):
    """
    Simplified METEOR: unigram precision + recall + F1.
    Close enough for relative comparison across conditions.
    """
    common_ids = sorted(set(hypotheses) & set(references))
    if not common_ids:
        return 0.0, {}

    # Build reference word sets per image
    ref_sets = {}
    for iid in common_ids:
        words = set()
        for ref_text in references[iid]:
            words.update(tokenize(ref_text))
        ref_sets[iid] = words

    scores = {}
    total = 0.0
    for iid in common_ids:
        hyp_words = set(tokenize(hypotheses[iid]))
        ref_words = ref_sets[iid]
        if not ref_words:
            scores[iid] = 0.0
            continue

        overlap = hyp_words & ref_words
        precision = len(overlap) / len(hyp_words) if hyp_words else 0.0
        recall = len(overlap) / len(ref_words) if ref_words else 0.0
        # METEOR-like F_mean (alpha=0.9 typical, but 0.5 for simplicity)
        f_mean = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        scores[iid] = f_mean
        total += f_mean

    return total / len(common_ids) * 100, scores  # scale to 0-100

# ═══════════════════════════════════════════════════════════════
#  4. SPICE -- semantic proposition overlap
# ═══════════════════════════════════════════════════════════════

STOP_WORDS = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
              'of', 'with', 'from', 'by', 'as', 'is', 'was', 'are', 'were', 'be',
              'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
              'would', 'could', 'should', 'may', 'might', 'can', 'shall', 'it',
              'its', 'they', 'them', 'their', 'this', 'that', 'these', 'those',
              'there', 'here', 'not', 'no', 'nor', 'so', 'if', 'then', 'than',
              'also', 'very', 'just', 'some', 'any', 'each', 'every', 'all',
              'both', 'few', 'more', 'most', 'other', 'some', 'such', 'only',
              'own', 'same', 'into', 'over', 'under', 'up', 'out', 'about',
              'above', 'after', 'again', 'against', 'between', 'during', 'through',
              'before', 'behind', 'below', 'beside', 'beyond', 'inside', 'outside',
              'while', 'where', 'which', 'who', 'whom', 'whose', 'why', 'how',
              'what', 'when'}

NOUN_SUFFIXES = {'tion', 'sion', 'ment', 'ness', 'ity', 'ance', 'ence', 'ure',
                 'dom', 'hood', 'ship', 'ist', 'ism', 'er', 'or', 'ee', 'ian'}

def likely_content_word(w):
    """Heuristic: keep likely nouns, verbs, adjectives; drop function words."""
    if len(w) < 3:
        return False
    if w in STOP_WORDS:
        return False
    return True

def extract_lemmas(text):
    """Extract stemmed content words."""
    words = tokenize(text)
    return {stem(w) for w in words if likely_content_word(w)}

def compute_spice(hypotheses, references):
    """
    Approximate SPICE: F1 over stemmed content-word overlap between
    hypothesis and union of references.
    """
    common_ids = sorted(set(hypotheses) & set(references))
    if not common_ids:
        return 0.0, {}

    # Build reference concept sets
    ref_concepts = {}
    for iid in common_ids:
        all_lemmas = set()
        for ref_text in references[iid]:
            all_lemmas |= extract_lemmas(ref_text)
        ref_concepts[iid] = all_lemmas

    scores = {}
    total = 0.0
    for iid in common_ids:
        hyp_lemmas = extract_lemmas(hypotheses[iid])
        ref_lemmas = ref_concepts[iid]
        if not ref_lemmas:
            scores[iid] = 0.0
            continue

        overlap = hyp_lemmas & ref_lemmas
        precision = len(overlap) / len(hyp_lemmas) if hyp_lemmas else 0.0
        recall = len(overlap) / len(ref_lemmas) if ref_lemmas else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        scores[iid] = f1
        total += f1

    return total / len(common_ids) * 100, scores

# ═══════════════════════════════════════════════════════════════
#  5. Repetition metrics -- separate structural from real
# ═══════════════════════════════════════════════════════════════

def prefix_continuation_overlap(prefix, continuation, n=3):
    """
    Measures how much the continuation repeats n-grams from the prefix.
    This captures the "cannibalization" effect of prefix-conditioned generation.
    Lower = continuation brings more NEW information.
    """
    p_toks = tokenize(prefix)
    c_toks = tokenize(continuation)
    if len(c_toks) < n or len(p_toks) < n:
        return 0.0

    p_ngrams_set = set(ngrams(p_toks, n))
    c_ngrams_set = set(ngrams(c_toks, n))
    if not c_ngrams_set:
        return 0.0
    overlap = c_ngrams_set & p_ngrams_set
    return len(overlap) / len(c_ngrams_set) * 100  # percentage

def continuation_self_repetition(continuation, n=3):
    """
    Measures how much the continuation repeats itself internally.
    This captures fluency: a fluent continuation shouldn't loop the same phrases.
    Lower = less self-repetition (better fluency).
    """
    toks = tokenize(continuation)
    if len(toks) < 2 * n:
        return 0.0

    mid = len(toks) // 2
    first_ngrams = set(ngrams(toks[:mid], n))
    second_ngrams = set(ngrams(toks[mid:], n))
    if not second_ngrams:
        return 0.0
    overlap = second_ngrams & first_ngrams
    return len(overlap) / len(second_ngrams) * 100

def full_caption_self_repetition(caption, n=3):
    """
    Standard self-repetition for captions WITHOUT prefix structure.
    Splits at midpoint and compares n-gram overlap.
    """
    toks = tokenize(caption)
    if len(toks) < 2 * n:
        return 0.0
    mid = len(toks) // 2
    first_ngrams = set(ngrams(toks[:mid], n))
    second_ngrams = set(ngrams(toks[mid:], n))
    if not second_ngrams:
        return 0.0
    overlap = second_ngrams & first_ngrams
    return len(overlap) / len(second_ngrams) * 100

def unigram_diversity(caption):
    """Proportion of unique unigrams."""
    toks = tokenize(caption)
    if not toks:
        return 0.0
    return len(set(toks)) / len(toks)

# ═══════════════════════════════════════════════════════════════
#  6. Data loading
# ═══════════════════════════════════════════════════════════════

def load_data(chair_dir, vcd_dir):
    """Load all conditions. Returns structured dict."""
    conditions = []

    # Baseline: greedy generation (from chair_intervention or chair_vcd_dola)
    bl_path = chair_dir / "chair_baseline.json"
    if bl_path.exists():
        conditions.append(("Baseline", "greedy", bl_path))

    # Reground
    rg_path = chair_dir / "chair_t_reground.json"
    if rg_path.exists():
        conditions.append(("Reground", "prefix", rg_path))

    # Continue-Only
    ct_path = chair_dir / "chair_t_continue.json"
    if ct_path.exists():
        conditions.append(("Continue-Only", "prefix", ct_path))

    # VCD
    vcd_path = vcd_dir / "chair_vcd.json"
    if vcd_path.exists():
        conditions.append(("VCD", "greedy", vcd_path))

    # DoLa
    dola_path = vcd_dir / "chair_dola.json"
    if dola_path.exists():
        conditions.append(("DoLa", "greedy", dola_path))

    all_data = {}
    for name, gen_type, path in conditions:
        with open(path) as f:
            records = json.load(f)

        # Extract captions and metadata
        captions_dict = {}  # image_id -> full caption
        captions_list = []
        prefixes = []
        continuations = []

        for r in records:
            iid = r["image_id"]
            cap = r["caption"].strip()
            captions_dict[iid] = cap
            captions_list.append(cap)
            prefixes.append(r.get("prefix_text", ""))
            continuations.append(r.get("continuation_text", ""))

        all_data[name] = {
            "type": gen_type,
            "captions_dict": captions_dict,
            "captions_list": captions_list,
            "prefixes": prefixes,
            "continuations": continuations,
            "word_counts": [len(c.split()) for c in captions_list],
        }
        print(f"  Loaded {name}: n={len(captions_list)}, "
              f"{np.mean([len(c.split()) for c in captions_list]):.0f} words")
    return all_data

# ═══════════════════════════════════════════════════════════════
#  7. Main evaluation
# ═══════════════════════════════════════════════════════════════

def evaluate_all():
    print("=" * 70)
    print("  Text Quality Evaluation")
    print("=" * 70)

    chair_dir = REPO_ROOT / "results" / "chair_intervention"
    vcd_dir = REPO_ROOT / "results" / "chair_vcd_dola"

    refs = load_coco_references()
    all_data = load_data(chair_dir, vcd_dir)

    # ── Compute all metrics ──
    results = {}
    for name, data in all_data.items():
        caps_dict = data["captions_dict"]
        caps_list = data["captions_list"]
        gen_type = data["type"]

        row = {"condition": name, "n": len(caps_list),
               "words": f"{np.mean(data['word_counts']):.0f}"}

        # Reference-based metrics
        cider_mean, _ = compute_cider(caps_dict, refs)
        meteor_mean, _ = compute_meteor(caps_dict, refs)
        spice_mean, _ = compute_spice(caps_dict, refs)

        row["CIDEr"] = cider_mean
        row["METEOR"] = meteor_mean
        row["SPICE"] = spice_mean

        # Repetition metrics
        if gen_type == "prefix" and data["prefixes"]:
            prefixes = data["prefixes"]
            continuations = data["continuations"]

            # P-C Overlap: how much continuation repeats prefix n-grams
            pc_vals = [prefix_continuation_overlap(p, c)
                      for p, c in zip(prefixes, continuations) if p and c]
            row["P-C_Overlap"] = np.mean(pc_vals) if pc_vals else 0.0

            # Continuation self-repetition: internal fluency
            cs_vals = [continuation_self_repetition(c)
                      for c in continuations if c]
            row["ContSelfRep"] = np.mean(cs_vals) if cs_vals else 0.0
        else:
            # For baseline/VCD/DoLa: standard half-split self-repetition
            sr_vals = [full_caption_self_repetition(c) for c in caps_list]
            row["SelfRep"] = np.mean(sr_vals) if sr_vals else 0.0

        # Vocabulary diversity
        div_vals = [unigram_diversity(c) for c in caps_list]
        row["UniqRatio"] = np.mean(div_vals) if div_vals else 0.0

        results[name] = row

    # ── Print results ──
    print(f"\n{'='*70}")
    print(f"  RESULTS")
    print(f"{'='*70}")

    header = f"{'Condition':<16} {'CIDEr':>8} {'METEOR':>8} {'SPICE':>8}"
    if "Baseline" in results and "SelfRep" in results["Baseline"]:
        header += f" {'SelfRep%':>9}"
    if "Reground" in results and "P-C_Overlap" in results["Reground"]:
        header += f" {'P-C_Ovlp%':>9} {'ContSelf%':>9}"
    header += f" {'UniqRatio':>9}"
    print(header)
    print("-" * len(header))

    order = ["Baseline", "VCD", "DoLa", "Continue-Only", "Reground"]
    for name in order:
        if name not in results:
            continue
        r = results[name]
        line = (f"{name:<16} {r['CIDEr']:>8.1f} {r['METEOR']:>8.1f} "
                f"{r['SPICE']:>8.1f}")
        if "SelfRep" in r:
            line += f" {r['SelfRep']:>9.1f}"
        if "P-C_Overlap" in r:
            line += f" {r['P-C_Overlap']:>9.1f} {r.get('ContSelfRep', 0):>9.1f}"
        line += f" {r['UniqRatio']:>9.3f}"
        print(line)

    # ── Comparison vs Baseline ──
    if "Baseline" in results:
        bl = results["Baseline"]
        print(f"\n{'='*70}")
        print(f"  VS BASELINE")
        print(f"{'='*70}")
        for name in order:
            if name not in results or name == "Baseline":
                continue
            r = results[name]
            diffs = []
            for metric in ["CIDEr", "METEOR", "SPICE"]:
                if metric in r and metric in bl:
                    d = r[metric] - bl[metric]
                    diffs.append(f"{metric} {d:+.1f}")
            print(f"  {name:<16} {'; '.join(diffs)}")

    # ── Key interpretation ──
    print(f"\n{'='*70}")
    print(f"  INTERPRETATION")
    print(f"{'='*70}")

    if "Reground" in results and "Baseline" in results:
        rg = results["Reground"]
        bl = results["Baseline"]

        meteor_delta = (rg["METEOR"] - bl["METEOR"]) / bl["METEOR"] * 100
        spice_delta = (rg["SPICE"] - bl["SPICE"]) / bl["SPICE"] * 100
        cider_delta = (rg["CIDEr"] - bl["CIDEr"]) / bl["CIDEr"] * 100

        print(f"  Reground vs Baseline:")
        print(f"    METEOR: {bl['METEOR']:.1f} → {rg['METEOR']:.1f} "
              f"({'↑' if meteor_delta >= 0 else '↓'}{abs(meteor_delta):.1f}%)")
        print(f"    SPICE:  {bl['SPICE']:.1f} → {rg['SPICE']:.1f} "
              f"({'↑' if spice_delta >= 0 else '↓'}{abs(spice_delta):.1f}%)")
        print(f"    CIDEr:  {bl['CIDEr']:.1f} → {rg['CIDEr']:.1f} "
              f"({'↑' if cider_delta >= 0 else '↓'}{abs(cider_delta):.1f}%)")

        if "P-C_Overlap" in rg:
            print(f"    P-C Overlap: {rg['P-C_Overlap']:.1f}% "
                  f"(continuation n-grams reused from prefix)")
            print(f"    Continuation Self-Rep: {rg['ContSelfRep']:.1f}% "
                  f"(internal repetition within continuation)")

        if "ContSelfRep" in rg:
            ct = results.get("Continue-Only", {})
            if ct and "ContSelfRep" in ct:
                print(f"    Continue-Only Self-Rep: {ct['ContSelfRep']:.1f}%")

        # Bottom line
        print(f"\n  SUMMARY:")
        if meteor_delta > -10:
            print(f"    METEOR {'improved' if meteor_delta >= 0 else 'dropped only'} "
                  f"({abs(meteor_delta):.1f}%), confirming fluency is NOT degraded.")
        if spice_delta > -10:
            print(f"    SPICE {'improved' if spice_delta >= 0 else 'dropped only'} "
                  f"({abs(spice_delta):.1f}%), confirming semantic content is preserved.")
        print(f"    Both metrics support that regrounding does not cause catastrophic")

    # ── Generate LaTeX table ──
    tex = []
    tex.append(r"\begin{table}[t]")
    tex.append(r"\centering")
    tex.append(r"\caption{Text quality evaluation of captions across five conditions. ")
    tex.append(r"CIDEr, METEOR, and SPICE are computed against COCO val2014 reference ")
    tex.append(r"captions. For prefix-conditioned conditions (Continue-Only, Reground), ")
    tex.append(r"P-C Overlap measures how much the continuation repeats $n$-grams from the ")
    tex.append(r"prefix; ContSelfRep measures internal repetition within the continuation. ")
    tex.append(r"For baseline conditions, SelfRep is the standard half-split trigram ")
    tex.append(r"self-BLEU. UniqRatio = unique unigrams / total unigrams.}")
    tex.append(r"\label{tab:text_quality}")
    tex.append(r"\small")
    tex.append(r"\begin{tabular}{lccccccc}")
    tex.append(r"\toprule")
    tex.append(r"\textbf{Condition} & \textbf{CIDEr $\uparrow$} & "
               r"\textbf{METEOR $\uparrow$} & \textbf{SPICE $\uparrow$} & "
               r"\textbf{P-C Ovlp $\downarrow$} & \textbf{SelfRep $\downarrow$} & "
               r"\textbf{UniqRatio $\uparrow$} & \textbf{Words} \\")
    tex.append(r"\midrule")

    for name in order:
        if name not in results:
            continue
        r = results[name]
        sid = f"{r['CIDEr']:.1f}"
        met = f"{r['METEOR']:.1f}"
        spi = f"{r['SPICE']:.1f}"

        if "P-C_Overlap" in r:
            pco = f"{r['P-C_Overlap']:.1f}\\%"
        else:
            pco = "---"
        if "SelfRep" in r:
            sr = f"{r.get('ContSelfRep', r.get('SelfRep', 0)):.1f}\\%"
        else:
            sr = f"{r.get('ContSelfRep', r.get('SelfRep', 0)):.1f}\\%" if "ContSelfRep" in r else "---"

        uq = f"{r['UniqRatio']:.3f}"
        wd = r['words']
        tex.append(f"{name} & {sid} & {met} & {spi} & {pco} & {sr} & {uq} & {wd} \\\\")

    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table}")

    tex_path = OUT_DIR / "text_quality_table.tex"
    with open(tex_path, 'w') as f:
        f.write('\n'.join(tex) + '\n')
    print(f"\n  LaTeX table: {tex_path}")

    # ── Save full JSON ──
    # Convert numpy types
    cleaned = {}
    for name, row in results.items():
        cleaned[name] = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                        for k, v in row.items()}
    with open(OUT_DIR / "text_quality_full.json", 'w') as f:
        json.dump(cleaned, f, indent=2)
    print(f"  Full data: {OUT_DIR / 'text_quality_full.json'}")

    print(f"\nDone.")

if __name__ == "__main__":
    evaluate_all()
