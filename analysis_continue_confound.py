#!/usr/bin/env python3
"""
Post-hoc analysis of the Continue-Only confounding effect.
Pure numpy, no scipy dependency.
Usage: python analysis_continue_confound.py
"""

import json
import numpy as np
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
INTERVENTION_DIR = REPO_ROOT / "results" / "chair_intervention"

# ── Load data ──
print("Loading data...")
with open(INTERVENTION_DIR / "chair_baseline.json") as f:
    baseline = json.load(f)

# CHAIR eval files are large; extract only overall_metrics
def load_eval_metric(path):
    with open(path) as f:
        data = json.load(f)
    sentences = {}
    for s in data['sentences']:
        sentences[s['image_id']] = s['metrics']['CHAIRs']  # 1 = hallucinated
    return sentences, data['overall_metrics']

bl_sent, bl_overall = load_eval_metric(INTERVENTION_DIR / "chair_eval_baseline.json")
ct_sent, ct_overall = load_eval_metric(INTERVENTION_DIR / "chair_eval_t_continue.json")
rg_sent, rg_overall = load_eval_metric(INTERVENTION_DIR / "chair_eval_t_reground.json")

# ── Build per-sample records ──
records = []
for bl_rec in baseline:
    iid = bl_rec['image_id']
    if iid not in ct_sent or iid not in rg_sent:
        continue

    prefix_len = bl_rec.get('prefix_length', 0)
    intv_pos = bl_rec.get('aligned_intervention_point', -1)
    bl_num_tokens = bl_rec.get('num_tokens', 0)

    bl_hall = bl_sent[iid]   # 1 = hallucinated
    ct_hall = ct_sent[iid]
    rg_hall = rg_sent[iid]

    records.append(dict(
        image_id=iid,
        prefix_len=prefix_len,
        intv_pos=intv_pos,
        bl_num_tokens=bl_num_tokens,
        bl_hallucinated=bl_hall,
        ct_hallucinated=ct_hall,
        rg_hallucinated=rg_hall,
        ct_improved=(bl_hall == 1 and ct_hall == 0),
        ct_degraded=(bl_hall == 0 and ct_hall == 1),
        rg_improved=(bl_hall == 1 and rg_hall == 0),
    ))

N = len(records)
print(f"Loaded {N} paired samples\n")

# ── Helpers ──
def pearsonr(x, y):
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 3:
        return 0.0, 1.0
    r = np.corrcoef(x, y)[0, 1]
    # t-test
    t = r * math.sqrt((len(x) - 2) / (1 - r * r + 1e-12))
    # two-tailed p from t-distribution (approximate with normal for n>30)
    from math import exp, pi
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(t) / math.sqrt(2))))
    return r, p

def chi2_test(table):
    """2x2 chi-squared test, returns chi2, p."""
    obs = np.array(table, dtype=float)
    row_sums = obs.sum(axis=1, keepdims=True)
    col_sums = obs.sum(axis=0, keepdims=True)
    total = obs.sum()
    exp = row_sums @ col_sums / total
    chi2 = ((obs - exp) ** 2 / exp).sum()
    # df=1 for 2x2
    # p-value from chi2 distribution (Wilson-Hilferty approx)
    z = (chi2 / 1) ** (1/3) - (1 - 2/(9*1)) / math.sqrt(2/(9*1))
    z = z / math.sqrt(2/(9*1)) if abs(z) < 10 else z
    # actually just use a simpler approach: chi2 > 3.84 for p < 0.05
    from math import exp, pi, erf
    # Approximate chi2 survival with normal: sqrt(2*chi2) ~ normal
    z_score = math.sqrt(2 * chi2) - math.sqrt(2 * 1 - 1)
    # For df=1, use simple formula
    p = math.exp(-chi2 / 2)
    return chi2, p

# ══════════════════════════════════════════════════════════════
print("=" * 70)
print("  1. Overall statistics")
print("=" * 70)

bl_rate = np.mean([r['bl_hallucinated'] for r in records])
ct_rate = np.mean([r['ct_hallucinated'] for r in records])
rg_rate = np.mean([r['rg_hallucinated'] for r in records])

print(f"  Baseline CHAIRs:      {bl_rate*100:.1f}%")
print(f"  Continue-Only CHAIRs: {ct_rate*100:.1f}% (Δ={ct_rate*100-bl_rate*100:+.1f}pp)")
print(f"  Reground CHAIRs:      {rg_rate*100:.1f}% (Δ={rg_rate*100-bl_rate*100:+.1f}pp)")

ct_helped = sum(1 for r in records if r['ct_improved'])
ct_hurt   = sum(1 for r in records if r['ct_degraded'])
rg_helped = sum(1 for r in records if r['rg_improved'])

print(f"\n  Continue-Only: helped {ct_helped}/{N} ({ct_helped/N*100:.1f}%), "
      f"hurt {ct_hurt}/{N} ({ct_hurt/N*100:.1f}%)")
print(f"  Reground:      helped {rg_helped}/{N} ({rg_helped/N*100:.1f}%)")

# ══════════════════════════════════════════════════════════════
print(f"\n{'='*70}")
print(f"  2. Position-dependent analysis (key test)")
print(f"{'='*70}")

positions = np.array([r['intv_pos'] for r in records])
prefix_lens = np.array([r['prefix_len'] for r in records])

q1, q2, q3 = np.percentile(positions[positions > 0], [25, 50, 75])
print(f"  Intervention position: Q1={q1:.0f}, Q2={q2:.0f}, Q3={q3:.0f}")

for label, lo, hi in [("Early  (<Q1)", 0, q1),
                        ("Mid   (Q1-Q3)", q1, q3),
                        ("Late  (>Q3)", q3, 200)]:
    subset = [r for r in records if lo <= r['intv_pos'] < hi]
    if len(subset) < 10:
        continue
    bl_r = np.mean([r['bl_hallucinated'] for r in subset])
    ct_r = np.mean([r['ct_hallucinated'] for r in subset])
    rg_r = np.mean([r['rg_hallucinated'] for r in subset])
    ct_imp = np.mean([r['ct_improved'] for r in subset])
    avg_pos = np.mean([r['intv_pos'] for r in subset])
    avg_pl = np.mean([r['prefix_len'] for r in subset])
    print(f"\n  {label}  n={len(subset)}, pos={avg_pos:.0f}, prefix={avg_pl:.0f}w")
    print(f"    Baseline → Continue-Only: {bl_r*100:.1f}% → {ct_r*100:.1f}% "
          f"(Δ={ct_r*100-bl_r*100:+.1f}pp)")
    print(f"    Baseline → Reground:      {bl_r*100:.1f}% → {rg_r*100:.1f}% "
          f"(Δ={rg_r*100-bl_r*100:+.1f}pp)")
    print(f"    Continue improved: {ct_imp*100:.1f}%")

# ══════════════════════════════════════════════════════════════
print(f"\n{'='*70}")
print(f"  3. Correlation: position vs improvement")
print(f"{'='*70}")

pos_arr = np.array([r['intv_pos'] for r in records], dtype=float)
ct_imp_arr = np.array([r['ct_improved'] for r in records], dtype=float)
rg_imp_arr = np.array([r['rg_improved'] for r in records], dtype=float)

r_ct, p_ct = pearsonr(pos_arr, ct_imp_arr)
r_rg, p_rg = pearsonr(pos_arr, rg_imp_arr)
print(f"  r(position, ct_improved) = {r_ct:+.4f}, p = {p_ct:.4f}")
print(f"  r(position, rg_improved) = {r_rg:+.4f}, p = {p_rg:.4f}")

# Split at median
med = np.median(pos_arr)
early = [r for r in records if r['intv_pos'] <= med]
late  = [r for r in records if r['intv_pos'] > med]

ct_e = np.mean([r['ct_improved'] for r in early])
ct_l = np.mean([r['ct_improved'] for r in late])
print(f"\n  Continue-Only improvement rate:")
print(f"    Early (≤median={med:.0f}): {ct_e*100:.1f}%")
print(f"    Late  (>median):           {ct_l*100:.1f}%")

# Chi-squared
ct_ec = sum(1 for r in early if r['ct_improved'])
ct_lc = sum(1 for r in late if r['ct_improved'])
ct_en = len(early) - ct_ec
ct_ln = len(late) - ct_lc
chi2, p_chi = chi2_test([[ct_ec, ct_en], [ct_lc, ct_ln]])
print(f"    χ² = {chi2:.2f}, {'significant' if chi2 > 3.84 else 'not significant'} "
      f"(critical χ²=3.84 at α=0.05)")

# ══════════════════════════════════════════════════════════════
print(f"\n{'='*70}")
print(f"  4. Prefix-length analysis")
print(f"{'='*70}")

r_pl, p_pl = pearsonr(prefix_lens, ct_imp_arr)
print(f"  r(prefix_len, ct_improved) = {r_pl:+.4f}, p = {p_pl:.4f}")

# ══════════════════════════════════════════════════════════════
print(f"\n{'='*70}")
print(f"  5. Decomposition")
print(f"{'='*70}")

total_bl_hall = sum(1 for r in records if r['bl_hallucinated'] == 1)
ct_fixed = sum(1 for r in records if r['bl_hallucinated'] == 1 and r['ct_hallucinated'] == 0)
rg_fixed = sum(1 for r in records if r['bl_hallucinated'] == 1 and r['rg_hallucinated'] == 0)
rg_only = sum(1 for r in records if r['bl_hallucinated'] == 1 and r['ct_hallucinated'] == 1 and r['rg_hallucinated'] == 0)
ct_regress = sum(1 for r in records if r['bl_hallucinated'] == 0 and r['ct_hallucinated'] == 1)

print(f"  Total hallucinated (baseline): {total_bl_hall}/{N}")
print(f"  Fixed by Continue-Only:         {ct_fixed}/{total_bl_hall} ({ct_fixed/total_bl_hall*100:.1f}%)")
print(f"  Fixed by Reground:              {rg_fixed}/{total_bl_hall} ({rg_fixed/total_bl_hall*100:.1f}%)")
print(f"  Fixed ONLY by Reground:         {rg_only}/{total_bl_hall} ({rg_only/total_bl_hall*100:.1f}%)")
print(f"  Degraded by Continue-Only:      {ct_regress}/{N-ct_helped-ct_hurt+ct_regress} "
      f"({ct_regress/(N-ct_helped-ct_hurt+ct_regress)*100:.1f}% of non-hall baseline)")

# ══════════════════════════════════════════════════════════════
print(f"\n{'='*70}")
print(f"  INTERPRETATION")
print(f"{'='*70}")

if abs(r_ct) < 0.1 or p_ct > 0.1:
    sign = "positive" if r_ct > 0 else "negative"
    print(f"""
  The correlation between intervention position and Continue-Only
  improvement is {sign} but not significant (r={r_ct:.3f}, chi2={chi2:.1f}).
  The null/near-null correlation suggests the benefit is relatively
  uniform across positions, consistent with accumulated visual context
  providing consistent grounding signals throughout generation.

  Additionally, {rg_only}/{total_bl_hall} ({rg_only/total_bl_hall*100:.1f}%)
  hallucinated samples are fixed only by the explicit re-grounding
  instruction (not by Continue-Only), indicating that the
  re-grounding instruction contributes an incremental effect beyond
  mechanical re-prompting.
""")
else:
    direction = "LATER" if r_ct > 0 else "EARLIER"
    print(f"""
  The correlation is significant (r={r_ct:.3f}, chi2={chi2:.1f}),
  indicating {direction} intervention is more beneficial.

  Additionally, {rg_only}/{total_bl_hall} ({rg_only/total_bl_hall*100:.1f}%)
  hallucinated samples are fixed only by the explicit re-grounding
  instruction, confirming an incremental effect beyond mechanical
  re-prompting.
""")

print("Done.\n")
