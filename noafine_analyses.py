"""HC-BoN variants without any A-FINE input (co-author review, 2026-12-20).

Both variants are trained on DiffIQA val only with the pre-registered criterion of bon_diffiqa.py train, restricted
to feature sets without A-FINE terms:
  proxyonly : fset 'proxy' (4 NR + 2 FR scores, raw / within-content centred / relative to the reference)
  noafine   : best of {dino, dino+proxy, proxy} under the same criterion
Evaluated on the same 100 content-disjoint splits of DiffIQA test, same grid and delta as Tables I-II, plus the
content-level paired bootstrap of review_analyses.py (same seed and resampling scheme).

  <cqsr> noafine_analyses.py  ->  pilot/work_bon/noafine_analyses.json
"""
import json
import os
import sys

import numpy as np

sys.argv = sys.argv[:1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_figs_v3 as M  # noqa: E402

W = M.W
ALPHAS = (0.05, 0.10, 0.20, 0.30)
p, ar, C = M.p, M.ar, M.C
S = {"hcbon": M.m_hat, "afine": M.S["afine"], "clipiqa": M.S["clipiqa"]}
for nm in ("proxyonly", "noafine"):
    f = W + f"pred_{nm}_test.npz"
    if os.path.exists(f):
        S[nm] = np.load(f)["m"]
out = {"train": {}}
for nm in ("proxyonly", "noafine"):
    f = W + f"pred_{nm}_test_train.json"
    if os.path.exists(f):
        out["train"][nm] = json.load(open(f))["selected"]

rand_p, orc_p = float(p.mean()), float(p.max(1).mean())
out["bo6_p"] = {q: float(p[ar, v.argmax(1)].mean()) for q, v in S.items()}
out["bo6_eff"] = {q: (v - rand_p) / (orc_p - rand_p) for q, v in out["bo6_p"].items()}
print("best-of-6 p:", {q: round(v, 4) for q, v in out["bo6_p"].items()})

splits = list(M.splits(100))
res = {}
for alpha in ALPHAS:
    for q, v in S.items():
        k = v.argmax(1)
        s, loss = v[ar, k], 1 - p[ar, k]
        for mode in ("ltt", "crc"):
            r, d, u, cd = [], [], [], []
            for cal, te, _ in splits:
                g = s[te] > M.thresholds(s, loss, cal, te, alpha, mode=mode, name=q)
                lt = loss[te]
                r.append(np.mean(g * lt))
                d.append(g.mean())
                u.append(np.mean(np.where(g, 1 - lt, 0.5)))
                cd.append(np.sum(g * lt) / max(g.sum(), 1))
            res[f"{alpha}|{q}|{mode}"] = {"risk": [float(np.mean(r)), float(np.std(r))],
                                         "viol": float(np.mean(np.array(r) > alpha)), "deploy": float(np.mean(d)),
                                         "utility": float(np.mean(u)), "cond_dissat": float(np.mean(cd))}
            if q in ("proxyonly", "noafine"):
                vv = res[f"{alpha}|{q}|{mode}"]
                print(f"  {alpha} {q:9s} {mode} risk={vv['risk'][0]:.3f} viol={vv['viol']:.2f} dep={vv['deploy']:.3f} "
                      f"util={vv['utility']:.3f} cond={vv['cond_dissat']:.3f}", flush=True)
out["calibration"] = res

# content-level paired bootstrap, same scheme and seed as review_analyses.py
rng = np.random.default_rng(7)
NB = 300
pairs = [(a, b) for a in ("proxyonly", "noafine") if a in S for b in ("afine", "clipiqa", "hcbon")]
sel_k = {q: v.argmax(1) for q, v in S.items()}
boot = {}
for alpha in ALPHAS:
    dd = {f"{a}-{b}": {"deploy": [], "utility": []} for a, b in pairs}
    for _ in range(NB):
        idx = rng.integers(0, C, C)
        perm = rng.permutation(C)
        cal, te = idx[perm[: C // 2]], idx[perm[C // 2:]]
        gd, gu = {}, {}
        for q in {x for pr_ in pairs for x in pr_}:
            k = sel_k[q]
            s, loss = S[q][ar, k], 1 - p[ar, k]
            g = s[te] > M.thresholds(s, loss, cal, te, alpha, name=q)
            gd[q], gu[q] = g.mean(), np.mean(np.where(g, 1 - loss[te], 0.5))
        for a, b in pairs:
            dd[f"{a}-{b}"]["deploy"].append(gd[a] - gd[b])
            dd[f"{a}-{b}"]["utility"].append(gu[a] - gu[b])
    boot[str(alpha)] = {kk: {m: [float(np.mean(x)), float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975)),
                                 float(np.mean(np.array(x) > 0))] for m, x in vv.items()} for kk, vv in dd.items()}
    print("bootstrap alpha", alpha, {kk: [round(100 * z, 2) for z in vv["deploy"][:3]] for kk, vv in boot[str(alpha)].items()},
          flush=True)
bp = {}
for a, b in pairs:
    df = p[ar, sel_k[a]] - p[ar, sel_k[b]]
    bs = df[rng.integers(0, C, (2000, C))].mean(1)
    bp[f"{a}-{b}"] = [float(df.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
boot["bo6_p_diff"] = bp
out["bootstrap"] = boot
print("bo6 diff:", bp)
json.dump(out, open(W + "noafine_analyses.json", "w"), indent=1)
