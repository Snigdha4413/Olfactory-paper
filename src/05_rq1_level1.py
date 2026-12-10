"""RQ1, Level 1 (no training): does the mean of component vectors predict mixture distance?

For each feature set, each mixture is the mean of its components' vectors.
The predicted distance between two mixtures is the cosine distance between those means
(for z-scored descriptors this equals the Snitz et al. 2013 angle-distance ranking,
since mean and sum point in the same direction).

Baselines:
  overlap   : 1 - n_shared / n_union  (needs no chemistry at all)
  shuffled  : same mixture sizes, components replaced by random molecules (100 draws)

Outputs:
  results/rq1_level1_by_dataset.csv
  results/rq1_level1_by_size.csv      (pooled and within-study, by max(n_A, n_B))
"""
import numpy as np
import pandas as pd
from metrics import pearson, spearman, boot_ci
from config import PROC, FEAT, RESULTS, SEED, N_BOOT, SIZE_BINS, SIZE_LABELS

pairs = pd.read_csv(PROC / "pairs.csv")
mix = pd.read_csv(PROC / "mixtures.csv")
comp = {(d, m): [int(c) for c in s.split(";")] for d, m, s in zip(mix.dataset, mix.mixture_id, mix.CIDs)}
pairs["size_bin"] = pd.cut(pairs.n_max, SIZE_BINS, labels=SIZE_LABELS)

FEATURE_SETS = ["morgan", "rdkit_desc"]
FEATURE_SETS += sorted(p.stem for p in FEAT.glob("*pom_*.parquet") if not __import__("re").search(r"_s\d+$", p.stem))  # added once 04b has run


def cosine_dist(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return 1 - a @ b / (na * nb) if na and nb else np.nan


def predict(F, components):
    """Cosine distance between mean vectors for every pair."""
    cache = {}
    def vec(key):
        if key not in cache:
            ids = [c for c in components[key] if c in F.index]
            cache[key] = F.loc[ids].values.mean(axis=0)
        return cache[key]
    return np.array([cosine_dist(vec((d, a)), vec((d, b)))
                     for d, a, b in zip(pairs.dataset, pairs.mix_A, pairs.mix_B)])


preds = {"overlap": 1 - pairs.n_shared / pairs.n_union}
shuffled_r = {}
rng = np.random.default_rng(SEED)
for name in FEATURE_SETS:
    F = pd.read_parquet(FEAT / f"{name}.parquet")
    missing = {c for v in comp.values() for c in v} - set(F.index)
    if missing:
        print(f"[{name}] {len(missing)} mixture molecules lack features and are dropped: {sorted(missing)}")
    preds[name] = predict(F, comp)
    # shuffled baseline: keep every mixture's size, draw random molecules from the mixture pool
    pool = np.array(sorted({c for v in comp.values() for c in v} & set(F.index)))
    draws = []
    for _ in range(100):
        fake = {k: list(rng.choice(pool, size=len(v), replace=False)) for k, v in comp.items()}
        draws.append(predict(F, fake))
    shuffled_r[name] = draws

for k, v in preds.items():
    pairs[f"pred_{k}"] = v
pairs.to_csv(RESULTS / "rq1_level1_predictions.csv", index=False)


def evaluate(df, group_cols):
    rows = []
    for keys, g in df.groupby(group_cols, observed=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        if len(g) < 10:
            continue
        for name in preds:
            ok = g[f"pred_{name}"].notna()
            y, p = g.distance[ok].values, g[f"pred_{name}"][ok].values
            r, lo, hi = boot_ci(y, p, pearson, N_BOOT, SEED)
            rho = spearman(y, p)
            shuf = (np.nanmean([pearson(y, d[g.index[ok]]) for d in shuffled_r[name]])
                    if name in shuffled_r else np.nan)
            rows.append(dict(zip(group_cols, keys), feature_set=name, n_pairs=len(y),
                             pearson=r, ci_low=lo, ci_high=hi, spearman=rho, shuffled_pearson=shuf,
                             target_sd=y.std()))
    return pd.DataFrame(rows)


by_ds = pd.concat([evaluate(pairs.assign(all="all"), ["all"]).rename(columns={"all": "dataset"}),
                   evaluate(pairs, ["study"]).rename(columns={"study": "dataset"}),
                   evaluate(pairs[pairs.dataset != pairs.study], ["dataset"])])  # sub-datasets only
by_ds.to_csv(RESULTS / "rq1_level1_by_dataset.csv", index=False)

by_size = pd.concat([evaluate(pairs.assign(study="pooled"), ["study", "size_bin"]),
                     evaluate(pairs, ["study", "size_bin"])])
by_size.to_csv(RESULTS / "rq1_level1_by_size.csv", index=False)

pd.set_option("display.width", 200)
fmt = lambda d: d.round(3).to_string(index=False)
print("\n=== By dataset ===\n" + fmt(by_ds[["dataset", "feature_set", "n_pairs", "pearson", "ci_low", "ci_high", "shuffled_pearson"]]))
print("\n=== By component count (max of the pair) ===\n" + fmt(by_size[["study", "size_bin", "feature_set", "n_pairs", "pearson", "ci_low", "ci_high", "shuffled_pearson", "target_sd"]]))


# --- Does chemistry add anything beyond shared components and mixture size? ---
# Partial correlation of each prediction with the target, controlling for overlap and both sizes.
def partial_r(df, name):
    from numpy.linalg import lstsq
    Z = np.column_stack([np.ones(len(df)), df.n_shared / df.n_union, df.n_A, df.n_B, df.n_A * df.n_B])
    res = lambda v: v - Z @ lstsq(Z, v, rcond=None)[0]
    return pearson(res(df.distance.values), res(df[f"pred_{name}"].values))

rows = []
for study, g in [("all", pairs)] + list(pairs.groupby("study")):
    zero = g[g.n_shared == 0]
    for name in FEATURE_SETS:
        rows.append(dict(dataset=study, feature_set=name, n_pairs=len(g),
                         partial_r_given_overlap_and_size=partial_r(g, name),
                         n_zero_overlap=len(zero),
                         pearson_zero_overlap=pearson(zero.distance.values, zero[f"pred_{name}"].values)))
ctrl = pd.DataFrame(rows)
ctrl.to_csv(RESULTS / "rq1_level1_controlled.csv", index=False)
print("\n=== Beyond overlap and size ===\n" + fmt(ctrl))
