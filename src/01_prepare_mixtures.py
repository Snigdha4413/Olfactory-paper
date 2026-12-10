"""Build mixtures.csv and pairs.csv from the DREAM 2024 mixture challenge files.

Uses the challenge's original training and leaderboard pair files (826 labelled pairs).
The hidden test-set labels are not public, so the test set is not used.
"""
import numpy as np
import pandas as pd
from config import OLFBOOST, PROC

defs = pd.read_csv(OLFBOOST / "data/raw/mixtures/Mixure_Definitions_Training_set_VS2.csv")
smiles = pd.read_csv(OLFBOOST / "odor-pair-model/CID_SMILES.csv")[["CID", "Canonical SMILES"]]
smiles.columns = ["CID", "SMILES"]

# --- mixtures ---
cid_cols = defs.columns[2:]
rows = []
for _, r in defs.iterrows():
    cids = sorted({int(c) for c in pd.to_numeric(r[cid_cols], errors="coerce").dropna() if int(c) != 0})
    rows.append({"dataset": r["Dataset"], "mixture_id": int(r["Mixture Label"]),
                 "n_components": len(cids), "CIDs": ";".join(map(str, cids))})
mix = pd.DataFrame(rows)
mix = mix[mix.dataset != "Test"]
mix.to_csv(PROC / "mixtures.csv", index=False)

# --- pairs ---
tr = pd.read_csv(OLFBOOST / "data/raw/forms/TrainingData_mixturedist.csv").assign(source="train")
lb = pd.read_csv(OLFBOOST / "data/raw/forms/LeaderboardData_mixturedist.csv").assign(source="leaderboard")
pairs = pd.concat([tr, lb], ignore_index=True)
pairs.columns = ["dataset", "mix_A", "mix_B", "distance", "source"]

lookup = {(d, m): set(map(int, c.split(";"))) for d, m, c in zip(mix.dataset, mix.mixture_id, mix.CIDs)}
pairs["study"] = pairs.dataset.str.replace(r"\s*\d+$", "", regex=True)  # Snitz 1 -> Snitz
pairs["n_A"] = [len(lookup[(d, a)]) for d, a in zip(pairs.dataset, pairs.mix_A)]
pairs["n_B"] = [len(lookup[(d, b)]) for d, b in zip(pairs.dataset, pairs.mix_B)]
pairs["n_shared"] = [len(lookup[(d, a)] & lookup[(d, b)]) for d, a, b in zip(pairs.dataset, pairs.mix_A, pairs.mix_B)]
pairs["n_union"] = [len(lookup[(d, a)] | lookup[(d, b)]) for d, a, b in zip(pairs.dataset, pairs.mix_A, pairs.mix_B)]
pairs["n_max"] = pairs[["n_A", "n_B"]].max(axis=1)
# --- merge repeated measurements of the same pair (same component sets), which the challenge
#     files list more than once (all 46 leaderboard pairs repeat training pairs; Ravia 4/5 overlap) ---
pairs["key_A"] = [";".join(map(str, sorted(lookup[(d, a)]))) for d, a in zip(pairs.dataset, pairs.mix_A)]
pairs["key_B"] = [";".join(map(str, sorted(lookup[(d, b)]))) for d, b in zip(pairs.dataset, pairs.mix_B)]
pairs["pair_key"] = ["|".join(sorted([a, b])) for a, b in zip(pairs.key_A, pairs.key_B)]
pairs.to_csv(PROC / "pairs_raw.csv", index=False)
# test-retest of repeated pairs (mixture-level noise ceiling): first vs second measurement
rep = pairs[pairs.pair_key.duplicated(keep=False)].groupby("pair_key").distance.apply(list)
rep = rep[rep.map(len) >= 2]
a, b = np.array([v[0] for v in rep]), np.array([v[1] for v in rep])
print(f"repeated pairs: {len(rep)}  test-retest r = {np.corrcoef(a, b)[0, 1]:.3f}  mean |diff| = {np.abs(a - b).mean():.3f}")
agg = {c: "first" for c in pairs.columns if c not in ("distance", "pair_key")}
agg["distance"] = "mean"
pairs = pairs.groupby("pair_key", as_index=False).agg({**agg, "dataset": "first"}).assign(
    n_measurements=pairs.groupby("pair_key").size().values)
pairs.to_csv(PROC / "pairs.csv", index=False)

# --- checks ---
all_cids = set().union(*lookup.values())
missing = all_cids - set(smiles.CID)
assert not missing, f"CIDs without SMILES: {sorted(missing)[:10]}"
assert pairs.distance.between(0, 1).all()
print(f"mixtures: {len(mix)}  pairs: {len(pairs)}  molecules: {len(all_cids)}")
print(pairs.groupby("dataset").agg(pairs=("distance", "size"), mean_dist=("distance", "mean"),
                                    min_n=("n_max", "min"), max_n=("n_max", "max")))
