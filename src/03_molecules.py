"""One table of every molecule used anywhere, with RDKit-canonical SMILES.

Also reports overlap with the openpom GS-LF training set (a leakage question reviewers will ask).
"""
import pandas as pd
from rdkit import Chem, RDLogger
from config import OLFBOOST, OPENPOM, KELLER, PROC

RDLogger.DisableLog("rdApp.*")


def canon(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return Chem.MolToSmiles(m) if m else None


mix_smi = pd.read_csv(OLFBOOST / "odor-pair-model/CID_SMILES.csv")[["CID", "Canonical SMILES"]]
mix_smi.columns = ["CID", "SMILES"]
mixtures = pd.read_csv(PROC / "mixtures.csv")
mix_cids = {int(c) for s in mixtures.CIDs for c in s.split(";")}
mix_smi = mix_smi[mix_smi.CID.isin(mix_cids)].assign(in_mixtures=True)

kel = pd.read_csv(KELLER / "molecules.csv")[["CID", "CanonicalSMILES"]]
kel.columns = ["CID", "SMILES"]
kel = kel.assign(in_keller=True)

mol = pd.concat([mix_smi, kel]).groupby("CID", as_index=False).agg(
    SMILES=("SMILES", "first"), in_mixtures=("in_mixtures", "any"), in_keller=("in_keller", "any"))
mol["canonical_smiles"] = mol.SMILES.map(canon)

gslf = pd.read_csv(OPENPOM / "openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv")
gslf_set = set(gslf.nonStereoSMILES.map(canon).dropna())
mol["in_gslf"] = mol.canonical_smiles.isin(gslf_set)

bad = mol.canonical_smiles.isna().sum()
mol.to_csv(PROC / "molecules.csv", index=False)
dups = mol[mol.canonical_smiles.duplicated(keep=False) & mol.canonical_smiles.notna()]

print(f"molecules: {len(mol)}  unparseable: {bad}  duplicate SMILES under different CIDs: {len(dups)}")
for col in ("in_mixtures", "in_keller"):
    sub = mol[mol[col]]
    print(f"{col}: {len(sub)} molecules, {sub.in_gslf.sum()} ({sub.in_gslf.mean():.0%}) also in GS-LF training set")
if len(dups):
    print(dups[["CID", "canonical_smiles"]].to_string(index=False))
