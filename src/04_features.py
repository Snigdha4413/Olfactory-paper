"""Compute and cache molecular feature sets, one parquet per set, indexed by CID.

  morgan        : 2048-bit Morgan fingerprint, radius 2 (ECFP4)
  rdkit_desc    : all RDKit 2D descriptors, cleaned and z-scored
  openpom_emb   : openpom MPNN penultimate-layer embedding     -> made by 04b_openpom_features.py
  openpom_pred  : openpom 138 predicted odor-label probabilities -> made by 04b_openpom_features.py
"""
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from config import PROC, FEAT

RDLogger.DisableLog("rdApp.*")
mol = pd.read_csv(PROC / "molecules.csv").dropna(subset=["canonical_smiles"])
mols = [Chem.MolFromSmiles(s) for s in mol.canonical_smiles]

# Morgan
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fp = np.array([gen.GetFingerprintAsNumPy(m) for m in mols], dtype=np.uint8)
pd.DataFrame(fp, index=mol.CID, columns=[f"m{i}" for i in range(fp.shape[1])]).to_parquet(FEAT / "morgan.parquet")

# RDKit descriptors
names = [n for n, _ in Descriptors.descList]
X = pd.DataFrame([Descriptors.CalcMolDescriptors(m) for m in mols], index=mol.CID)[names]
X = X.replace([np.inf, -np.inf], np.nan).astype(float)
X = X.loc[:, X.isna().mean() < 0.05]
X = X.fillna(X.median())
X = X.loc[:, X.std() > 1e-8]
X = X.clip(X.quantile(0.005), X.quantile(0.995), axis=1)   # tame extreme values before scaling
# NOTE: scaling over all molecules is fine for the no-training (Level 1) analysis.
# For trained models, refit the scaler inside each training fold.
X = X.loc[:, X.std() > 1e-8]                               # clipping can make a column constant
X = (X - X.mean()) / X.std()
X.to_parquet(FEAT / "rdkit_desc.parquet")

print(f"morgan: {fp.shape}  rdkit_desc: {X.shape}  (molecules: {len(mol)})")
