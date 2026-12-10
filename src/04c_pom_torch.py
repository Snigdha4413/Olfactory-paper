"""POM-style graph neural network in plain PyTorch (no DGL / DeepChem needed).

Re-implements the architecture of the Principal Odor Map (Lee et al. 2023, Science) as
replicated by openpom, trained on the same GS-LF data (4,983 molecules, 138 odor labels):
  - edge-conditioned message passing, 5 steps, residual + GRU update, sum aggregation
  - graph readout (sum + mean + max pooling; openpom uses set2set, a deliberate simplification)
  - FFN 392 -> 392 -> 256 (the 256-d layer is the "odor embedding") -> 138 sigmoid outputs
  - BCE loss weighted for class imbalance, Adam, early stopping on validation macro-AUROC

Usage:
    python 04c_pom_torch.py                 # train on all of GS-LF
    python 04c_pom_torch.py --exclude-eval  # leakage-safe: drop mixture/Keller molecules from training
Outputs (features/): pom_emb[_noleak].parquet, pom_pred[_noleak].parquet, pom_training_log[_noleak].csv
Runs on CPU (~10-20 min) or GPU.
"""
import argparse
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem, RDLogger
from sklearn.metrics import roc_auc_score
from config import OPENPOM, PROC, FEAT, SEED

RDLogger.DisableLog("rdApp.*")
ap = argparse.ArgumentParser()
ap.add_argument("--exclude-eval", action="store_true")
ap.add_argument("--epochs", type=int, default=80)
ap.add_argument("--patience", type=int, default=15)
ap.add_argument("--seed", type=int, default=SEED)
ap.add_argument("--stratified", action="store_true", help="iterative multilabel-stratified 80/10/10 split (as openpom)")
args = ap.parse_args()
suffix = ("_noleak" if args.exclude_eval else "") + (f"_s{args.seed}" if args.seed != SEED else "") + ("_strat" if args.stratified else "")
torch.manual_seed(args.seed); np.random.seed(args.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- featurisation ----------------
ATOMS = [6, 7, 8, 9, 15, 16, 17, 35, 53, 14, 5, 34]
HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3,
       Chem.HybridizationType.SP3D, Chem.HybridizationType.SP3D2]
BONDS = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]


def onehot(x, choices):
    v = [0] * (len(choices) + 1)
    v[choices.index(x) if x in choices else -1] = 1
    return v


def atom_f(a):
    return (onehot(a.GetAtomicNum(), ATOMS) + onehot(a.GetDegree(), [0, 1, 2, 3, 4, 5]) +
            onehot(a.GetFormalCharge(), [-1, 0, 1]) + onehot(a.GetTotalNumHs(), [0, 1, 2, 3, 4]) +
            onehot(a.GetHybridization(), HYB) + [int(a.GetIsAromatic()), int(a.IsInRing()), a.GetMass() / 100])


def bond_f(b):
    return onehot(b.GetBondType(), BONDS) + [int(b.GetIsConjugated()), int(b.IsInRing())]


def graph(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None or m.GetNumAtoms() == 0:
        return None
    x = torch.tensor([atom_f(a) for a in m.GetAtoms()], dtype=torch.float32)
    src, dst, e = [], [], []
    for b in m.GetBonds():
        i, j, f = b.GetBeginAtomIdx(), b.GetEndAtomIdx(), bond_f(b)
        src += [i, j]; dst += [j, i]; e += [f, f]
    ei = torch.tensor([src, dst], dtype=torch.long).reshape(2, -1)
    ea = torch.tensor(e, dtype=torch.float32).reshape(-1, len(BONDS) + 3)
    return x, ei, ea


def collate(gs):
    xs, eis, eas, batch, off = [], [], [], [], 0
    for k, (x, ei, ea) in enumerate(gs):
        xs.append(x); eis.append(ei + off); eas.append(ea)
        batch.append(torch.full((len(x),), k, dtype=torch.long)); off += len(x)
    return torch.cat(xs), torch.cat(eis, 1), torch.cat(eas), torch.cat(batch), len(gs)


# ---------------- model ----------------
class POM(nn.Module):
    def __init__(self, n_atom, n_bond, n_tasks, h=100, steps=5, emb=256, drop=0.12):
        super().__init__()
        self.inp = nn.Linear(n_atom, h)
        self.edge_net = nn.Sequential(nn.Linear(n_bond, 75), nn.ReLU(), nn.Linear(75, h * h))
        self.gru = nn.GRUCell(h, h)
        self.steps, self.h = steps, h
        self.ffn = nn.Sequential(nn.Linear(3 * h, 392), nn.ReLU(), nn.Dropout(drop),
                                 nn.Linear(392, 392), nn.ReLU(), nn.Dropout(drop),
                                 nn.Linear(392, emb), nn.ReLU())
        self.out = nn.Linear(emb, n_tasks)

    def embed(self, x, ei, ea, batch, n):
        h = torch.relu(self.inp(x))
        W = self.edge_net(ea).view(-1, self.h, self.h)           # edge-conditioned weights
        for _ in range(self.steps):
            msg = torch.bmm(W, h[ei[0]].unsqueeze(-1)).squeeze(-1)
            agg = torch.zeros_like(h).index_add_(0, ei[1], msg)
            h = self.gru(agg, h) + h                              # residual
        s = torch.zeros(n, self.h, device=h.device).index_add_(0, batch, h)
        cnt = torch.zeros(n, device=h.device).index_add_(0, batch, torch.ones_like(batch, dtype=torch.float)).clamp(min=1)
        mx = torch.full((n, self.h), -1e9, device=h.device).index_reduce_(0, batch, h, "amax")
        return self.ffn(torch.cat([s, s / cnt[:, None], mx], 1))

    def forward(self, *g):
        return self.out(self.embed(*g))


# ---------------- data ----------------
gslf = pd.read_csv(OPENPOM / "openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv")
TASKS = [c for c in gslf.columns if c not in ("nonStereoSMILES", "descriptors")]
mol = pd.read_csv(PROC / "molecules.csv").dropna(subset=["canonical_smiles"])
canon = gslf.nonStereoSMILES.map(lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) else None)
if args.exclude_eval:
    gslf = gslf[~canon.isin(set(mol.canonical_smiles))].reset_index(drop=True)
graphs = [graph(s) for s in gslf.nonStereoSMILES]
keep = [g is not None for g in graphs]
graphs = [g for g in graphs if g is not None]
Y = torch.tensor(gslf.loc[keep, TASKS].values, dtype=torch.float32)

rng = np.random.default_rng(args.seed)
if args.stratified:
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
    Yn = Y.numpy()
    rest, te = next(MultilabelStratifiedShuffleSplit(1, test_size=0.1, random_state=args.seed).split(Yn, Yn))
    tr_i, va_i = next(MultilabelStratifiedShuffleSplit(1, test_size=1 / 9, random_state=args.seed).split(Yn[rest], Yn[rest]))
    tr, va = rest[tr_i], rest[va_i]
else:
    idx = rng.permutation(len(graphs))
    n_te = n_va = len(idx) // 10
    te, va, tr = idx[:n_te], idx[n_te:n_te + n_va], idx[n_te + n_va:]
pos = Y[tr].sum(0)
pos_weight = ((len(tr) - pos) / pos.clamp(min=1)).clamp(max=50).to(dev)

model = POM(graphs[0][0].shape[1], graphs[0][2].shape[1] if len(graphs[0][2]) else len(BONDS) + 3, len(TASKS)).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=15, gamma=0.5)
lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def run(ids, train=False, bs=128):
    model.train(train)
    outs = []
    order = rng.permutation(ids) if train else ids
    for i in range(0, len(order), bs):
        b = order[i:i + bs]
        x, ei, ea, batch, n = collate([graphs[j] for j in b])
        args_ = (x.to(dev), ei.to(dev), ea.to(dev), batch.to(dev), n)
        if train:
            opt.zero_grad(); loss = lossf(model(*args_), Y[b].to(dev)); loss.backward(); opt.step()
        else:
            with torch.no_grad():
                outs.append(torch.sigmoid(model(*args_)).cpu())
    return None if train else torch.cat(outs).numpy()


def macro_auc(ids):
    p, y = run(ids), Y[ids].numpy()
    cols = [k for k in range(y.shape[1]) if 0 < y[:, k].sum() < len(y)]
    return float(np.mean([roc_auc_score(y[:, k], p[:, k]) for k in cols]))


print(f"training on {len(tr)} molecules ({'leakage-safe' if args.exclude_eval else 'standard'}), device {dev}")
best, best_ep, state, t0 = -1, 0, None, time.time()
for ep in range(1, args.epochs + 1):
    run(tr, train=True); sched.step()
    v = macro_auc(va)
    if v > best:
        best, best_ep, state = v, ep, {k: t.clone() for k, t in model.state_dict().items()}
    if ep % 5 == 0:
        print(f"epoch {ep}: valid AUROC {v:.4f} (best {best:.4f} @ {best_ep})  {time.time() - t0:.0f}s", flush=True)
    if ep - best_ep >= args.patience:
        break
model.load_state_dict(state)
test_auc = macro_auc(te)
print(f"best epoch {best_ep}; test macro-AUROC {test_auc:.4f} (openpom single model ~0.88)")

# ---------------- export ----------------
mg = [graph(s) for s in mol.canonical_smiles]
ok = [g is not None for g in mg]
model.eval()
with torch.no_grad():
    x, ei, ea, batch, n = collate([g for g in mg if g is not None])
    e = model.embed(x.to(dev), ei.to(dev), ea.to(dev), batch.to(dev), n)
    p = torch.sigmoid(model.out(e))
cids = pd.Index(mol.CID.values[ok], name="CID")
pd.DataFrame(e.cpu().numpy(), index=cids, columns=[f"e{i}" for i in range(e.shape[1])]).to_parquet(FEAT / f"pom_emb{suffix}.parquet")
pd.DataFrame(p.cpu().numpy(), index=cids, columns=TASKS).to_parquet(FEAT / f"pom_pred{suffix}.parquet")
pd.DataFrame([{"variant": suffix or "standard", "n_train": len(tr), "best_epoch": best_ep, "valid_auroc": best,
               "test_auroc": test_auc, "n_exported": int(sum(ok))}]).to_csv(FEAT / f"pom_training_log{suffix}.csv", index=False)
print(f"exported {sum(ok)}/{len(mol)} molecules")
