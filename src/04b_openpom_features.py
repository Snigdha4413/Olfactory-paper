"""Train openpom on GS-LF and export embeddings + predicted label probabilities for our molecules.

RUN THIS IN GOOGLE COLAB WITH A GPU (Runtime > Change runtime type > T4 GPU).
openpom needs DGL + DeepChem + PyTorch, which install cleanly on Colab. This script
was NOT run in the environment that built the rest of the repo, so check its output.

Colab setup (one cell):
    !git clone <your copy of this repo> olfactory-paper && cd olfactory-paper
    !pip install -q deepchem openpom
    !pip install -q dgl -f https://data.dgl.ai/wheels/torch-2.4/cu124/repo.html   # match Colab's torch/CUDA
    !bash src/00_download.sh && python src/01_prepare_mixtures.py && python src/03_molecules.py

Then:
    !python src/04b_openpom_features.py                 # standard: train on all of GS-LF
    !python src/04b_openpom_features.py --exclude-eval  # leakage-safe: drop our evaluation molecules from training

Run both. Comparing them answers "is openpom only good because it has seen these molecules?"
(~98% of the mixture and Keller molecules are in GS-LF).

Outputs (features/):
    openpom_emb[_noleak].parquet   256-d penultimate-layer embedding
    openpom_pred[_noleak].parquet  138 predicted odor-label probabilities
"""
import argparse
import numpy as np
import pandas as pd
import deepchem as dc
import torch
from rdkit import Chem
from openpom.feat.graph_featurizer import GraphFeaturizer, GraphConvConstants
from openpom.utils.data_utils import get_class_imbalance_ratio, IterativeStratifiedSplitter
from openpom.models.mpnn_pom import MPNNPOMModel
from config import OPENPOM, PROC, FEAT, SEED

ap = argparse.ArgumentParser()
ap.add_argument("--exclude-eval", action="store_true", help="remove mixture/Keller molecules from training")
ap.add_argument("--epochs", type=int, default=60)
args = ap.parse_args()
suffix = "_noleak" if args.exclude_eval else ""
np.random.seed(SEED); torch.manual_seed(SEED)

gslf = pd.read_csv(OPENPOM / "openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv")
TASKS = [c for c in gslf.columns if c not in ("nonStereoSMILES", "descriptors")]
assert len(TASKS) == 138, len(TASKS)

mol = pd.read_csv(PROC / "molecules.csv").dropna(subset=["canonical_smiles"])
if args.exclude_eval:
    canon = gslf.nonStereoSMILES.map(lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s)))
    gslf = gslf[~canon.isin(set(mol.canonical_smiles))]
    print(f"leakage-safe training set: {len(gslf)} molecules")
train_csv = PROC / f"gslf_train{suffix}.csv"
gslf.to_csv(train_csv, index=False)

feat = GraphFeaturizer()
data = dc.data.CSVLoader(tasks=TASKS, feature_field="nonStereoSMILES", featurizer=feat).create_dataset([str(train_csv)])
train, valid, test = IterativeStratifiedSplitter(order=2).train_valid_test_split(data, 0.8, 0.1, 0.1)

model = MPNNPOMModel(
    n_tasks=len(TASKS), batch_size=128,
    learning_rate=dc.models.optimizers.ExponentialDecay(initial_rate=0.001, decay_rate=0.5, decay_steps=32 * 15, staircase=True),
    class_imbalance_ratio=get_class_imbalance_ratio(train), loss_aggr_type="sum",
    node_out_feats=100, edge_hidden_feats=75, edge_out_feats=100, num_step_message_passing=5,
    mpnn_residual=True, message_aggregator_type="sum", mode="classification",
    number_atom_features=GraphConvConstants.ATOM_FDIM, number_bond_features=GraphConvConstants.BOND_FDIM,
    n_classes=1, readout_type="set2set", num_step_set2set=3, num_layer_set2set=2,
    ffn_hidden_list=[392, 392], ffn_embeddings=256, ffn_activation="relu", ffn_dropout_p=0.12,
    ffn_dropout_at_input_no_act=False, weight_decay=1e-5, self_loop=False, optimizer_name="adam",
    log_frequency=32, model_dir=str(FEAT / f"openpom_model{suffix}"),
    device_name="cuda" if torch.cuda.is_available() else "cpu")

metric = dc.metrics.Metric(dc.metrics.roc_auc_score)
best, best_epoch = -1, 0
for epoch in range(1, args.epochs + 1):
    model.fit(train, nb_epoch=1, max_checkpoints_to_keep=1, restore=epoch > 1)
    v = model.evaluate(valid, [metric])["roc_auc_score"]
    if v > best:
        best, best_epoch = v, epoch
        model.save_checkpoint(model_dir=str(FEAT / f"openpom_best{suffix}"))
    if epoch % 5 == 0:
        print(f"epoch {epoch}: valid AUROC {v:.4f} (best {best:.4f} @ {best_epoch})")
model.restore(model_dir=str(FEAT / f"openpom_best{suffix}"))
test_auc = model.evaluate(test, [metric])["roc_auc_score"]
print(f"best epoch {best_epoch}; test AUROC {test_auc:.4f}  (openpom README reports ~0.89 for a 10-model ensemble)")

# --- export for our molecules ---
X = feat.featurize(mol.canonical_smiles.tolist())
ok = np.array([hasattr(x, "node_features") for x in X])
ds = dc.data.NumpyDataset(X=X[ok], ids=mol.CID.values[ok])
emb = model.predict_embedding(ds)
pred = model.predict(ds).reshape(len(ds), -1)
pd.DataFrame(emb, index=pd.Index(ds.ids, name="CID"), columns=[f"e{i}" for i in range(emb.shape[1])]).to_parquet(FEAT / f"openpom_emb{suffix}.parquet")
pd.DataFrame(pred, index=pd.Index(ds.ids, name="CID"), columns=TASKS).to_parquet(FEAT / f"openpom_pred{suffix}.parquet")
pd.DataFrame([{"variant": suffix or "standard", "best_epoch": best_epoch, "valid_auroc": best,
               "test_auroc": test_auc, "n_train": len(train), "n_exported": int(ok.sum())}]).to_csv(
    FEAT / f"openpom_training_log{suffix}.csv", index=False)
print(f"exported {ok.sum()}/{len(mol)} molecules; embedding dim {emb.shape[1]}")
