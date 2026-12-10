"""Draft of the key RQ1 figure: correlation vs component count, per study, with shuffled baseline."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from config import RESULTS, FIGS, SIZE_LABELS

d = pd.read_csv(RESULTS / "rq1_level1_by_size.csv")
d = d[d.n_pairs >= 20]
studies = ["pooled", "Bushdid", "Ravia", "Snitz"]
colors = {"overlap": "#7f7f7f", "morgan": "#1f77b4", "rdkit_desc": "#d62728",
          "openpom_emb": "#2ca02c", "openpom_pred": "#9467bd"}

fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
for ax, s in zip(axes, studies):
    g = d[d.study == s]
    for fs, gg in g.groupby("feature_set"):
        x = [SIZE_LABELS.index(b) for b in gg.size_bin]
        c = colors.get(fs, "k")
        ax.errorbar(x, gg.pearson, yerr=[gg.pearson - gg.ci_low, gg.ci_high - gg.pearson],
                    marker="o", capsize=3, color=c, label=fs)
        if gg.shuffled_pearson.notna().any():
            ax.plot(x, gg.shuffled_pearson, ls=":", color=c, alpha=0.7)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(len(SIZE_LABELS)), SIZE_LABELS)
    ax.set_title(s); ax.set_xlabel("components (max of pair)")
axes[0].set_ylabel("Pearson r with measured distance")
axes[0].legend(fontsize=8, loc="lower right")
fig.suptitle("RQ1 Level 1: mean-of-components cosine distance (dotted = shuffled-component baseline; bins with <20 pairs hidden)", fontsize=10)
fig.tight_layout()
fig.savefig(FIGS / "fig3_rq1_by_size_draft.png", dpi=150)
print("saved", FIGS / "fig3_rq1_by_size_draft.png")
