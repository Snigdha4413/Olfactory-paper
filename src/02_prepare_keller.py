"""Build a long table of Keller & Vosshall 2016 ratings.

Output columns: subject, CID, stimulus, dilution ('high'/'low'), concentration,
descriptor, rating, replicate (0 = first presentation, 1 = repeat).
"""
import pandas as pd
from config import KELLER, PROC

b = pd.read_csv(KELLER / "behavior.csv", usecols=["Stimulus", "Subject", "MeasurementValue", "Value"])
stim = pd.read_csv(KELLER / "stimuli.csv")[["Stimulus", "CIDs", "Concentration"]]
stim = stim.rename(columns={"CIDs": "CID"})
# two stimuli list a CAS number instead of a CID; map them through molecules.csv
cas2cid = pd.read_csv(KELLER / "molecules.csv").set_index("CAS").CID.to_dict()
stim["CID"] = [int(c) if str(c).isdigit() else int(cas2cid[c]) for c in stim.CID]
# each molecule has exactly two stimuli; label the stronger one 'high'
stim["dilution"] = stim.groupby("CID").Concentration.rank(method="first").map({1.0: "low", 2.0: "high"})

rename = {"HOW STRONG IS THE SMELL?": "INTENSITY", "HOW PLEASANT IS THE SMELL?": "PLEASANTNESS",
          "HOW FAMILIAR IS THE SMELL?": "FAMILIARITY", "AMMONIA/URINOUS": "AMMONIA"}
skip = {"CAN OR CAN'T SMELL", "KNOW OR DON'T KNOW THE SMELL", "THE ODOR IS:"}
b = b[~b.MeasurementValue.isin(skip)].copy()
b["descriptor"] = b.MeasurementValue.replace(rename)
# rows appear in presentation order, so a second occurrence is the replicate
b["replicate"] = b.groupby(["Stimulus", "Subject", "descriptor"]).cumcount()
b["rating"] = pd.to_numeric(b.Value, errors="coerce")

df = (b.merge(stim, on="Stimulus")
       .rename(columns={"Subject": "subject", "Stimulus": "stimulus", "Concentration": "concentration"})
       [["subject", "CID", "stimulus", "dilution", "concentration", "descriptor", "rating", "replicate"]])
df.to_parquet(PROC / "keller_long.parquet", index=False)

# population means (first presentation only) per molecule x dilution x descriptor
pop = (df[df.replicate == 0].groupby(["CID", "dilution", "descriptor"]).rating
         .agg(["mean", "count"]).reset_index())
pop.to_csv(PROC / "keller_population_means.csv", index=False)

print(f"rows: {len(df):,}  subjects: {df.subject.nunique()}  molecules: {df.CID.nunique()}  "
      f"stimuli: {df.stimulus.nunique()}  descriptors: {df.descriptor.nunique()}")
print(f"replicated stimuli: {df[df.replicate == 1].stimulus.nunique()}")
print(f"missing ratings: {df.rating.isna().mean():.1%}")
