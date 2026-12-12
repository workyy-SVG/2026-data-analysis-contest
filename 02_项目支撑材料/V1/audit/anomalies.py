"""Match decomposition flags to category-specific historical feedback and events."""
from pathlib import Path

import pandas as pd

here = Path(__file__).resolve().parent
components = pd.read_csv(here.parent / "response" / "components.csv")
features = pd.read_csv(here / "features.csv", keep_default_na=False).rename(columns={"origin":"month"})
flagged = components[components.robust_z.abs() > 3.5]
matched = flagged.merge(features, on=["month","category"], validate="one_to_one")
assert len(flagged) == len(matched)
assert features.record_count.sum() == 404
matched[["month","category","robust_z","active_ids","record_count"]].sort_values(
    ["month","category"]).to_csv(here / "anomalies.csv",index=False,encoding="utf-8-sig")
