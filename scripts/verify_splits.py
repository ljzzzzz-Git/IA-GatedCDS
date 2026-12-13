"""Compare the published, response-free assignments against regenerated paper splits."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_features import make_grouped_splits

SPLITS = Path(__file__).resolve().parents[1] / "splits"


def verify(records):
    records = records.sort_values("response_row_id").reset_index(drop=True)
    if not np.array_equal(records.response_row_id.to_numpy(), np.arange(179364)):
        raise ValueError("Expected each paper response_row_id from 0 to 179363 exactly once")
    manifest = pd.read_csv(SPLITS / "manifest.csv").set_index(["setting", "fold"])
    for setting in ("mixed_set", "cell_blind", "drug_blind"):
        saved = pd.read_csv(SPLITS / f"{setting}.csv.gz").to_numpy()
        if saved.shape != (len(records), 5) or not ((saved == 2).sum(axis=1) == 1).all():
            raise ValueError(f"Invalid outer coverage in {setting}")
        for fold, parts in enumerate(make_grouped_splits(records, setting)):
            row = manifest.loc[setting, fold]
            for code, (role, indices) in enumerate(zip(("train", "valid", "test"), parts)):
                digest = hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest()
                if (len(indices) != row[role] or digest != row[role + "_sha256"]
                        or not np.array_equal(indices, np.flatnonzero(saved[:, fold] == code))):
                    raise ValueError(f"Partition mismatch: {setting}, fold {fold}, {role}")
        print(f"{setting}: all five folds match the reference partitions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    verify(pd.read_csv(args.records, usecols=["response_row_id", "sanger_model_id", "drug_name"]))
