"""Check that the frozen test list was not changed, and that no test pair is in training."""
import hashlib
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent
EXPECTED = "c90b89cf34ddb8801b04e5f54ecc5c35c59af038d3406ddb6b077c0ec1b8e430"

actual = hashlib.sha256((DATA / "frozen_test_set.csv").read_bytes()).hexdigest()
frozen = set(pd.read_csv(DATA / "frozen_test_set.csv")["pair_id"])
splits = pd.read_csv(DATA / "data_splits.csv")
assert actual == EXPECTED, f"Hash changed: {actual}"
assert frozen == set(splits.loc[splits["split"] == "test", "pair_id"]), "Test lists differ"
assert splits["pair_id"].is_unique, "A pair appears in two splits"
print("SHA-256 OK:", actual)
print("Test pairs:", ", ".join(sorted(frozen, key=lambda s: int(s[1:]))))
