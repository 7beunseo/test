# Data format

OpportunityChoice and ERPR use integer item IDs, primary and secondary category IDs, readers' past clicked item IDs, and binary outcomes for offered items. A slate is the set of items offered together at one impression. The package includes a synthetic example and expects you to provide any real dataset according to its license.

```sh
python data.py demo --out ./demo_data
```

The command generates `catalog.npz`, `fit.npz`, `valid.npz`, `test.npz`, and `test_outcomes.npz`. The example has 512 FIT slates, 128 VALID slates, and 128 TEST slates with disjoint readers. It exercises the interface and has no benchmark meaning.

## Catalog

| Array | Shape | Contents |
| --- | --- | --- |
| `item_category` | `(I,)` | Primary category for each item |
| `item_subcategory` | `(I,)` | Secondary category for each item |

Use one shared catalog across splits. Array indices are item IDs, with item ID `0` reserved for padding. Both values at row `0` must be `0`. Category `0` means unknown. For example, keep a known primary category even when its secondary category is unknown. Use compact integer category IDs. Secondary IDs may be reused under different primary categories because ERPR estimates opportunities for primary–secondary pairs.

## Candidate panels

Let `S` be the number of slates, `N` the total candidate rows, and `H` the fixed history width for one panel.

| Array | Shape | Contents |
| --- | --- | --- |
| `items` | `(N,)` | Positive item IDs flattened in original per-slate order |
| `offsets` | `(S+1,)` | Strictly increasing boundaries starting at `0` and ending at `N` |
| `users` | `(S,)` | Nonnegative reader IDs, kept consistent across splits |
| `history` | `(S,H)` | Causal clicked item IDs, with `0` for padding |
| `labels` | `(N,)` | Binary outcomes in candidate order, present in FIT and VALID |

The group for slate `s` is `items[offsets[s]:offsets[s+1]]`. Each slate has at least one candidate. Each history has at least one column. Use zeros for missing history and keep the remaining clicks in time order, oldest first. Entirely empty histories may be represented by all zeros. The loader preserves stored positions. Use the same padding convention and width across splits when constructing panels, preferably following the data preparation protocol you are reproducing. Multiple clicks and repeated offered item occurrences can be represented. Candidate IDs and nonzero history IDs must index the shared catalog.

Convert timestamped logs into impression slates before packing. For each impression, use only the reader's clicks from before that impression when forming its history. Use a deterministic chronological split or a documented held-out reader design. The item embedding vocabulary comes from items seen in FIT offers or FIT click histories. OpportunityChoice uses the candidate occurrences in each supplied slate to compute category opportunities. The earlier ERPR child opportunity table uses only labeled FIT impressions. Use VALID to choose the model checkpoint.

```python
import numpy as np

from data import load_catalog, load_panel, numeric_inputs, validate_panel_catalog

# `items`, `offsets`, `users`, `history`, and `labels` are packed NumPy arrays.
np.savez_compressed("fit.npz", items=items, offsets=offsets, users=users,
                    history=history, labels=labels)
catalog = load_catalog("catalog.npz")
fit = load_panel("fit.npz")
valid = load_panel("valid.npz")
validate_panel_catalog(valid, catalog)
model_inputs = numeric_inputs(catalog, fit)
```

## Frozen evaluation

Keep TEST geometry and outcomes in separate files. Save an outcome archive with `labels` and the scalar Unicode `panel_sha256` defined by `data.panel_sha256`. This hash binds the outcome ordering to the exact candidate, reader, and history geometry. `load_panel(path, require_labels=False)` reads only the four geometry arrays. `load_labels` verifies the binding before reading the label array.

```python
from data import Ranking, load_labels, load_panel, panel_sha256

test = load_panel("test.npz", require_labels=False)

# The dataset packer saves outcomes separately with the geometry binding.
# np.savez_compressed("test_outcomes.npz", labels=test_labels,
#                     panel_sha256=panel_sha256(test))

# Evaluate after finalizing predictions for all comparison methods.
labels = load_labels("test_outcomes.npz", test)
metrics = Ranking(test, labels).measure(frozen_scores)
```

The four metrics average over slates containing at least one positive and one negative. AUC assigns half credit for ties. MRR averages the reciprocal ranks of all clicked items within each slate. NDCG@5 and NDCG@10 use binary gains and a log₂ rank discount. MRR and NDCG preserve original candidate order when scores tie.
