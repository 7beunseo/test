# Metadata-only ERPR

Train recommendation models from numeric item IDs, categorical IDs, and causal click histories. This repository contains the learned ERPR ranker, matched baseline implementations, and the optional masked-history pretext task. All embeddings start from scratch.

## Models and controls

- `independent_erpr` is a separately trained encoder and decoder. It uses gated fusion of numeric item and category fields, dilated causal convolutions for click history, and candidate-conditioned retrieval for ranking. All modules start from scratch.
- Its `erpr` mode lets retrieval weights contribute to a three-state posterior for the candidate's child topic, relative to the uniformly allocated FIT opportunity. The decoder scales the log ratio of the posterior prediction to its prior prediction and adds it to the candidate score. A history with zero supported evidence contributes zero. Its `base` mode keeps the same encoders and retrieval decoder.

- `naml_pool` and `nrms_pool` are NAML-style and NRMS-style history pooling adaptations with a shared numeric encoder.
- `din` and `gru4rec` are fixed-candidate adaptations of the DIN scorer and GRU4Rec history encoder.
- `erpr` adds a weighted child-topic evidence term to the learned ranking score. The alternative `erpr_fixed` uses unweighted history counts.
- `--auxiliary` applies the same two-earlier-click masked-history task to both NRMS-style Base and NRMS-style ERPR. The model predicts the known primary tag of the last past click from its strictly earlier known clicks. The auxiliary loss has weight 0.1 and the prediction head stays outside the ranking path at inference.

The ERPR reference distributes the clicked mass of each active primary category over its observed child-topic opportunities in FIT. A reader's FIT fold is excluded when building their reference distribution. The ranking objective uses positives and negatives from the recorded candidate slate; the auxiliary task uses the history itself as its supervision.

## Quick start

Use Python 3.10 or later. Install the PyTorch build for your system and then install the listed dependencies.

```sh
python -m pip install -r requirements.txt
python data.py demo --out demo
python train.py train --fit demo/fit.npz --valid demo/valid.npz --catalog demo/catalog.npz --out runs/ssl-erpr --architecture independent_erpr --mode erpr --auxiliary
python train.py score --fit demo/fit.npz --catalog demo/catalog.npz --test demo/test.npz --out runs/ssl-erpr
python train.py evaluate --test demo/test.npz --labels demo/test_outcomes.npz --out runs/ssl-erpr
```

The independent encoder and decoder are the default architecture. Explicitly select `--architecture nrms_pool` to rerun the earlier auxiliary comparison. The scoring and evaluation commands use the checkpoint in the requested output directory.

Use a distinct output directory for every arm and seed. For the matched auxiliary comparison, use `--mode base` and `--mode erpr` with and without `--auxiliary`. Both experimental seeds are `26112101` and `26112102`. The recipe uses five epochs, Adam, four sampled negatives, and at most 60,000 positives per epoch. The earliest highest VALID NDCG@10 checkpoint is retained. Score each arm before opening outcomes. Evaluation emits AUC, MRR, NDCG@5 and NDCG@10.

[Data layout and chronology](DATA.md) describes conversion from prepared chronological KuaiRec or KuaiRand panels. The demo is a software check with synthetic data. Real-data measurements belong to the corresponding experiment runs.
