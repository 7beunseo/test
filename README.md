# OpportunityChoice

OpportunityChoice learns to rank a supplied set of candidates from numeric item IDs, categorical IDs, and causal click histories. Train the model from scratch with one list-level choice objective.

## Choice model

The item encoder combines a FIT item identity with primary and secondary category embeddings. A causal history encoder updates mixture weights for four learned user states. Within each state, the decoder assigns category probability in proportion to the number of offered occurrences times the exponential of its learned utility. A second softmax assigns item probabilities within each category. Marginalizing over the four states gives the final slate-normalized item probabilities.

For a slate of offered items (A), the formula is

```text
P(item i | history, A) = sum_z P(z | history) × P(category(i) | z, history, A)
                                            × P(i | category(i), z, history, A)
```

All components are fitted jointly. Unknown FIT item identities use the shared category representation, and padding receives zero probability.

## Quick start

Use Python 3.10 or later. Install the PyTorch build for your system and then install the listed dependencies.

```sh
python -m pip install -r requirements.txt
python data.py demo --out demo
python train_opportunity_choice.py check
python train_opportunity_choice.py train --fit demo/fit.npz --valid demo/valid.npz --catalog demo/catalog.npz --out runs/opportunity-choice --device cpu
python train_opportunity_choice.py score --fit demo/fit.npz --catalog demo/catalog.npz --test demo/test.npz --out runs/opportunity-choice --device cpu
python train_opportunity_choice.py evaluate --test demo/test.npz --labels demo/test_outcomes.npz --out runs/opportunity-choice
```

Each epoch visits every FIT slate that has at least two candidates and one positive outcome. The cross-entropy target divides one unit of mass equally among a slate's positive candidates. The model uses complete slates, including slates with several positives, and runs five epochs with Adam. The earliest epoch with the highest internal VALID NDCG@10 is kept. Use `--seed 26112101` and `--seed 26112102` with distinct output directories to replicate a comparison. Use a compatible PyTorch CUDA build and `--device cuda` for GPU execution.

The `score` command binds the predictions to the checkpoint and TEST geometry before `evaluate` opens the separately supplied outcome archive. Evaluation reports AUC, MRR, NDCG@5 and NDCG@10. The synthetic demo exercises the software interface.

## Causal self-supervision

Add `--auxiliary` to the OpportunityChoice training command and use a separate output directory. The auxiliary objective masks the last FIT-known click with a known primary category and predicts its category from at least two earlier FIT-known clicks. The history encoder and category decoder share their weights with the recommendation objective. Training adds this loss with weight 0.1. Checkpoint selection and TEST scoring still evaluate the same choice decoder. Run `python train_opportunity_choice.py check --auxiliary` to verify the masking and score path.

## Published comparator architectures

Use `--architecture gru4rec`, `sasrec`, `din`, or `dien` on the standalone training command. Each starts with fresh weights and uses the same numeric item encoder design, complete FIT slates, supervised cross-entropy, training budget, VALID checkpoint selection, and frozen TEST scoring as OpportunityChoice. Use the same seed and input files with a separate output directory for each architecture. The `score` command reconstructs the architecture from its checkpoint receipt. SASRec accepts up to 512 history positions.

| Option | History mechanism | Original paper |
| --- | --- | --- |
| `gru4rec` | Recurrent session state | [Hidasi et al., Session-based Recommendations with Recurrent Neural Networks](https://arxiv.org/abs/1511.06939) |
| `sasrec` | Causal self-attention with learned positions | [Kang and McAuley, Self-Attentive Sequential Recommendation](https://arxiv.org/abs/1808.09781) |
| `din` | Candidate-conditioned local activation and history pooling | [Zhou et al., Deep Interest Network for Click-Through Rate Prediction](https://arxiv.org/abs/1706.06978) |
| `dien` | GRU interest extraction and candidate-conditioned AUGRU | [Zhou et al., Deep Interest Evolution Network for Click-Through Rate Prediction](https://arxiv.org/abs/1809.03672) |

These are adaptations for text-free KuaiRec and KuaiRand experiments. The shared training objective replaces the papers' original loss setups, including DIEN's auxiliary loss. The portable comparator module differs from the research module only in the import of the shared item encoder.

See [data layout and chronology](DATA.md) for packing chronological KuaiRec or KuaiRand panels. Earlier metadata-only ERPR, numeric NAML/NRMS, DIN, and GRU4Rec experiments remain available through `train.py`. Run `python train.py train --help` for their architecture, mode, and masked-history options.
