# ImageNet reproduction mismatch audit

## Result

- `Cache-L2H(P)`: legacy artifact and legacy-faithful implementation match.
- `Confusion-Cache`: legacy artifact and train five-fold OOF confusion match.
- Both inputs use class order hash `702746827e553786bb026ac120cb58745fef3d3f554c33891809001cc37639f0`.

## Cache-L2H(P)

- Legacy input: averaged `v14_train_loo_{dino,clip}_g5.npy`.
- Refactor input: averaged `train_{dino,clip}_g5.npy`.
- Input max absolute difference: `1.2665987e-07`.
- Input argmax agreement: `1.000000000`.
- Legacy source selection recomputes per-class mean confidence and uses insertion-order tie behavior.
- Legacy destination selection uses insertion-order tie behavior.
- Refactor audit added explicit source/destination tuple tie-breaks.
- This source/destination tie-rule difference occurs during hierarchy construction; the input comparison above determines whether there is also a pre-hierarchy cache difference.

## Confusion-Cache

- Legacy rows: train ground-truth labels.
- Legacy columns: five-fold OOF cache predicted labels.
- Legacy confusion is row-normalized, symmetrized, then average-linked.
- Refactor audit used validation ground-truth/predicted labels instead of train OOF predictions.
- Train OOF reconstruction vs validation-confusion first divergent merge K: `998`.

## Stage diagnosis

- Cache matrix identity is reported above; hierarchy agreement isolates whether the remaining mismatch begins at input or merge construction.
- Confusion mismatch occurs before hierarchy construction because the sample split/protocol changed from train OOF to validation confusion.
- Evaluation class order and semantic-reference leaf hashes are recorded in `imagenet_reconciliation_details.json`.
