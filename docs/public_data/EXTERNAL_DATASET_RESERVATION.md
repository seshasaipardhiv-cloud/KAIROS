# External User Dataset Reservation Policy

The directory `data/external_user_dataset/` is **strictly reserved** for the user's future wildfire dataset.

## Non-Negotiable Rules

1. **Zero leakage:** No file placed in `data/external_user_dataset/` may be used for training, normalization/scaler fitting, feature selection, model selection, early stopping, or hyperparameter tuning.
2. **Independent evaluation only:** Models trained on public data (`experiments/public_multimodal/`) must remain frozen before any authorized evaluation against the user's external dataset.
3. **Current status:** Empty / awaiting user upload (`README_RESERVED.md` present). Public-data acquisition and training did **not** wait for this dataset.
