"""Grouped, stratified K-fold splits (MP1-3 all use the same folds).

Close-up shots of the same pole must stay in the same fold, otherwise test
scores are inflated. Plan: assign a ``group`` id per structure (manual review
and/or perceptual-hash / embedding similarity), then use
``sklearn.model_selection.StratifiedGroupKFold``. Output: data/folds.csv
with columns image_id, group, fold.
"""
