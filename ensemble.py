import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from data import Dataset, MAGIC_CSV
from train import fit_for_validation, predict_scores

EQUAL_WEIGHT_NAME = "Ансамбль с равными весами"
GENETIC_WEIGHT_NAME = "Ансамбль с весами ГА"


def equal_weights(columns):
    'Возвращает одинаковые веса для всех столбцов прогнозов.'
    return pd.Series(1 / len(columns), index=columns, name="Вес")


def blend_scores(model_scores, weights):
    'Смешивает прогнозы, сопоставляя вес с названием модели.'
    if not weights.index.is_unique or set(weights.index) != set(model_scores.columns):
        raise ValueError("Набор весов должен совпадать с набором моделей.")
    weights = weights.reindex(model_scores.columns).to_numpy(dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any() or not np.isclose(weights.sum(), 1):
        raise ValueError("Веса должны быть конечными, неотрицательными и давать в сумме 1.")
    return pd.Series(model_scores.to_numpy() @ weights, index=model_scores.index)


def compare_equal_weights(model_scores, y):
    scores = model_scores.copy()
    scores[EQUAL_WEIGHT_NAME] = model_scores.mean(axis=1)
    results = scores.apply(lambda score: roc_auc_score(y, score))
    return scores, results.sort_values(ascending=False).to_frame("ROC AUC")


def main():
    dataset = Dataset(MAGIC_CSV, index_col=0)
    models, X_val, y_val = fit_for_validation(dataset)
    _, results = compare_equal_weights(predict_scores(models, X_val), y_val)
    print(results.round(5).to_string())


if __name__ == "__main__":
    main()
