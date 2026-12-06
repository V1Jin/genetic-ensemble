import numpy as np
import pandas as pd


def ensemble_predict(model_scores, weights=None):
    'Взвешенный прогноз по строкам. По умолчанию веса равные.'
    n_models = model_scores.shape[1]
    if n_models == 0:
        raise ValueError('Таблица прогнозов должна содержать хотя бы одну модель.')

    if weights is None:
        weights = np.full(n_models, 1 / n_models)
    elif isinstance(model_scores, pd.DataFrame) and isinstance(weights, pd.Series):
        if not weights.index.is_unique or set(weights.index) != set(model_scores.columns):
            raise ValueError('Набор весов должен совпадать с набором моделей.')
        weights = weights.reindex(model_scores.columns).to_numpy(dtype=float)
    else:
        weights = np.asarray(weights, dtype=float)

    if weights.shape != (n_models,):
        raise ValueError('Для каждой модели должен быть задан один вес.')
    if not np.isfinite(weights).all() or (weights < 0).any() or not np.isclose(weights.sum(), 1):
        raise ValueError('Веса должны быть конечными, неотрицательными и давать в сумме 1.')

    return model_scores @ weights
