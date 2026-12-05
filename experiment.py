from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import pandas as pd
from sklearn.metrics import roc_auc_score

from data import DataSplit
from ensemble import EQUAL_WEIGHT_NAME, GENETIC_WEIGHT_NAME, blend_scores, equal_weights
from ga import GAConfig, optimize_weights
from train import fit_models, predict_scores


@dataclass(frozen=True)
class PreparedPredictions:
    validation: pd.DataFrame
    _data: DataSplit = field(repr=False)
    _models: Mapping = field(repr=False)
    _predict: Callable = field(repr=False)


@dataclass(frozen=True)
class ExperimentResult:
    validation: pd.DataFrame
    weights: pd.Series
    history: pd.Series
    _prepared: PreparedPredictions = field(repr=False)
    _fitness: Callable = field(repr=False)
    _maximize: bool = field(repr=False)

    def evaluate_test(self):
        'Оценивает фиксированные веса на отложенной выборке после выбора конфигурации.'
        prepared = self._prepared
        scores = predict_scores(prepared._models, prepared._data.X_test, predict=prepared._predict)
        return _compare(scores, prepared._data.y_test, self.weights, self._fitness, self._maximize)


def prepare_predictions(data, models, *, predict):
    'Обучает модели на train и сохраняет их прогнозы на валидации.'
    reserved = models.keys() & {EQUAL_WEIGHT_NAME, GENETIC_WEIGHT_NAME}
    if reserved:
        raise ValueError(f"Эти названия используются для ансамблей: {sorted(reserved)}.")
    fitted = fit_models(data.X_train, data.y_train, models=models)
    validation = predict_scores(fitted, data.X_val, predict=predict)
    return PreparedPredictions(validation, data, fitted, predict)


def run_experiment(prepared, *, fitness=roc_auc_score, maximize=True, ga_config=GAConfig()):
    'Подбирает веса на валидации по функции fitness(y_true, y_pred).'
    scores = prepared.validation
    y = prepared._data.y_val
    predictions = scores.to_numpy()

    def score_weights(weights):
        return fitness(y, predictions @ weights)

    result = optimize_weights(len(scores.columns), score_weights, config=ga_config, maximize=maximize)
    weights = pd.Series(result.weights, index=scores.columns, name="Вес")
    history = pd.Series(result.history, name="Приспособленность").rename_axis("Поколение")
    comparison = _compare(scores, y, weights, fitness, maximize)
    return ExperimentResult(comparison, weights, history, prepared, fitness, maximize)


def _compare(scores, y, weights, fitness, maximize):
    comparison = scores.copy()
    comparison[EQUAL_WEIGHT_NAME] = blend_scores(scores, equal_weights(scores.columns))
    comparison[GENETIC_WEIGHT_NAME] = blend_scores(scores, weights)
    values = comparison.apply(lambda prediction: fitness(y, prediction.to_numpy()))
    return values.sort_values(ascending=not maximize).to_frame("Значение метрики")
