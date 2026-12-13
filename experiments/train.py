import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, roc_auc_score

def fit_models(models, X, y, *, verbose=True):
    'Обучение моделей на тренировочной выборке.'
    if not models:
        raise ValueError("Добавьте хотя бы одну модель.")

    fitted = {}
    for number, (name, model) in enumerate(models.items(), start=1):
        if verbose:
            print(f'Обучение {number}/{len(models)}: {name}', flush=True)
        estimator = clone(model)
        estimator.fit(X, y)
        fitted[name] = estimator
    return fitted


def positive_probability(model, X, *, positive_label=True):
    'Предсказания для бинарной классификации положительного класса для ОДНОЙ МОДЕЛИ.'
    classes = list(model.classes_)
    if positive_label not in classes:
        raise ValueError(f"У модели нет класса {positive_label!r}.")
    return model.predict_proba(X)[:, classes.index(positive_label)]


def predict_values(model, X):
    'Возвращает численные прогнозы регрессора для ОДНОЙ МОДЕЛИ'
    return model.predict(X)


def predict_scores(models, X, *, predict):
    'Собрать прогнозы ВСЕХ МОДЕЛЕЙ'
    scores = {}
    for name, model in models.items():
        values = np.asarray(predict(model, X), dtype=float)
        if values.shape != (len(X),) or not np.isfinite(values).all():
            raise ValueError(f"Модель {name!r} должна вернуть по одному конечному числу на объект.")
        scores[name] = values
    return pd.DataFrame(scores, index=X.index)


def evaluate_models(models, X, y):
    "Расчёт метрик и матриц ошибок для всех моделей на одном наборе данных."
    scores = predict_scores(models, X, predict=positive_probability)
    metrics = {}
    matrices = {}

    for name, model in models.items():
        errors = confusion_matrix(y, model.predict(X), labels=[False, True])
        true_background, false_signal, false_background, true_signal = errors.ravel()
        metrics[name] = {
            "ROC AUC": roc_auc_score(y, scores[name]),
            "Сохранено сигнала, %": 100 * true_signal / (true_signal + false_background),
            "Пропущено фона, %": 100 * false_signal / (false_signal + true_background),
        }
        matrices[name] = pd.DataFrame(
            errors,
            index=["Факт: фон", "Факт: сигнал"],
            columns=["Прогноз: фон", "Прогноз: сигнал"],
        )

    results = pd.DataFrame.from_dict(metrics, orient="index")
    return results.sort_values("ROC AUC", ascending=False), matrices
