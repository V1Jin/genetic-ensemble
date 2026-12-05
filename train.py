import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, roc_auc_score

from data import Dataset, MAGIC_CSV, RANDOM_STATE
from models import build_models


def fit_models(X, y, *, models=None, random_state=RANDOM_STATE):
    if models is None:
        models = build_models(random_state)
    if not models:
        raise ValueError("Добавьте хотя бы одну модель.")

    fitted = {}
    for name, model in models.items():
        estimator = clone(model)
        estimator.fit(X, y)
        fitted[name] = estimator
    return fitted


def fit_for_validation(dataset, *, positive_label="g"):
    dataset.load()
    X_train, y_train = dataset.xy(dataset.train)
    X_val, y_val = dataset.xy(dataset.val)
    models = fit_models(
        X_train, y_train.eq(positive_label), random_state=dataset.random_state
    )
    return models, X_val, y_val.eq(positive_label)


def positive_probability(model, X, *, positive_label=True):
    'Возвращает вероятности выбранного класса.'
    classes = list(model.classes_)
    if positive_label not in classes:
        raise ValueError(f"У модели нет класса {positive_label!r}.")
    return model.predict_proba(X)[:, classes.index(positive_label)]


def predict_values(model, X):
    'Возвращает численные прогнозы регрессора.'
    return model.predict(X)


def predict_scores(models, X, *, predict=positive_probability):
    'Собирает по одному численному прогнозу на объект от каждой модели.'
    scores = {}
    for name, model in models.items():
        values = np.asarray(predict(model, X), dtype=float)
        if values.shape != (len(X),) or not np.isfinite(values).all():
            raise ValueError(f"Модель {name!r} должна вернуть по одному конечному числу на объект.")
        scores[name] = values
    return pd.DataFrame(scores, index=X.index)


def evaluate_models(models, X, y):
    scores = predict_scores(models, X)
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


def main():
    dataset = Dataset(MAGIC_CSV, index_col=0)
    models, X_val, y_val = fit_for_validation(dataset)
    results, _ = evaluate_models(models, X_val, y_val)
    print(results.round(5).to_string())


if __name__ == "__main__":
    main()
