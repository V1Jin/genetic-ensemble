"""Фиксированные семёрки с разными ошибками из ga_feature_subsets.ipynb, разбиение 42."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from data import DIABETS_CSV, DIAMONDS_CSV, HOUSING_CSV, MAGIC_CSV, Dataset
from train import positive_probability


WEAK_SPLIT_SEED = 42
DATASETS = {
    'MAGIC': (MAGIC_CSV, dict(index_col=0, stratify=True, positive_label='g')),
    'Diabetes': (DIABETS_CSV, dict(target='Diabetes_binary', stratify=True, positive_label=1)),
    'Housing': (HOUSING_CSV, dict(target='median_house_value')),
    'Diamonds': (DIAMONDS_CSV, dict(target='price', index_col=0)),
}
FEATURE_GROUPS = {
    'ориентация и расстояние': ['fAlpha', 'fDist'],
    'демография': ['Age', 'Income', 'Education'],
    'координаты': ['latitude', 'longitude'],
    'возраст и доход': ['housing_median_age', 'median_income'],
    'качество': ['cut', 'color', 'clarity'],
    'вес и пропорции': ['carat', 'depth', 'table'],
}
WEAK_POOLS = {
    'MAGIC': ('LR · fLength', 'Дерево 3 · fM3Long', 'Дерево 3 · fWidth',
            'NB · fWidth', 'Дерево 3 · fAlpha', 'LR · fAlpha', 'NB · ориентация и расстояние'),
    'Diabetes': ('Дерево 3 · Income', 'Дерево 2 · Age', 'LR · HighChol',
               'Дерево 2 · HighChol', 'Дерево 1 · BMI', 'Дерево 2 · демография', 'Дерево 1 · GenHlth'),
    'Housing': ('Дерево 3 · longitude', 'Дерево 2 · ocean_proximity', 'Дерево 3 · координаты',
              'Дерево 1 · median_income', 'Дерево 2 · median_income', 'Дерево 4 · median_income', 'Дерево 4 · возраст и доход'),
    'Diamonds': ('Ridge · качество', 'Дерево 1 · y', 'Дерево 1 · carat',
               'Ridge · z', 'Дерево 2 · z', 'Дерево 2 · y', 'Ridge · вес и пропорции'),
}


def load_weak_predictions(name, *, split_seed=WEAK_SPLIT_SEED):
    """Обучает модели фиксированной семёрки и возвращает (данные, validation, test)."""
    path, options = DATASETS[name]
    data = Dataset(path, **options, random_state=split_seed).load()
    classification = data.positive_label is not None
    train = pd.get_dummies(data.X_train, dtype=float)
    medians = train.median()
    train = train.fillna(medians)
    X_val, X_test = (pd.get_dummies(frame, dtype=float).reindex(columns=train.columns, fill_value=0).fillna(medians)
                     for frame in (data.X_val, data.X_test))
    columns_by_feature = {
        feature: pd.get_dummies(data.X_train[[feature]], dtype=float).columns.tolist()
        for feature in data.feature_columns
    }
    val, test = {}, {}
    constructors = {
        'LR': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        'NB': GaussianNB,
        'Ridge': lambda: make_pipeline(StandardScaler(), Ridge()),
    }
    tree = DecisionTreeClassifier if classification else DecisionTreeRegressor
    for label in WEAK_POOLS[name]:
        algorithm, group = label.split(' · ')
        columns = [column for feature in FEATURE_GROUPS.get(group, [group]) for column in columns_by_feature[feature]]
        if algorithm.startswith('Дерево '):
            model = tree(max_depth=int(algorithm.split()[-1]), min_samples_leaf=40, random_state=42)
        else:
            model = constructors[algorithm]()
        model.fit(train[columns], data.y_train)
        if classification:
            reference = np.sort(positive_probability(model, X_val[columns]))
            for output, frame in ((val, X_val), (test, X_test)):
                scores = positive_probability(model, frame[columns])
                lower = np.searchsorted(reference, scores, side='left')
                upper = np.searchsorted(reference, scores, side='right')
                output[label] = (lower + upper) / (2 * len(reference))
        else:
            val[label] = model.predict(X_val[columns])
            test[label] = model.predict(X_test[columns])
    return data, pd.DataFrame(val, index=data.y_val.index), pd.DataFrame(test, index=data.y_test.index)
