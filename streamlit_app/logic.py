import csv
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, root_mean_squared_error
from threadpoolctl import threadpool_limits

# Модули ноутбуков используют прямые импорты из папки экспериментов.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
from ensemble import ensemble_predict
from ga import GAConfig, optimize_selection_ga, optimize_weights_ga


def read_predictions(content: bytes, classification: bool) -> tuple[pd.DataFrame, list[str]]:
    try:
        text = content.decode('utf-8-sig')
    except UnicodeDecodeError as error:
        raise ValueError('Сохраните CSV в кодировке UTF-8.') from error

    reader = csv.reader(StringIO(text, newline=''), strict=True)
    try:
        headers = [value.strip() for value in next(reader, [])]
        if not headers:
            raise ValueError('В CSV отсутствует заголовок.')
        if not all(headers) or len(headers) != len(set(headers)):
            raise ValueError('Все названия столбцов должны быть непустыми и уникальными.')
        missing = [field for field in ('split', 'y_true') if field not in headers]
        if missing:
            raise ValueError(f'Нет столбцов {", ".join(missing)}. Проверьте разделитель: нужна запятая.')
        models = [name for name in headers if name.startswith('model_') and len(name) > 6]
        if not models:
            raise ValueError('Добавьте столбцы прогнозов, например model_catboost и model_lightgbm.')

        records, line_numbers = [], []
        for values in reader:
            if not values:
                continue
            if len(values) != len(headers):
                raise ValueError(f'В строке {reader.line_num} ожидается {len(headers)} столбцов, найдено {len(values)}.')
            records.append(values)
            line_numbers.append(reader.line_num)
    except csv.Error as error:
        raise ValueError(f'Не удалось прочитать CSV рядом со строкой {reader.line_num}. Проверьте запятые и кавычки.') from error

    frame = pd.DataFrame(records, columns=headers, index=line_numbers)
    frame['split'] = frame['split'].str.strip().str.lower()
    valid_splits = ('validation', 'test')
    invalid_split = ~frame['split'].isin(valid_splits)
    if invalid_split.any():
        line = frame.index[invalid_split][0]
        raise ValueError(f'Строка {line}, столбец split. Используйте validation или test.')
    if not set(valid_splits).issubset(frame['split']):
        raise ValueError('Добавьте строки и для validation, и для test.')

    for column in ('y_true', *models):
        values = pd.to_numeric(frame[column], errors='coerce').astype(float)
        invalid = ~np.isfinite(values)
        if invalid.any():
            line = values.index[invalid][0]
            raise ValueError(f'Строка {line}, столбец «{column}». Введите конечное число с точкой в дробной части.')
        if classification:
            valid = values.isin([0, 1]) if column == 'y_true' else values.between(0, 1)
            if not valid.all():
                expected = '0 или 1' if column == 'y_true' else 'вероятность от 0 до 1'
                raise ValueError(f'Строка {values.index[~valid][0]}, столбец «{column}». Ожидается {expected}.')
        frame[column] = values
    if classification:
        for split in valid_splits:
            if frame.loc[frame['split'].eq(split), 'y_true'].nunique() != 2:
                raise ValueError(f'Для ROC AUC в выборке {split} должны быть объекты обоих классов, 0 и 1.')
    return frame, models


@dataclass(frozen=True)
class OptimizationResult:
    best_model: str
    single_score: float
    equal_score: float
    optimized_score: float
    weights: pd.Series
    validation_history: tuple[float, ...]
    search_seconds: float


def optimize(frame, models, *, classification, selection, config, on_generation=None):
    metric = roc_auc_score if classification else root_mean_squared_error
    validation = frame[frame['split'].eq('validation')]
    test = frame[frame['split'].eq('test')]
    val_predictions, test_predictions = validation[models], test[models]
    val_target, test_target = validation['y_true'], test['y_true']
    ranking = val_predictions.apply(lambda column: metric(val_target, column))
    best_model = ranking.idxmax() if classification else ranking.idxmin()

    optimizer = optimize_selection_ga if selection else optimize_weights_ga
    with threadpool_limits(limits=1, user_api='blas'):
        start = perf_counter()
        solution, history = optimizer(
            val_predictions, val_target, fitness=metric, config=config, maximize=classification,
            verbose=False, on_generation=on_generation,
        )
        search_seconds = perf_counter() - start
        weights = solution.astype(float) / solution.sum() if selection else solution
        return OptimizationResult(
            best_model=best_model,
            single_score=float(metric(test_target, test_predictions[best_model])),
            equal_score=float(metric(test_target, ensemble_predict(test_predictions))),
            optimized_score=float(metric(test_target, ensemble_predict(test_predictions, weights))),
            weights=weights.rename('weight'),
            validation_history=tuple(history),
            search_seconds=search_seconds,
        )


def example_csv(classification: bool) -> bytes:
    rng = np.random.default_rng(42)
    split = np.repeat(['validation', 'test'], 48)
    if classification:
        target = np.tile([0, 1], 48)
        signal = 2 * target - 1
        logits = rng.normal(0, 1, (len(split), 3)) + signal[:, None] * [0.85, 0.75, 0.05]
        predictions = 1 / (1 + np.exp(-logits))
    else:
        target = rng.normal(150, 25, len(split)).round(2)
        noise = rng.normal(0, [8, 10, 28], (len(split), 3))
        predictions = target[:, None] + noise
    frame = pd.DataFrame(predictions.round(5), columns=['model_a', 'model_b', 'model_c'])
    frame.insert(0, 'y_true', target)
    frame.insert(0, 'split', split)
    return frame.to_csv(index=False).encode('utf-8')
