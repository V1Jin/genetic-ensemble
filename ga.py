from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd

from ensemble import ensemble_predict


@dataclass(frozen=True)
class GAConfig:
    population_size: int = 40
    generations: int = 30
    tournament_size: int = 3
    mutation_rate: float = 0.3
    mutation_scale: float = 0.1
    seed: int | None = 42

    def __post_init__(self):
        sizes = (self.population_size, self.generations, self.tournament_size)
        if not all(isinstance(size, Integral) for size in sizes):
            raise ValueError("Размер популяции, число поколений и размер турнира должны быть целыми.")
        if self.population_size < 2 or not 1 <= self.tournament_size <= self.population_size:
            raise ValueError("В популяции нужно минимум 2 особи, а размер турнира должен быть от 1 до размера популяции.")
        if self.generations < 1:
            raise ValueError("Число поколений должно быть положительным.")
        if not 0 <= self.mutation_rate <= 1:
            raise ValueError("Вероятность мутации должна лежать в диапазоне от 0 до 1.")
        if not np.isfinite(self.mutation_scale) or self.mutation_scale < 0:
            raise ValueError("Масштаб мутации должен быть конечным и неотрицательным.")


def optimize_weights_ga(model_scores, y, *, fitness, config, maximize=True, verbose=True):
    'Подбирает веса ансамбля на переданной выборке.'
    n_models = model_scores.shape[1]
    if n_models == 0:
        raise ValueError('Таблица прогнозов должна содержать хотя бы одну модель.')
    if len(model_scores) != len(y):
        raise ValueError('Число прогнозов должно совпадать с числом ответов.')
    if isinstance(y, pd.Series) and not y.index.equals(model_scores.index):
        raise ValueError('Индексы прогнозов и ответов должны совпадать.')

    predictions = model_scores.to_numpy(dtype=float)
    rng = np.random.default_rng(config.seed)
    population = rng.dirichlet(np.ones(n_models), size=config.population_size)
    population[0] = 1 / n_models
    direction = 1 if maximize else -1

    def score(population):
        values = np.array(
            [fitness(y, ensemble_predict(predictions, weights)) for weights in population],
            dtype=float,
        )
        if values.shape != (len(population),) or not np.isfinite(values).all():
            raise ValueError("Функция приспособленности должна вернуть одно конечное число.")
        return values

    if verbose:
        print('ГА: оценка начальной популяции', flush=True)
    scores = score(population)
    best = (direction * scores).argmax()
    history = [float(scores[best])]

    for generation in range(1, config.generations + 1):
        if verbose:
            print(f'ГА: поколение {generation}/{config.generations}', flush=True)
        competitors = rng.integers(
            config.population_size, size=(config.population_size - 1, 2, config.tournament_size)
        )
        tournament_scores = direction * scores[competitors]
        winner_positions = tournament_scores.argmax(axis=2, keepdims=True)
        parent_indices = np.take_along_axis(competitors, winner_positions, axis=2)
        first, second = population[parent_indices.squeeze(axis=2)].transpose(1, 0, 2)
        fraction = rng.random((len(first), 1))
        children = fraction * first + (1 - fraction) * second

        mutate = rng.random(len(children)) < config.mutation_rate
        mutations = children[mutate] + rng.normal(
            scale=config.mutation_scale, size=(np.count_nonzero(mutate), n_models)
        )
        mutations = mutations.clip(min=0)
        totals = mutations.sum(axis=1)
        valid = totals > 0
        children[np.flatnonzero(mutate)[valid]] = mutations[valid] / totals[valid, None]

        population = np.vstack((population[best], children))
        scores = np.concatenate(([scores[best]], score(children)))
        best = (direction * scores).argmax()
        history.append(float(scores[best]))

    weights = pd.Series(population[best], index=model_scores.columns, name='Вес')
    return weights, history
