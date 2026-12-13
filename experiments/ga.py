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
    evaluation_budget: int | None = None
    crossover_rate: float = 1.0
    gene_mutation_rate: float | None = None
    elite_fraction: float | None = None
    min_weight: float = 0.0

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

        if self.evaluation_budget is not None:
            if not isinstance(self.evaluation_budget, Integral) or self.evaluation_budget < self.population_size:
                raise ValueError('Бюджет оценок должен быть целым и покрывать начальную популяцию.')
        if not 0 <= self.crossover_rate <= 1:
            raise ValueError('Вероятность скрещивания должна лежать в диапазоне от 0 до 1.')
        if self.gene_mutation_rate is not None and not 0 <= self.gene_mutation_rate <= 1:
            raise ValueError('Вероятность мутации гена должна лежать в диапазоне от 0 до 1.')
        if self.elite_fraction is not None and not 0 < self.elite_fraction < 1:
            raise ValueError('Доля элитных особей должна быть между 0 и 1.')
        if not np.isfinite(self.min_weight) or self.min_weight < 0:
            raise ValueError('Минимальный вес должен быть конечным и неотрицательным.')


def optimize_weights_ga(
    model_scores, y, *, fitness, config, maximize=True, verbose=True,
    history_per_evaluation=False, on_generation=None,
):
    """Подбирает веса. on_generation получает номер поколения и копии особей и оценок."""
    return _optimize_ga(
        model_scores, y, fitness=fitness, config=config, maximize=maximize, verbose=verbose,
        selection_only=False, history_per_evaluation=history_per_evaluation,
        on_generation=on_generation,
    )


def optimize_selection_ga(
    model_scores, y, *, fitness, config, maximize=True, verbose=True,
    history_per_evaluation=False, on_generation=None,
):
    """Отбирает модели. on_generation получает номер поколения и копии особей и оценок."""
    return _optimize_ga(
        model_scores, y, fitness=fitness, config=config, maximize=maximize, verbose=verbose,
        selection_only=True, history_per_evaluation=history_per_evaluation,
        on_generation=on_generation,
    )


def _optimize_ga(
    model_scores, y, *, fitness, config, maximize, verbose, selection_only, history_per_evaluation,
    on_generation,
):
    n_models = model_scores.shape[1]
    if n_models == 0:
        raise ValueError('Таблица прогнозов должна содержать хотя бы одну модель.')
    if len(model_scores) != len(y):
        raise ValueError('Число прогнозов должно совпадать с числом ответов.')
    if isinstance(y, pd.Series) and not y.index.equals(model_scores.index):
        raise ValueError('Индексы прогнозов и ответов должны совпадать.')

    if not selection_only and config.min_weight * n_models >= 1:
        raise ValueError('Сумма минимальных весов должна быть меньше 1.')

    elite_count = 1
    if config.elite_fraction is not None:
        elite_count = min(
            config.population_size - 1, max(1, round(config.population_size * config.elite_fraction)),
        )
    offspring_count = config.population_size - elite_count
    budget = config.evaluation_budget
    generations = config.generations
    if budget is not None:
        generations = (budget - config.population_size + offspring_count - 1) // offspring_count

    predictions = model_scores.to_numpy(dtype=float)
    rng = np.random.default_rng(config.seed)
    if selection_only:
        population = rng.random((config.population_size, n_models)) < 0.5
        population[0] = True
        _activate_empty_selections(population, rng)
    else:
        population = rng.dirichlet(np.ones(n_models), size=config.population_size)
        population[0] = 1 / n_models
    direction = 1 if maximize else -1

    def score(population):
        evaluations = []
        for chromosome in population:
            if selection_only:
                combined = ensemble_predict(predictions[:, chromosome])
            else:
                weights = chromosome
                if config.min_weight:
                    weights = config.min_weight + (1 - n_models * config.min_weight) * chromosome
                combined = ensemble_predict(predictions, weights)
            evaluations.append(fitness(y, combined))
        values = np.asarray(evaluations, dtype=float)
        if values.shape != (len(population),) or not np.isfinite(values).all():
            raise ValueError("Функция приспособленности должна вернуть одно конечное число.")
        return values

    if verbose:
        print('ГА: оценка начальной популяции', flush=True)
    scores = score(population)
    best = (direction * scores).argmax()
    history = [float(scores[best])]
    if history_per_evaluation:
        history = (direction * np.maximum.accumulate(direction * scores)).tolist()
    evaluations_used = len(scores)
    if on_generation is not None:
        on_generation(0, population.copy(), scores.copy())

    for generation in range(1, generations + 1):
        if verbose:
            print(f'ГА: поколение {generation}/{generations}', flush=True)
        competitors = rng.integers(
            config.population_size, size=(offspring_count, 2, config.tournament_size)
        )
        tournament_scores = direction * scores[competitors]
        winner_positions = tournament_scores.argmax(axis=2, keepdims=True)
        parent_indices = np.take_along_axis(competitors, winner_positions, axis=2)
        first, second = population[parent_indices.squeeze(axis=2)].transpose(1, 0, 2)
        children = _breed(first, second, config, rng, selection_only)
        if budget is not None:
            children = children[: budget - evaluations_used]
        child_scores = score(children)
        evaluations_used += len(child_scores)

        elite = [best]
        if elite_count > 1:
            elite = np.argsort(-direction * scores, kind='stable')[:elite_count]
        population = np.vstack((population[elite], children))
        scores = np.concatenate((scores[elite], child_scores))
        best = (direction * scores).argmax()
        if history_per_evaluation:
            new_history = direction * np.maximum.accumulate(
                direction * np.concatenate(([history[-1]], child_scores)),
            )
            history.extend(new_history[1:].tolist())
        else:
            history.append(float(scores[best]))
        if on_generation is not None:
            on_generation(generation, population.copy(), scores.copy())

    chromosome = population[best]
    if not selection_only and config.min_weight:
        chromosome = config.min_weight + (1 - n_models * config.min_weight) * chromosome
    name = 'Включена' if selection_only else 'Вес'
    return pd.Series(chromosome, index=model_scores.columns, name=name), history



def _breed(first, second, config, rng, selection_only):
    n_models = first.shape[1]
    if selection_only:
        children = np.where(rng.random(first.shape) < 0.5, first, second)
    else:
        fraction = rng.random((len(first), 1))
        children = fraction * first + (1 - fraction) * second
    if config.crossover_rate < 1:
        copy_parent = rng.random(len(children)) >= config.crossover_rate
        children[copy_parent] = first[copy_parent]

    if selection_only:
        if config.gene_mutation_rate is None:
            mutated = np.flatnonzero(rng.random(len(children)) < config.mutation_rate)
            genes = rng.integers(n_models, size=len(mutated))
            children[mutated, genes] = ~children[mutated, genes]
        else:
            mutation_mask = rng.random(children.shape) < config.gene_mutation_rate
            children[mutation_mask] = ~children[mutation_mask]
        _activate_empty_selections(children, rng)
    else:
        _mutate_weights(children, config, rng)
    return children


def _mutate_weights(children, config, rng):
    n_models = children.shape[1]
    if config.gene_mutation_rate is None:
        mutated = rng.random(len(children)) < config.mutation_rate
        changes = rng.normal(scale=config.mutation_scale, size=(np.count_nonzero(mutated), n_models))
    else:
        mutation_mask = rng.random(children.shape) < config.gene_mutation_rate
        mutated = mutation_mask.any(axis=1)
        changes = rng.normal(scale=config.mutation_scale, size=(np.count_nonzero(mutated), n_models))
        changes *= mutation_mask[mutated]

    mutations = (children[mutated] + changes).clip(min=0)
    totals = mutations.sum(axis=1)
    valid = totals > 0
    children[np.flatnonzero(mutated)[valid]] = mutations[valid] / totals[valid, None]


def _activate_empty_selections(population, rng):
    empty = np.flatnonzero(~population.any(axis=1))
    population[empty, rng.integers(population.shape[1], size=len(empty))] = True
