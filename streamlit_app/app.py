from hashlib import sha256

import altair as alt
import pandas as pd
import streamlit as st

from logic import GAConfig, example_csv, optimize, read_predictions


def read_settings(model_count, classification, selection):
    with st.form('optimization'):
        with st.expander('Настройки ГА'):
            population_col, generations_col, tournament_col = st.columns(3)
            population = population_col.number_input('Размер популяции', min_value=2, value=10, step=1)
            generations = generations_col.number_input('Число поколений', min_value=1, value=30, step=1)
            tournament = tournament_col.number_input('Размер турнира', min_value=1, value=3, step=1)
            crossover_col, mutation_col, seed_col = st.columns(3)
            crossover = crossover_col.number_input(
                'Вероятность скрещивания', min_value=0.0, max_value=1.0, step=0.05,
                value=0.8 if classification and not selection else 0.0,
                key=f'crossover_{classification}_{selection}',
            )
            automatic = (0.5 if selection else 1.0) / model_count
            gene_rate = mutation_col.number_input(
                'Вероятность мутации на ген', min_value=0.0, max_value=1.0, value=None, step=0.01,
                format='%.6f', placeholder='Авто', help=f'Пустое поле = {automatic:.6g} для текущего числа моделей.',
            )
            seed = seed_col.number_input('Seed ГА', min_value=0, value=42, step=1,
                                         help='Определяет случайные решения ГА. Разбиение задано в CSV.')
            scale = 0.1
            if not selection:
                scale = st.number_input('Масштаб мутации весов', min_value=0.0, value=0.1, step=0.01)
        submitted = st.form_submit_button('Запустить ГА', type='primary')
    if not submitted:
        return None
    return GAConfig(
        population_size=population, generations=generations, tournament_size=tournament,
        crossover_rate=crossover, gene_mutation_rate=automatic if gene_rate is None else gene_rate,
        mutation_scale=scale, seed=seed, elite_fraction=0.05, min_weight=0 if selection else 1e-6,
    )


def show_result(result, config, classification, selection):
    metric_name = 'ROC AUC' if classification else 'RMSE'
    st.subheader(f'Результат на тесте · {metric_name} {"↑" if classification else "↓"}')
    precision = 5 if classification else 2
    baseline, equal, after = st.columns(3)
    baseline.metric('Лучшая одиночная', f'{result.single_score:.{precision}f}')
    baseline.caption(result.best_model)
    equal.metric('Равные веса', f'{result.equal_score:.{precision}f}')
    gain = result.optimized_score - result.equal_score
    delta = f'{100 * gain:+.2f} п.п.' if classification else f'{-gain:+.2f}'
    after.metric('После ГА', f'{result.optimized_score:.{precision}f}', delta=delta)
    after.caption('Прирост к равным весам' if classification else 'Снижение RMSE к равным весам')
    st.caption(f'Время поиска ГА — {result.search_seconds:.3f} с.')

    weights = result.weights.sort_values(ascending=False, kind='stable')
    table = pd.DataFrame({'Модель': weights.index, 'Вес до ГА, %': 100 / len(weights),
                          'Вес после ГА, %': (weights * 100).to_numpy()})
    if selection:
        st.caption(f'Отобрано моделей: {int(weights.gt(0).sum())} из {len(weights)}. Seed {config.seed}.')
    else:
        st.caption(f'Seed {config.seed}.')
    weights_tab, convergence_tab = st.tabs(['Веса моделей', 'Сходимость'])
    with weights_tab:
        st.bar_chart(
            table, x='Модель', y=['Вес до ГА, %', 'Вес после ГА, %'],
            y_label='Вес, %', horizontal=True, stack=False, sort=False,
            color=['#94A3B8', '#81C99A'], height=min(720, max(180, 34 * len(weights))),
        )
        st.dataframe(table, hide_index=True, width='stretch', column_config={
            'Вес до ГА, %': st.column_config.NumberColumn(format='%.4f'),
            'Вес после ГА, %': st.column_config.NumberColumn(format='%.4f'),
        })
    with convergence_tab:
        history = pd.DataFrame({
            'Поколение': range(len(result.validation_history)),
            metric_name: result.validation_history,
        })
        chart = alt.Chart(history).mark_line(color='#248452', interpolate='step-after').encode(
            x=alt.X('Поколение:Q', axis=alt.Axis(tickMinStep=1, format='d')),
            y=alt.Y(f'{metric_name}:Q', scale=alt.Scale(zero=False)),
            tooltip=['Поколение:Q', alt.Tooltip(f'{metric_name}:Q', format=f'.{precision}f')],
        )
        st.altair_chart(chart, width='stretch')
        st.caption('Лучшая метрика на валидации. Поколение 0 — начальная популяция.')
    st.download_button('Скачать веса', weights.to_csv(index_label='model').encode('utf-8'),
                       file_name='ensemble_weights.csv', mime='text/csv', on_click='ignore')


def main():
    st.set_page_config(page_title='Оптимизация ансамбля', layout='centered')
    st.title('Оптимизация ансамбля')
    st.caption('Загрузите прогнозы моделей, чтобы подобрать состав или веса генетическим алгоритмом.')

    task_col, mode_col = st.columns(2)
    classification = task_col.selectbox('Задача', ('Бинарная классификация', 'Регрессия')) == 'Бинарная классификация'
    selection = mode_col.selectbox('Режим ГА', ('Отбор состава', 'Подбор весов')) == 'Отбор состава'

    with st.expander('Формат CSV'):
        st.markdown(
            'Одна строка — один объект. Файл в UTF-8, разделитель — запятая, дробная часть — через точку.\n\n'
            '- `split` — `validation` или `test`. Базовые модели обучаются заранее на других объектах.\n'
            '- `y_true` — правильный ответ.\n'
            '- `model_имя` — прогноз одной модели.\n'
            '- `id` — идентификатор объекта, если нужен для просмотра.'
        )
        if classification:
            st.write('Ответы — `0` и `1`, прогнозы — вероятности класса `1`. Оба класса нужны в каждой выборке.')
        else:
            st.write('Ответы и прогнозы — числа в одинаковых единицах.')
    upload = st.file_uploader('CSV с прогнозами', type=['csv'], key='forecast_upload',
                              on_change=lambda: st.session_state.update(use_example=False))
    demo = example_csv(classification)
    example_col, download_col = st.columns(2)
    if example_col.button('Открыть пример'):
        st.session_state['use_example'] = True
    download_col.download_button('Скачать пример CSV', demo, file_name='example_predictions.csv',
                                 mime='text/csv', on_click='ignore')
    if st.session_state.get('use_example'):
        content = demo
        st.caption('Синтетический пример для выбранной задачи.')
    elif upload is not None:
        content = upload.getvalue()
    else:
        return

    try:
        frame, models = read_predictions(content, classification)
    except ValueError as error:
        st.error(str(error))
        return
    counts = frame['split'].value_counts()
    st.caption(f'Моделей: {len(models)} · validation: {counts["validation"]} строк · test: {counts["test"]} строк')
    st.dataframe(frame.head(8), hide_index=True, width='stretch')

    identity = (sha256(content).digest(), classification, selection)
    try:
        config = read_settings(len(models), classification, selection)
    except ValueError as error:
        st.error(str(error))
        return
    if config is not None:
        st.session_state.pop('optimization_result', None)
        progress = st.progress(0.0, text='Оценка начальной популяции')

        def update_progress(generation, _population, _scores):
            progress.progress(generation / config.generations,
                              text=f'Поколение {generation} из {config.generations}')

        try:
            result = optimize(frame, models, classification=classification, selection=selection,
                              config=config, on_generation=update_progress)
        except ValueError as error:
            st.error(str(error))
        else:
            st.session_state['optimization_result'] = (identity, config, result)
        finally:
            progress.empty()

    saved = st.session_state.get('optimization_result')
    if saved is not None and saved[0] == identity:
        show_result(saved[2], saved[1], classification, selection)


if __name__ == '__main__':
    main()
