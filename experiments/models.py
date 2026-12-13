from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from numpy import asarray
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import TransformedTargetRegressor
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import BayesianRidge, LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import LinearSVC, LinearSVR, SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from data import RANDOM_STATE


def build_models(random_state=RANDOM_STATE):
    'Создаёт новый набор из 28 моделей классификации.'
    return {
        'Логистическая регрессия': make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000),
        ),
        'LDA': LinearDiscriminantAnalysis(),
        **{
            f'KNN (k={k})': make_pipeline(
                StandardScaler(), KNeighborsClassifier(n_neighbors=k, weights='distance'),
            )
            for k in (3, 5, 15, 30)
        },
        **{
            f'Decision Tree (depth={depth})': DecisionTreeClassifier(
                max_depth=depth, random_state=random_state,
            )
            for depth in (3, 7, None)
        },
        'Случайный лес': RandomForestClassifier(
            n_estimators=400, random_state=random_state, n_jobs=2,
        ),
        'Случайный лес (depth=12)': RandomForestClassifier(
            n_estimators=400, max_depth=12, random_state=random_state, n_jobs=2,
        ),
        'Случайный лес (min_samples_leaf=4)': RandomForestClassifier(
            n_estimators=400, min_samples_leaf=4, random_state=random_state, n_jobs=2,
        ),
        'Extra Trees': ExtraTreesClassifier(
            n_estimators=400, random_state=random_state, n_jobs=2,
        ),
        'Extra Trees (min_samples_leaf=4)': ExtraTreesClassifier(
            n_estimators=400, min_samples_leaf=4, random_state=random_state, n_jobs=2,
        ),
        'AdaBoost': AdaBoostClassifier(n_estimators=200, random_state=random_state),
        'Gradient Boosting': GradientBoostingClassifier(random_state=random_state),
        'HistGradientBoosting': HistGradientBoostingClassifier(random_state=random_state),
        'XGBoost': XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, random_state=random_state, n_jobs=2,
        ),
        'CatBoost': CatBoostClassifier(
            iterations=300, depth=5, learning_rate=0.05, random_seed=random_state,
            thread_count=2, verbose=False, allow_writing_files=False,
        ),
        'LightGBM': LGBMClassifier(
            n_estimators=300, learning_rate=0.05, random_state=random_state, n_jobs=2, verbosity=-1,
        ),
        **{
            f'SVM ({name})': CalibratedClassifierCV(
                make_pipeline(StandardScaler(), model), method='sigmoid', cv=3, ensemble=False,
            )
            for name, model in (
                ('linear', LinearSVC(random_state=random_state, max_iter=5000)),
                ('RBF', SVC(kernel='rbf')),
                ('poly', SVC(kernel='poly', degree=3)),
            )
        },
        'Наивный Байес': GaussianNB(),
        **{
            f"MLP ({', '.join(map(str, layers))})": make_pipeline(
                StandardScaler(),
                MLPClassifier(
                    hidden_layer_sizes=layers, max_iter=300, early_stopping=True,
                    n_iter_no_change=15, random_state=random_state,
                ),
            )
            for layers in ((32,), (64,), (64, 32), (128, 64, 32))
        },
    }


def build_regression_models(preprocessor, *, random_state=RANDOM_STATE):
    'Создаёт 28 регрессоров с независимыми копиями предобработки для плотных признаков.'
    regressors = {
        'Linear Regression': LinearRegression(),
        'Ridge': Ridge(),
        **{
            f'KNN (k={k})': KNeighborsRegressor(n_neighbors=k, weights='distance', n_jobs=2)
            for k in (3, 5, 15, 30)
        },
        **{
            f'Decision Tree (depth={depth})': DecisionTreeRegressor(
                max_depth=depth, random_state=random_state,
            )
            for depth in (3, 7, None)
        },
        'Случайный лес': RandomForestRegressor(
            n_estimators=200, min_samples_leaf=2, random_state=random_state, n_jobs=2,
        ),
        'Случайный лес (depth=12)': RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=2, random_state=random_state, n_jobs=2,
        ),
        'Случайный лес (min_samples_leaf=4)': RandomForestRegressor(
            n_estimators=200, min_samples_leaf=4, random_state=random_state, n_jobs=2,
        ),
        'Extra Trees': ExtraTreesRegressor(
            n_estimators=200, min_samples_leaf=2, random_state=random_state, n_jobs=2,
        ),
        'Extra Trees (min_samples_leaf=4)': ExtraTreesRegressor(
            n_estimators=200, min_samples_leaf=4, random_state=random_state, n_jobs=2,
        ),
        'AdaBoost': AdaBoostRegressor(n_estimators=100, random_state=random_state),
        'Gradient Boosting': GradientBoostingRegressor(random_state=random_state),
        'HistGradientBoosting': HistGradientBoostingRegressor(
            max_iter=200, random_state=random_state,
        ),
        'XGBoost': make_pipeline(
            FunctionTransformer(asarray),
            XGBRegressor(
                n_estimators=300, max_depth=4, learning_rate=0.05, random_state=random_state, n_jobs=2,
            ),
        ),
        'CatBoost': CatBoostRegressor(
            iterations=300, depth=5, learning_rate=0.05, random_seed=random_state,
            thread_count=2, verbose=False, allow_writing_files=False,
        ),
        'LightGBM': LGBMRegressor(
            n_estimators=300, learning_rate=0.05, random_state=random_state, n_jobs=2, verbosity=-1,
        ),
        'SVR (linear)': TransformedTargetRegressor(
            regressor=LinearSVR(loss='squared_epsilon_insensitive', dual=False, epsilon=0.1),
            transformer=StandardScaler(),
        ),
        **{
            f'SVR ({kernel}, Nyström)': TransformedTargetRegressor(
                regressor=make_pipeline(
                    Nystroem(kernel=kernel, n_components=256, random_state=random_state),
                    LinearSVR(loss='squared_epsilon_insensitive', dual=False, epsilon=0.1),
                ),
                transformer=StandardScaler(),
            )
            for kernel in ('rbf', 'poly')
        },
        'Bayesian Ridge': BayesianRidge(),
        **{
            f"MLP ({', '.join(map(str, layers))})": TransformedTargetRegressor(
                regressor=MLPRegressor(
                    hidden_layer_sizes=layers, max_iter=300, early_stopping=True,
                    n_iter_no_change=15, random_state=random_state,
                ),
                transformer=StandardScaler(),
            )
            for layers in ((32,), (64,), (64, 32), (128, 64, 32))
        },
    }
    return {
        name: make_pipeline(clone(preprocessor, safe=False), regressor)
        for name, regressor in regressors.items()
    }
