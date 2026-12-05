from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import RANDOM_STATE


def build_models(random_state=RANDOM_STATE):
    "Создаёт новый набор моделей для каждого запуска."
    return {
        "Случайный лес": RandomForestClassifier(
            n_estimators=400, random_state=random_state, n_jobs=2
        ),
        "Логистическая регрессия": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "Градиентный бустинг": HistGradientBoostingClassifier(random_state=random_state),
    }
