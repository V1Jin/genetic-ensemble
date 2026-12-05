from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
PROJECT_DIR = Path(__file__).resolve().parent
MAGIC_CSV = PROJECT_DIR / "data" / "telescope_data.csv"
MAGIC_UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/magic/magic04.data"
MAGIC_COLUMNS = (
    "fLength", "fWidth", "fSize", "fConc", "fConc1", "fAsym",
    "fM3Long", "fM3Trans", "fAlpha", "fDist", "class",
)


@dataclass(frozen=True)
class DataSplit:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def split_data(
    frame, *, target, stratify=False, test_size=0.2, val_size=0.2,
    random_state=RANDOM_STATE,
):
    'Разбивает таблицу. Размеры валидации и теста заданы долями от всей таблицы.'
    if not 0 < test_size < 1 or not 0 < val_size < 1 - test_size:
        raise ValueError("Доли валидации и теста должны быть положительными, а их сумма меньше 1.")
    if target not in frame.columns:
        raise ValueError(f"В таблице нет целевой колонки {target!r}.")

    X = frame.drop(columns=target)
    y = frame[target]
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y if stratify else None,
        random_state=random_state,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_size / (1 - test_size),
        stratify=y_train_val if stratify else None, random_state=random_state,
    )
    return DataSplit(X_train, X_val, X_test, y_train, y_val, y_test)


def load_magic(path=MAGIC_CSV, *, random_state=RANDOM_STATE):
    'Читает локальный CSV проекта или, если его нет, оригинал из UCI.'
    path = Path(path)
    if path == MAGIC_CSV and not path.is_file():
        frame = pd.read_csv(MAGIC_UCI_URL, header=None, names=MAGIC_COLUMNS)
    else:
        frame = pd.read_csv(path, index_col=0)
    frame = frame.drop_duplicates().reset_index(drop=True)
    if set(frame["class"].unique()) != {"g", "h"}:
        raise ValueError("В MAGIC ожидаются метки g (гамма-сигнал) и h (адронный фон).")
    split = split_data(frame, target="class", stratify=True, random_state=random_state)
    return replace(
        split, y_train=split.y_train.eq("g"), y_val=split.y_val.eq("g"),
        y_test=split.y_test.eq("g"),
    )


class Dataset:
    "Читает CSV и готовит разбиение 60/20/20."

    def __init__(self, path, *, target="class", index_col=None, random_state=RANDOM_STATE):
        self.path = PROJECT_DIR / path
        self.target = target
        self.index_col = index_col
        self.random_state = random_state

    def load(self):
        self.raw = pd.read_csv(self.path, index_col=self.index_col)
        if self.target not in self.raw.columns:
            raise ValueError(f"В {self.path.name} нет целевой колонки {self.target!r}.")

        self.feature_columns = self.raw.columns.drop(self.target).tolist()
        self.cleaned = self.raw.drop_duplicates().reset_index(drop=True)
        self.X, self.y = self.xy(self.cleaned)

        split = split_data(
            self.cleaned, target=self.target, stratify=True,
            random_state=self.random_state,
        )
        self.train = self.cleaned.loc[split.X_train.index]
        self.val = self.cleaned.loc[split.X_val.index]
        self.test = self.cleaned.loc[split.X_test.index]
        return self.raw, self.train, self.val, self.test

    def xy(self, frame):
        "Отделяет признаки от исходных меток в выбранной таблице."
        return frame[self.feature_columns], frame[self.target]
