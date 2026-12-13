from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


RANDOM_STATE = 42
PROJECT_DIR = Path(__file__).resolve().parent
MAGIC_CSV = PROJECT_DIR / 'data' / 'telescope_data.csv' # Classification
DIABETS_CSV = PROJECT_DIR / 'data' / 'diabetes_binary_5050split_health_indicators_BRFSS2015.csv' # Classification
HOUSING_CSV = PROJECT_DIR / 'data' / 'housing.csv' # Regression
DIAMONDS_CSV = PROJECT_DIR / 'data' / 'diamonds.csv' # Regression 

class Dataset:
    def __init__(
        self, path=None, *, frame=None, target='class', index_col=None,
        stratify=False, positive_label=None, test_size=0.2, val_size=0.2,
        random_state=RANDOM_STATE,
    ):
        if (path is None) == (frame is None):
            raise ValueError('Укажите путь к CSV или передайте таблицу.')
        if not 0 < test_size < 1 or not 0 < val_size < 1 - test_size:
            raise ValueError('Доли валидации и теста должны быть положительными, а их сумма меньше 1.')

        self.path = PROJECT_DIR / path if path is not None else None
        self.frame = frame
        self.target = target
        self.index_col = index_col
        self.stratify = stratify
        self.positive_label = positive_label
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state

    def load(self): 
        if self.path is None:
            self.raw = self.frame.copy()
        else:
            self.raw = pd.read_csv(self.path, index_col=self.index_col)

        if self.target not in self.raw.columns:
            raise ValueError(f'В таблице нет целевой колонки {self.target!r}.')

        self.cleaned = self.raw.drop_duplicates().reset_index(drop=True)
        self.feature_columns = self.cleaned.columns.drop(self.target).tolist()
        X = self.cleaned[self.feature_columns]
        y = self.cleaned[self.target]

        X_train_val, self.X_test, y_train_val, self.y_test = train_test_split(
            X, y, test_size=self.test_size,
            stratify=y if self.stratify else None, random_state=self.random_state,
        )
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_train_val, y_train_val, test_size=self.val_size / (1 - self.test_size),
            stratify=y_train_val if self.stratify else None, random_state=self.random_state,
        )

        if self.positive_label is not None:
            self.y_train = self.y_train.eq(self.positive_label)
            self.y_val = self.y_val.eq(self.positive_label)
            self.y_test = self.y_test.eq(self.positive_label)

        return self


