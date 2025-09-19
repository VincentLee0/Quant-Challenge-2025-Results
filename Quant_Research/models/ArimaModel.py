import pandas as pd
from statsmodels.tsa.arima.model import ARIMA as Arima
from sklearn.metrics import r2_score
import numpy as np


class ArimaModel:
    def __init__(self, p=5, d=1, q=0):
        self.order = (p, d, q)
        self.models = []
        self.fitted_models = []
        self.n_targets = 2  # two target variables Y1 and Y2

    def fit(self, y_train):
        self.models = []
        self.fitted_models = []
        for i in range(self.n_targets):
            model = Arima(y_train[:, i], order=self.order)
            model = model.fit()
            self.models.append(model)
            self.fitted_models.append(model)
        return self

    def predict(self, n_steps):
        predictions = []
        for fitted_model in self.fitted_models:
            forecast = fitted_model.forecast(steps=n_steps)
            predictions.append(forecast)
        return np.column_stack(predictions)

    def score(self, y_true, y_pred):
        scores = {}
        target_names = ['Y1', 'Y2']
        for i, target in enumerate(target_names):
            score = r2_score(y_true[:, i], y_pred[:, i])
            scores[target] = score
        return scores


def load_and_split_data(train_files="Quant_Research/data/train.csv", test_files="Quant_Research/data/test.csv"):

    train_df = pd.read_csv(train_files)
    y_test = pd.read_csv(test_files)

    target_cols = ['Y1', 'Y2']

    y_train = train_df[target_cols].values

    return y_train, y_test


def validate_model():
    y_train, y_test = load_and_split_data(
        "Quant_Research/data/train.csv", "Quant_Research/data/test.csv")

    model = ArimaModel(p=5, d=1, q=0)
    model.fit(y_train)

    predictions = model.predict(len(y_test))

    scores = model.score(y_test.values, predictions)
    print("R2 Scores:", scores)


def train_predict():
    y_train, y_test = load_and_split_data(
        "Quant_Research/data/train.csv", "Quant_Research/data/test.csv")

    model = ArimaModel(p=5, d=1, q=0)
    model.fit(y_train)

    predictions = model.predict(len(y_test))

    submission_df = y_test.copy()
    submission_df['Y1'] = predictions[:, 0]
    submission_df['Y2'] = predictions[:, 1]
    submission_df.to_csv(
        "Quant_Research/data/submission_arima.csv", index=False)

    scores = model.score(y_test, predictions)
    print("R2 Scores:", scores)


if __name__ == "__main__":
    validate_model()
    train_predict()
