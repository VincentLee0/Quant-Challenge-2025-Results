import itertools
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA as Arima
from sklearn.metrics import r2_score
import numpy as np
from tqdm import tqdm


class ArimaModel:
    def __init__(self, p=5, d=1, q=0):
        self.order = (p, d, q)
        self.models = []
        self.fitted_models = []
        self.n_targets = 2  # two target variables Y1 and Y2

    def fit(self, y_train, exog_train=None):
        self.models = []
        self.fitted_models = []
        for i in range(self.n_targets):
            model = Arima(y_train[:, i], order=self.order, exog=exog_train)
            fitted_model = model.fit()
            self.fitted_models.append(fitted_model)
        return self

    def predict(self, n_steps, exog_pred=None):
        predictions = []
        for fitted_model in self.fitted_models:
            forecast = fitted_model.forecast(steps=n_steps, exog=exog_pred)
            predictions.append(forecast)
        return np.column_stack(predictions)

    def score(self, y_true, y_pred):
        scores = []
        for i in range(self.n_targets):
            score = r2_score(y_true[:, i], y_pred[:, i])
            scores.append(score)
        return np.mean(scores)


train_files = "Quant_Research/data/train.csv"
test_files = "Quant_Research/data/test.csv"


def load_and_split_data_validation(train_files, val_split_ratio=0.8):

    train_df = pd.read_csv(train_files)
    target_cols = ['Y1', 'Y2']
    feature_cols = [
        col for col in train_df.columns if col not in ["time", "Y1", "Y2"]]

    features = train_df[feature_cols].values
    target = train_df[target_cols].values

    split_idx = int(len(train_df) * val_split_ratio)

    X_train, X_val = features[:split_idx], features[split_idx:]
    y_train, y_val = target[:split_idx], target[split_idx:]

    return X_train, y_train, X_val, y_val


def load_and_split_data_prediction(train_files, test_files):
    train_df = pd.read_csv(train_files)
    test_df = pd.read_csv(test_files)
    target_cols = ['Y1', 'Y2']
    feature_cols = [
        col for col in train_df.columns if col not in ["time", "Y1", "Y2"]]
    X_train = train_df[feature_cols].values
    y_train = train_df[target_cols].values
    X_test = test_df[feature_cols].values

    return X_train, y_train, X_test


def find_best_parameters():
    X_train, y_train, X_val, y_val = load_and_split_data_validation(
        train_files=train_files)
    print("Data loaded.")
    best_score = -np.inf
    best_params = None

    p_values = range(4, 6)
    d_values = range(0, 2)
    q_values = range(0, 2)

    param_combinations = list(itertools.product(p_values, d_values, q_values))
    for p, d, q in tqdm(param_combinations, desc="Tuning ARIMA parameters"):
        try:
            order = (p, d, q)
            model = ArimaModel(p=p, d=d, q=q)
            model.fit(y_train, exog_train=X_train)
            predictions = model.predict(len(X_val), exog_pred=X_val)
            score = model.score(y_val, predictions)
            if score > best_score:
                best_score = score
                best_params = order
        except:
            continue
    print(f"Best ARIMA parameters: {best_params} with R2 score: {best_score}")
    return best_params


def validate_model():
    X_train, y_train, X_val, y_val = load_and_split_data_validation(
        train_files=train_files)

    model = ArimaModel(p=5, d=1, q=2)
    model.fit(y_train, exog_train=X_train)

    predictions = model.predict(len(X_val), exog_pred=X_val)

    scores = model.score(y_val, predictions)
    print("R2 Scores:", scores)


def train_predict():
    X_train, y_train, X_test = load_and_split_data_prediction(
        train_files=train_files, test_files=test_files)

    print(1)

    model = ArimaModel(p=5, d=1, q=2)
    model.fit(y_train, exog_train=X_train)

    print(2)
    predictions = model.predict(len(X_test), exog_pred=X_test)
    print(3)
    test_df_ids = pd.read_csv(test_files)
    submission_df = pd.DataFrame({
        'id': test_df_ids['id'],
        'Y1': predictions[:, 0],
        'Y2': predictions[:, 1]
    })
    print(4)
    submission_df.to_csv(
        "Quant_Research/data/submission_arima.csv", index=False)


if __name__ == "__main__":
    # find_best_parameters()
    # validate_model()
    train_predict()
