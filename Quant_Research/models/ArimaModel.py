from statsmodels.tsa.arima.model import ARIMA
from dataProcessor import divide_data
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


class ArimaModel:
    def __init__(self, order=(5, 1, 0)):
        self.order = order
        self.model = None
        self.fitted_model = None

    def fit(self, x_train, y_train):
        self.model = ARIMA(endog=y_train, exog=x_train, order=self.order)
        self.fitted_model = self.model.fit()
        return self.fitted_model

    def predict(self, x_test):
        if self.fitted_model is not None:
            return self.fitted_model.forecast(steps=len(x_test), exog=x_test)
        else:
            raise ValueError("Model is not fitted yet.")
    # R^2 score

    def evaluate(self, y_true, y_pred):
        r2 = r2_score(y_true, y_pred)
        return {"R2": r2}


def main():
    x_train, y_train, x_val, y_val, x_test, y_test = divide_data(0.8, 0.1)

    arima_model = ArimaModel(order=(5, 1, 0))
    arima_model.fit(x_train, y_train)

    y_pred = arima_model.predict(x_test)

    metrics = arima_model.evaluate(y_test, y_pred)
    print("Evaluation Metrics:", metrics)
    for metric, value in metrics.items():
        print(f"{metric}: {value}")


if __name__ == "__main__":
    main()
