from statsmodels.tsa.arima.model import ARIMA
from dataProcessor import divide_data
import numpy as np
import pandas as pd


x_train, y_train, x_test, y_test = divide_data()


def train_arima_model(order=(5, 1, 0)):
    model = ARIMA(y_train, order=order)
    model_fit = model.fit()
    return model_fit


arima_model = train_arima_model()
predictions = arima_model.forecast(steps=len(y_test))

# calculate R^2 score


def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot)
