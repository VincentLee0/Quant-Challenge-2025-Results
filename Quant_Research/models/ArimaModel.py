from statsmodels.tsa.arima.model import ARIMA
from dataProcessor import divide_data


x_train, y_train, x_test, y_test = divide_data()
