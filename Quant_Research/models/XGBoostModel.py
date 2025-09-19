import xgboost
import numpy as np
from dataProcessor import divide_data
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score

x_train, y_train, x_test, y_test, _, _ = divide_data(0.9, 0.1)

xgb_reg = xgboost.XGBRegressor()

multi_reg = MultiOutputRegressor(xgb_reg)

multi_reg.fit(x_train, y_train)

