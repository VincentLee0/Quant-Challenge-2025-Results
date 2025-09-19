import xgboost
import numpy as np
from dataProcessor import divide_data
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score

x_train, y_train, x_val, y_val, x_test, y_test = divide_data(0.9, 0.1)

print(x_train.shape, y_train.shape)
print(x_val.shape, y_val.shape)
print(x_test.shape, y_test.shape)

# xgb_reg = xgboost.XGBRegressor()

# multi_reg = MultiOutputRegressor(xgb_reg)

# multi_reg.fit(x_train, y_train)

