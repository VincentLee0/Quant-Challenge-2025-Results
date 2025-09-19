import xgboost
import numpy as np
from sklearn.metrics import r2_score, make_scorer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.multioutput import MultiOutputRegressor
import pandas as pd

df = pd.read_csv("Quant_Research/data/train.csv")
X = df.drop(["time", "Y1", "Y2"], axis=1)
y = df[["Y1", "Y2"]]

n = 10

x_train = []
y_train = []

for i in range(len(X) - n + 1):
    x_train.append(X[i:i+n])
    y_train.append(y[i+n-1:i+n])

x_train = np.array(x_train)
x_train = x_train.reshape(x_train.shape[0], -1)
y_train = np.array(y_train)
y_train = y_train.reshape(y_train.shape[0], -1)

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

xgb_reg = xgboost.XGBRegressor(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.5,
    colsample_bytree=0.8,
    random_state=42,
    objective='reg:squarederror',
)

multi_reg = MultiOutputRegressor(xgb_reg)

model = multi_reg.fit(x_train, y_train)

y_pred = model.predict(x_train)
score = r2_score(y_train, y_pred)
print(score)
