import xgboost
import numpy as np
from sklearn.metrics import r2_score, make_scorer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.multioutput import MultiOutputRegressor
import pandas as pd

data = pd.read_csv("../data/train.csv")

X = data.drop(['time', 'Y1', 'Y2'], axis=1)

y = data[['Y1', 'Y2']]

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

xgb_reg = xgboost.XGBRegressor(
    n_estimators=150,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    objective='reg:squarederror',
)

multi_reg = MultiOutputRegressor(xgb_reg)

scorer = make_scorer(r2_score, greater_is_better=True)

param_grid = {
    "estimator__n_estimators": [100, 1000],
    "estimator__max_depth": [3, 10],
    "estimator__learning_rate": [0.001, 0.1],
    "estimator__subsample": [0, 1.0]
}

grid_search = GridSearchCV(
    multi_reg,
    param_grid,
    scoring=scorer,
    cv=5,
    n_jobs=-1,
    verbose=1,
    refit=True
)

grid_search.fit(x_train, y_train)

print("Best params:", grid_search.best_params_)

model = grid_search.best_estimator_

y_pred = model.predict(x_test)

r2 = r2_score(y_test, y_pred)

print(r2)

np.savetxt("XGBoostModelCSV.csv", y_pred, delimiter=",")