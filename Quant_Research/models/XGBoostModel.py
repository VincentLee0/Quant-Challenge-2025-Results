import xgboost
import numpy as np
from sklearn.metrics import r2_score, make_scorer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.multioutput import MultiOutputRegressor
import pandas as pd

data_train = pd.read_csv("Quant_Research/data/train.csv")

x_train = data_train.drop(['time', 'Y1', 'Y2'], axis=1)
y_train = data_train[['Y1', 'Y2']]

data_test = pd.read_csv("Quant_Research/data/test.csv")
x_test = data_test.drop(['id', 'time'], axis=1)

# x_train, x_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42)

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

# scorer = make_scorer(r2_score, greater_is_better=True)

# param_grid = {
#     "estimator__n_estimators": [100, 1000],
#     "estimator__max_depth": [3, 10],
#     "estimator__learning_rate": [0.001, 0.1],
#     "estimator__subsample": [0, 1.0]
# }

# grid_search = GridSearchCV(
#     multi_reg,
#     param_grid,
#     scoring=scorer,
#     cv=5,
#     n_jobs=-1,
#     verbose=1,
#     refit=True
# )

# grid_search.fit(x_train, y_train)

# print("Best params:", grid_search.best_params_)

# model = grid_search.best_estimator_

y_pred = model.predict(x_train)
score = r2_score(y_train, y_pred)
print(score)

y_pred = model.predict(x_test)

ids = np.arange(1, y_pred.shape[0] + 1).reshape(-1, 1)
out = np.hstack([ids, y_pred])

np.savetxt(
    "XGBoostModelCSV.csv",
    out,
    delimiter=",",
    fmt=["%d", "%.10f", "%.10f"],
    header="id,Y1,Y2",
    comments=""
)
