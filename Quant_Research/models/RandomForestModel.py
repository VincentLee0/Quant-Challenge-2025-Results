import xgboost
import numpy as np
from dataProcessor import divide_data
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score, make_scorer
from sklearn.model_selection import GridSearchCV

x_train, y_train, x_test, y_test, _, _ = divide_data(0.9, 0.1)

xgb_reg = RandomForestRegressor(
    n_estimators = 100,
    max_depth = 10,
    max_samples = 1.0,
    random_state = 42,
    n_jobs = -1
)

model = MultiOutputRegressor(xgb_reg)

model.fit(x_train, y_train)

# model = multi_reg.fit(x_train, y_train)

# scorer = make_scorer(r2_score, greater_is_better = True)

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

y_pred = model.predict(x_test)


score = r2_score(y_test, y_pred)

print(score)