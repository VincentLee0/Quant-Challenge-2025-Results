import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score
import joblib
import warnings

warnings.filterwarnings("ignore")

RANDOM_STATE = 42

data_train = pd.read_csv("train.csv")
x_train = data_train.drop(['time','Y1','Y2'], axis = 1)
y_train = data_train[['Y1','Y2']]

data_test = pd.read_csv("test.csv")
x_test = data_test.drop(['id','time'], axis = 1)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA()),
    ("reg"), MultiOutputRegressor(Ridge(random_state=RANDOM_STATE))
])

max_components = min(x_train.shape[1], 60) #limited max, can adjust if need be

n_components_grid = list(set([
    1,
    min(5, max_components),
    min(10, max_components),
    min(20, max_components),
    max_components
] + list(range(2, min(25, max_components) + 1))))

n_components_grid = sorted([c for c in n_components_grid if 1 <= c <= max_components])

param_grid = {
    "pca__n_components": n_components_grid,
    "reg__estimator__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]
}

#Grid search 5-fold CV, optimise R^2

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    scoring = "r2",
    cv = 5,
    n_jobs = -1,
    verbose = 2,
    refit = True
)

print("Start GridSearchCV for PCR...")
grid_search.fit(x_train, y_train)


print("\n Grid Search complete")
print("Best CV R^2", grid_search.best_score_)
print("Best params:", grid_search.best_params_)

model = grid_search.best_estimator_

y_train_pred = model.predict(x_train)
train_r2 = r2_score(y_train, y_train_pred)
print(f"Train R^2: {train_r2}")

y_test_pred = model.predict(x_test)

ids = np.arrange(1, y_test_pred.shape[0] + 1).reshape(-1, 1)
out = np.hstack([ids, y_test_pred])

np.savetxt(
    "PCRModoelCSV.csv",
    out,
    delimiter=",",
    fmt=["%d", "%.10f", "%.10f"],
    header="id,Y1,Y2",
    comments=""
)

print("Prediction saved to PCRModelCSV.csv")