import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV, cross_val_score
from sklearn.metrics import r2_score, make_scorer
import joblib
import warnings
import math

warnings.filterwarnings("ignore")

RANDOM_STATE = 42

train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

X_train = train_df.drop(columns = ["time","Y1", "Y2"])
y_train = train_df[["Y1","Y2"]]

X_test = test_df.drop(columns = ["id", "time"])

feature_names = X_train.columns.tolist()

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA()),
    ("reg", MultiOutputRegressor(Ridge(random_state=RANDOM_STATE)))
])

n_splits = 5
tscv = TimeSeriesSplit(n_splits=n_splits)

def avg_r2_scorer(y_true,y_pred):
    try:
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        if y_true.ndim == 1:
            y_true = y_true.reshape(-1, 1)
        if y_pred.ndim == 1:
            y_pred = y_pred.reshape(-1, 1)
        if y_true.shape != y_pred.shape:
            return -1e6
        r1 = r2_score(y_true[:,0], y_pred[:,0])
        r2 = r2_score(y_true[:,1], y_pred[:,1])
        if np.isnan(r1) or np.isnan(r2):
            return -1e6
        return 0.5*(r1 + r2)
    except Exception:
        return -1e6

scorer = make_scorer(avg_r2_scorer, greater_is_better=True)

max_components = min(X_train.shape[1], 60)
n_components_grid = sorted(list(set(
    [1, min(5,max_components), min(10, max_components), min(20, max_components), max_components] +
    list(range(2, min(25, max_components) + 1))
)))

param_grid = {
    "pca__n_components": n_components_grid,
    "reg__estimator__alpha": [0.01, 0.1, 1.0, 10.0, 50.0, 100.0]
}

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    scoring=scorer,
    cv = tscv,
    n_jobs = -1,
    verbose = 2,
    refit = True
)

print("Starting time series GridSearch")
grid_search.fit(X_train, y_train)

print("\n Grid Search Complete")
print("Best CV average R^2", grid_search.best_score_)
print("Best params", grid_search.best_params_)

best_model = grid_search.best_estimator_

#Some evaluation statistics that could help?
y_train_pred = best_model.predict(X_train)
train_r1 = r2_score(y_train["Y1"], y_train_pred[:, 0])
train_r2 = r2_score(y_train["Y2"], y_train_pred[:, 1])
print(f"Train R^2 Y1: {train_r1}  Y2: {train_r2} avg: {(train_r1 + train_r2) / 2}")

#Map the coefficients back
pca = best_model.named_steps["pca"]
reg_wrapper = best_model.named_steps["reg"]

n_comp = pca.n_components_
components = pca.components_
feature_importances = {}
if hasattr(reg_wrapper, "estimators_"):
    for target_idx, ridge in enumerate(reg_wrapper.estimators_):
        coefs_pca = ridge.coef_.reshape(-1)
        weights_original = components.T.dot(coefs_pca)
        abs_weights = np.abs(weights_original)
        ranked_idx = np.argsort(-abs_weights)
        feature_importances[f"Y{target_idx + 1}"] = pd.Series(weights_original, index=feature_names).sort_values(key = np.abs, ascending=False)
    
else:
    print("WARNING: reg wrapper has no estimators (model isn't fitted?)")

#More evaluation statistics
print("\n Top original-feature contributions")
for t, s in feature_importances.items():
    print(f"\n{t} top 10:")
    print(s.head(10).to_string())

y_test_pred = best_model.predict(X_test)

ids = np.arange(1, y_test_pred.shape[0] + 1).reshape(-1, 1)
out = np.hstack([ids, y_test_pred])

np.savetxt(
    "PCRTSModelCSV.csv",
    out,
    delimiter=",",
    fmt=["%d", "%.10f", "%.10f"],
    header="id,Y1,Y2",
    comments=""
)
print("Prediction saved to PCRTSModelCSV.csv")


