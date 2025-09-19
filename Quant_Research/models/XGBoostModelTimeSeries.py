import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import r2_score
import warnings

<<<<<<< HEAD
# turned of pandas warnings cause ts annoying
warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)
=======
df = pd.read_csv("Quant_Research/data/train.csv")
X = df.drop(["time", "Y1", "Y2"], axis=1)
y = df[["Y1", "Y2"]]
>>>>>>> 7d950df6ab1ac3564b92cc73d261319e143f2a80

# add positional encoding cause google said it good
def add_positional_encoding(df, periods=(8,16,32,64,128,512,1024)):
    t = df['time'].values
    for P in periods:
        df[f'sin_{P}'] = np.sin(2 * np.pi * t / P)
        df[f'cos_{P}'] = np.cos(2 * np.pi * t / P)
    return df

# add lag, which is just previous time data
def add_lag_features(df, cols, lags=(1,2,3,6,12,24,48,96)):
    for col in cols:
        for lag in lags:
            df[f'{col}_lag{lag}'] = df[col].shift(lag)
    return df

# add rolling statistics cause its good apparently
def add_rolling_features(df, cols, windows=(4,8,16,32,64)):
    for col in cols:
        s = df[col].shift(1)
        for w in windows:
            df[f'{col}_rollmean{w}'] = s.rolling(w).mean()
            df[f'{col}_rollstd{w}'] = s.rolling(w).std()
    return df

# add all them extra features
def build_features(df_all, base_features):
    df_all = df_all.copy()

    df_all = df_all.sort_values("time").reset_index(drop=True)

    df_all = add_positional_encoding(df_all)
    df_all = add_lag_features(df_all, base_features)
    df_all = add_rolling_features(df_all, base_features)

    df_all = df_all.iloc[96:].reset_index(drop=True)
    return df_all

def process_data(val_fraction):
    train = pd.read_csv("../data/train.csv")
    test = pd.read_csv("../data/test.csv").drop(columns=["id"])

<<<<<<< HEAD
    base_features = test.columns

    train["split"] = "train"
    test["split"] = "test"
    # combine the two to treat train data as happening before test in the extra features
    combined = pd.concat([train, test], ignore_index=True, sort=False)
    combined = build_features(combined, base_features)

    train = combined[combined['split']=='train'].copy()
    test_df = combined[combined['split']=='test'].copy()

    x_cols = [c for c in combined.columns if c not in ["time", "split", "Y1", "Y2"]]

    train = train.sort_values("time").reset_index(drop=True)
    test_df = test_df.sort_values("time").reset_index(drop=True)

    n_val = int(len(train) * val_fraction)

    train_df = train.iloc[:-n_val].copy()
    val_df = train.iloc[-n_val:].copy()

    x_train = train_df[x_cols]
    y_train = train_df[["Y1", "Y2"]]

    x_val = val_df[x_cols]
    y_val = val_df[["Y1", "Y2"]]


    x_test = test_df[x_cols]

    return x_train, y_train, x_val, y_val, x_test

def fit_models(x_train, y_train, x_val, y_val):
    models = {}
    for target in ["Y1", "Y2"]:
        model = xgb.XGBRegressor(
            n_estimators=2000,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=42,
            device="cuda",
            eval_metric="rmse",
            objective="reg:squarederror"
        )

        model.fit(
            x_train, y_train[target],
            eval_set=[(x_val, y_val[target])],
            verbose=100
        )

        models[target] = model

        val_pred = model.predict(x_val)
        print(f"{target} validation r2 : {r2_score(y_val[target], val_pred):.5f}")

    return models

x_train, y_train, x_val, y_val, x_test = process_data(0.1)
models = fit_models(x_train, y_train, x_val, y_val)

y1_pred = models["Y1"].predict(x_test)
y2_pred = models["Y2"].predict(x_test)

submission = pd.DataFrame({
    "id":np.arange(1, len(y1_pred)+1),
    "Y1":y1_pred,
    "Y2":y2_pred
})

submission.to_csv(
    "submission.csv",
    index=False,
    float_format="%.6f"
)
=======
y_pred = model.predict(x_train)
score = r2_score(y_train, y_pred)
print(score)
>>>>>>> 7d950df6ab1ac3564b92cc73d261319e143f2a80
