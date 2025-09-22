import pandas as pd
import numpy as np
import itertools
from tqdm import tqdm
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

class XGBModel:
    def __init__(self, n_estimators = 100, max_depth = 6, learning_rate = 0.1):
        self.params = {'n_estimators': n_estimators,
                       'max_depth': max_depth,
                       'learning_rate': learning_rate}
        self.models = []
        self.n_targets = 2
    
    def fit(self, X_train, y_train):
        #Trying to train more than one XGBoost model per target
        self.models = []
        for i in range(self.n_targets):
            model = XGBRegressor(**self.params, objective = 'reg:squarederror', random_state = 42)
            model.fit(X_train, y_train[:, i])
            self.models.append(model)
        
        return self

    def predict(self, X):
        preds = [] #?!?!?!?!?!? preds?!?!?!?!?!
        for model in self.models:
            pred = model.predict(X)
            preds.append(pred)
        return np.column_stack(preds)


    def score(self, y_true, y_pred):
        scores = []
        for i in range(self.n_targets):
            scores.append(r2_score(y_true[:, i], y_pred[:, i]))
        return np.mean(scores)

def load_and_split(train, test):
    train_df = pd.read_csv(train)
    feature_cols = [col for col in train_df.columns if col not in ["time", "Y1", "Y2"]]
    X_train = train_df[feature_cols].values
    y_train = train_df[["Y1", "Y2"]].values

    test_df = pd.read_csv(test)
    X_test = test_df[feature_cols].values
    test_ids = test_df['id']


    return X_train, y_train, X_test, test_ids

def gridsearch(train_file):
    X_train, y_train, X_val, y_val = load_and_split(train_file)
    best_score = -np.inf
    best_params = None

    n_estimator_options = [50,100]
    max_depth_options = [4,6]
    learning_rate = [0.1, 0.01]
    param_combinations = list(itertools.product(n_estimator_options, max_depth_options, learning_rate))

    for n_est, depth, lr in tqdm(param_combinations, desc="Tuning XGBoost params"):
        try:
            model = XGBModel(n_estimators=n_est, max_depth=depth, learning_rate=lr)
            model.fit(X_train, y_train)
            preds = model.predict(X_val)
            score = model.score(y_val, preds)
            if score > best_score:
                best_score = score
                best_params = (n_est, depth, lr)
        #Incase of resource limits, was worried about it
        except Exception as e:
            continue
    print(f"Best params: {best_params} with R2 = {best_score = :.4f}")
    return best_params

def validate_model(train_file, params=(100,6,0.1)):
    X_train, y_train, X_val, y_val = load_and_split(train_file)
    n_est, depth, lr = params
    model = XGBModel(n_estimators=n_est, max_depth=depth, learning_rate=lr)
    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    score_Y1 = r2_score(y_val[:, 0], preds[:, 0])
    score_Y2 = r2_score(y_val[:, 1], preds[:, 1])
    print(f"Validation R^2 - Y1: {score_Y1:.4f}, Y2: {score_Y2:.4f}, Mean: {model.score(y_val, preds):.4f}")


def train_predict(train_file, test_file, output_file, params = (100,6,0.1)):
    X_train, y_train, X_test, test_ids = load_and_split(train_file, test_file)
    n_est, depth, lr = params

    model = XGBModel(n_estimators = n_est, max_depth=depth, learning_rate=lr)
    model.fit(X_train, y_train)

    if X_test is not None:
        preds = model.predict(X_test)
        submission_df = pd.DataFrame({
            'id': test_ids,
            'Y1': preds[:, 0],
            'Y2': preds[:, 1]
        })
        submission_df.to_csv(output_file, index=False)
        print(f"Predictions saved to {output_file}")
    else:
        print("Test data not available, muppet")


if __name__ == "__main__":
    train_file = "train.csv"
    test_file = "test.csv"
    output_file = "submission.csv"

    best_params = gridsearch(train_file)

    validate_model(train_file, params=best_params)

    train_predict(train_file, test_file, output_file, params=best_params)


#Probably the most organised code ever written in mankind, but it doesn't work, maybe i'd fix tomorrow (probably won't, sorry gang)