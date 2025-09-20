import pandas as pd
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

TRAIN = "Quant_Research/data/train.csv"
TEST = "Quant_Research/data/test.csv"
OUT = "Quant_Research/data/Submission_ML.csv"


def create_lag_features(df, cols, lags):
    df = df.copy()

    for lag in range(1, lags + 1):
        for c in cols:
            df[f'{c}_lag_{lag}'] = df[c].shift(lag)
    for window in [3, 7, 14]:
        for c in cols:
            df[f"{c}_roll{window}"] = df[c].rolling(window).mean()
    return df


class TabularDataset(Dataset):
    def __init__(self, X, y=None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = None
        if y is not None:
            self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.y is not None:
            return self.X[idx], self.y[idx]
        else:
            return self.X[idx]


class MLP(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, out_features)
        )

    def forward(self, x):
        return self.net(x)


def train_model(model, train_loader, val_loader, epochs=50, lr=0.001, device="cpu"):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_state = None
    best_val = float('inf')

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for xb, yb, in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epoch}", leave=False):
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    val_loss += criterion(model(xb), yb).item()
            val_loss /= len(val_loader)

            if val_loss < best_val:
                best_val = val_loss
                best_state = model.state_dict()

            print(f"Epoch {epoch+1}/{epoch} | "
                  f"Train Loss: {running_loss/len(train_loader):.4f}"
                  f" | Val Loss: {val_loss:.4f}"
                  )
    model.load_state_dict(best_state)
    return model


def main():
    train = pd.read_csv(TRAIN)
    test = pd.read_csv(TEST)

    exclude = {"id", "Y1", "Y2"}
    numeric = [c for c in train.select_dtypes(
        include=np.number).columns if c not in exclude]
    if not numeric:
        numeric = [c for c in ["Y1", "Y2"] if c in train.columns]

    train_f = create_lag_features(
        train, numeric, lags=14).dropna().reset_index(drop=True)
    test_f = create_lag_features(
        test, numeric, lags=14).fillna(0).reset_index(drop=True)

    feat_cols = [c for c in train_f.columns if c not in exclude]
    if not feat_cols:
        train_f["idx"] = np.arange(len(train_f))
        test_f["idx"] = np.arange(len(test_f))
        feat_cols = ["idx"]

    X = train_f[feat_cols].values
    y = train_f[["Y1", "Y2"]].values

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(test_f[feat_cols].values)

    train_ds = TabularDataset(X_train, y_train)
    val_ds = TabularDataset(X_val, y_val)
    test_ds = TabularDataset(X_test)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLP(in_features=X_train.shape[1], out_features=2).to(device)

    model = train_model(model, train_loader, val_loader,
                        epochs=100, lr=0.001, device=device)

    model.eval()
    with torch.no_grad():
        val_preds = model(torch.tensor(
            X_val, dtype=torch.float32).to(device)).cpu().numpy()
    print("Validation R2:", r2_score(y_val, val_preds))
    with torch.no_grad():
        test_preds = model(torch.tensor(
            X_test, dtype=torch.float32).to(device)).cpu().numpy()

    submission = pd.DataFrame({
        "id": test["id"].values,
        "Y1": test_preds[:, 0],
        "Y2": test_preds[:, 1]
    })

    submission.to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
