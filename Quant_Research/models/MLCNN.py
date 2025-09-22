import os
import random
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

TRAIN = "Quant_Research/data/train.csv"
TEST = "Quant_Research/data/test.csv"
OUT = "submission.csv"
SEED = 42
WINDOW = 64
BATCH = 256
EPOCHS = 39
LR = 1e-3
VAL_RATIO = 0.2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if DEVICE.type == "cuda":
    torch.cuda.manual_seed_all(SEED)

train_df = pd.read_csv(TRAIN)
test_df = pd.read_csv(TEST)

target_cols = ["Y1", "Y2"]
feature_cols = [c for c in train_df.columns if c not in ["time", "Y1", "Y2"]]

train_feats = train_df[feature_cols].values.astype(np.float32)
train_targets = train_df[target_cols].values.astype(np.float32)
test_feats = test_df[feature_cols].values.astype(np.float32)

scaler = StandardScaler()
scaler.fit(train_feats)
train_feats_s = scaler.transform(train_feats)
test_feats_s = scaler.transform(test_feats)


def build_windows(features, end_indces, window):
    n_samples = len(end_indces)
    n_features = features.shape[1]
    X = np.zeros((n_samples, window, n_features), dtype=np.float32)
    for i, end in enumerate(end_indces):
        start = max(0, end - window + 1)
        pad_len = window - (end - start + 1)
        if pad_len > 0:
            pad = np.repeat(features[0:1], pad_len, axis=0)
            seq = np.vstack([pad, features[start:end+1]])
        else:
            seq = features[start:end+1]
        X[i] = seq
    return X


n_total = len(train_feats_s)
val_start_idx = int(n_total*(1-VAL_RATIO))

end_indices_all = np.arange(n_total)
train_end_indices = end_indices_all[WINDOW-1:val_start_idx]
val_end_indices = end_indices_all[val_start_idx:n_total]

X_train_seq = build_windows(train_feats_s, val_end_indices, WINDOW)
y_train_Y1 = train_targets[train_end_indices, 0]
y_train_Y2 = train_targets[train_end_indices, 1]

X_val_seq = build_windows(train_feats_s, val_end_indices, WINDOW)
y_val_Y1 = train_targets[val_end_indices, 0]
y_val_Y2 = train_targets[val_end_indices, 1]

concat_feats = np.vstack([train_feats_s, test_feats_s])
test_start_idx = len(train_feats_s)
test_end_indices = np.arange(test_start_idx, test_start_idx+len(test_feats_s))
X_test_seq = build_windows(concat_feats, test_end_indices, WINDOW)


class SeqDataset(Dataset):
    def __init__(self, X, y=None):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].transpose(1, 0).copy()
        if self.y is None:
            return torch.from_numpy(x)
        return torch.from_numpy(x), torch.tensor(self.y[idx], dtype=torch.float32)


train_loader_Y2 = DataLoader(SeqDataset(
    X_train_seq, y_train_Y2), batch_size=BATCH, shuffle=False, drop_last=False)
val_loader_Y2 = DataLoader(SeqDataset(
    X_val_seq, y_val_Y2), batch_size=BATCH, shuffle=False)

train_loader_Y1 = DataLoader(SeqDataset(
    X_train_seq, y_train_Y1), batch_size=BATCH, shuffle=False, drop_last=False)
val_loader_Y1 = DataLoader(SeqDataset(
    X_val_seq, y_val_Y1), batch_size=BATCH, shuffle=False)

test_loader_common = DataLoader(SeqDataset(
    X_test_seq, None), batch_size=BATCH, shuffle=False)

n_features = train_feats_s.shape[1]


class CNNRegressor(nn.Module):
    def __init__(self, in_channels, seq_len, channels=(128, 256, 256), kernel=3, dropout=0.2):
        super().__init__()
        layers = []
        c_in = in_channels
        for c_out in channels:
            layers.append(
                nn.Conv1d(c_in, c_out, kernel_size=kernel, padding=kernel//2))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.BatchNorm1d(c_out))
            layers.append(nn.MaxPool1d(2))
            layers.append(nn.Dropout(dropout))
            c_in = c_out
        self.conv = nn.Sequential(*layers)

        L = seq_len
        for _ in channels:
            L = (L+1)//2
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c_in * L, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        z = self.conv(x)
        return self.head(z).squeeze(-1)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=10000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-np.log(10000.0)/d_model))
        pe[:, 0::2] = torch.sin(pos*div)
        pe[:, 1::2] = torch.cos(pos*div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        seq_len = x.size(0)
        x = x+self.pe[:seq_len, :].unsqueeze(1)
        return x


class TransformerRegressor(nn.Module):
    def __init__(self, in_features, d_model=128, nhead=8, num_layers=3, dim_feedforward=256, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(in_features, d_model)
        self.pos = PositionalEncoding(d_model, max_len=5000)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                   dim_feedforward=dim_feedforward,
                                                   dropout=dropout, batch_first=False)
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        x = x.permute(2, 0, 1)
        x = self.input_proj(x)
        x = self.pos(x)
        z = self.transformer(x)
        last = z[-1]
        return self.head(last).squeeze(-1)


cnn = CNNRegressor(in_channels=n_features, seq_len=WINDOW).to(DEVICE)
transf = TransformerRegressor(in_features=n_features).to(DEVICE)


def train_one(model, loader, opt, scaler=None):
    model.train()
    total = 0.0
    losses = 0.0
    for batch in loader:
        x, y = batch
        x = x.to(DEVICE)
        y = y.to(DEVICE)
        opt.zero_grad()
        pred = model(x)
        loss = nn.MSELoss()(pred, y)
        loss.backward()
        opt.step()
        losses += loss.item() * x.size(0)
        total += x.size(0)
    return losses / total


def eval_model(model, loader):
    model.eval()
    ys = []
    preds = []
    with torch.no_grad():
        for batch in loader:
            x, y = batch
            x = x.to(DEVICE)
            out = model(x).cpu().numpy()
            preds.append(out)
            ys.append(y.numpy())
    y_true = np.concatenate(ys).ravel()
    y_pred = np.concatenate(preds).ravel()
    mse = np.mean((y_true - y_pred)**2)
    r2 = r2_score(y_true, y_pred)
    return mse, r2, y_true, y_pred


def predict_test(model, loader):
    model.eval()
    preds = []
    with torch.no_grad():
        for batch in loader:
            x = batch.to(DEVICE)
            out = model(x).cpu().numpy()
            preds.append(out)
    return np.concatenate(preds).ravel()


opt_cnn = torch.optim.Adam(cnn.parameters(), lr=LR, weight_decay=1e-5)
# sch_cnn = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_cnn, patience=3, factor=0.5, verbose=False)
sch_cnn = torch.optim.lr_scheduler.ReduceLROnPlateau(
    opt_cnn, patience=3, factor=0.5)
best_val_r2_cnn = -1e9
best_cnn_state = None


for epoch in range(1, EPOCHS+1):
    train_loss = train_one(cnn, train_loader_Y2, opt_cnn)
    val_mse, val_r2, _, _ = eval_model(cnn, val_loader_Y2)
    sch_cnn.step(val_mse)
    if val_r2 > best_val_r2_cnn:
        best_val_r2_cnn = val_r2
        best_cnn_state = {k: v.cpu().clone()
                          for k, v in cnn.state_dict().items()}
    print(f"Epoch {epoch:02d} CNN Y2 train_loss = {train_loss:.6f} val_mse = {val_mse:.6f} val_r2={val_r2:.4f}")

if best_cnn_state is not None:
    cnn.load_state_dict(best_cnn_state)

opt_tr = torch.optim.Adam(transf.parameters(), lr=LR, weight_decay=1e-5)
# sch_tr = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_tr, patience= 3, factor = 0.5, verbose=False)
sch_tr = torch.optim.lr_scheduler.ReduceLROnPlateau(
    opt_tr, patience=3, factor=0.5)
best_val_r2_tr = -1e9
best_tr_state = None

for epoch in range(1, EPOCHS+1):
    train_loss = train_one(transf, train_loader_Y1, opt_tr)
    val_mse, val_r2, _, _ = eval_model(transf, val_loader_Y1)
    sch_tr.step(val_mse)
    if val_r2 > best_val_r2_tr:
        best_val_r2_tr = val_r2
        best_tr_state = {k: v.cpu().clone()
                         for k, v in transf.state_dict().items()}
    print(f"Epoch {epoch:020d} Transf Y1 train_loss={train_loss:.6f} val_mse = {val_mse:.6f} val_r2={val_r2:.4f}")

if best_tr_state is not None:
    transf.load_state_dict(best_tr_state)

y2_test = predict_test(cnn, test_loader_common)
y1_test = predict_test(transf, test_loader_common)

y1_test = y1_test[:len(test_df)]
y2_test = y2_test[:len(test_df)]

submission = pd.DataFrame({
    "id": test_df["id"],
    "Y1": y1_test,
    "Y2": y2_test
})

submission.to_csv(OUT, index=False)
print("Saved predictions to ", OUT)
