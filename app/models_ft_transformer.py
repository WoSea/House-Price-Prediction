import os
import torch
from torch import nn
from sklearn.metrics import mean_absolute_error
import joblib
import numpy as np

MODEL_PATH = "models/ft_transformer.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class FTTransformer(nn.Module):
    def __init__(self, n_features, d_token=64, n_heads=8, n_layers=3, dropout=0.1):
        super().__init__()
        self.n_features = n_features
        self.d_token = d_token

        # Tokenizer: map each feature (scalar) => vector d_token
        self.feature_embed = nn.Linear(1, d_token)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token, nhead=n_heads, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.norm = nn.LayerNorm(d_token)
        self.head = nn.Linear(d_token, 1)

    def forward(self, x):
        # x: (B, n_features)
        B, F = x.shape
        x = x.unsqueeze(-1)                # (B, F, 1)
        tokens = self.feature_embed(x)     # (B, F, d_token)
        h = self.encoder(tokens)           # (B, F, d_token)
        h = self.norm(h)
        h_pool = h.mean(dim=1)            # (B, d_token)
        out = self.head(h_pool).squeeze(-1)
        return out


def train_ft_transformer(X_train, y_train, X_val, y_val, epochs=50, batch_size=128, lr=1e-3):
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    X_val = torch.tensor(X_val, dtype=torch.float32)
    y_val = torch.tensor(y_val, dtype=torch.float32)

    n_features = X_train.shape[1]
    model = FTTransformer(n_features=n_features).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.L1Loss()  # MAE

    model.train()
    n = X_train.size(0)
    for epoch in range(1, epochs + 1):
        idx = torch.randperm(n)
        X_train = X_train[idx]
        y_train = y_train[idx]

        epoch_loss = 0.0
        for i in range(0, n, batch_size):
            xb = X_train[i : i + batch_size].to(DEVICE)
            yb = y_train[i : i + batch_size].to(DEVICE)

            preds = model(xb)
            loss = loss_fn(preds, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)

        epoch_loss /= n
        # simple val eval
        model.eval()
        with torch.no_grad():
            val_preds = model(X_val.to(DEVICE)).cpu().numpy()
            val_mae = mean_absolute_error(y_val, val_preds)
        model.train()
        print(f"[FT-Transformer] Epoch {epoch}, train_loss={epoch_loss:.4f}, val_MAE={val_mae:.4f}")

    os.makedirs("models", exist_ok=True)
    torch.save({"model_state": model.state_dict(), "n_features": n_features}, MODEL_PATH)
    return model


def load_ft_transformer():
    if not os.path.exists(MODEL_PATH):
        return None
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
    n_features = ckpt["n_features"]
    model = FTTransformer(n_features=n_features).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def eval_ft_transformer(X_test, y_test):
    model = load_ft_transformer()
    if model is None:
        raise RuntimeError("Model FT-Transformer is not trained.")
    X_test = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        preds = model(X_test).cpu().numpy()
    mae = mean_absolute_error(y_test, preds)
    return float(mae)


def predict_ft_transformer(X):
    model = load_ft_transformer()
    if model is None:
        raise RuntimeError("Model FT-Transformer is not trained.")
    X = torch.tensor(X, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        preds = model(X).cpu().numpy()
    return preds.tolist()
