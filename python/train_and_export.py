"""
Train a RandomForest (sklearn) and an MLP (PyTorch) on the same tabular dataset,
then export both to ONNX.

Dataset: sklearn breast_cancer (binary classification, 30 features, ~570 samples).
We pick this because it is small, deterministic, and lets us compare two very
different model families on identical inputs.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)

RNG = 42


def load_data():
    data = load_digits()
    X = data.data.astype(np.float32)
    y = data.target.astype(np.int64)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RNG, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)
    return X_train, X_test, y_train, y_test, scaler


class MLP(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 10),
        )

    def forward(self, x):
        return self.net(x)


def train_mlp(X_train, y_train, X_test, y_test) -> MLP:
    torch.manual_seed(RNG)
    model = MLP(X_train.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    Xt = torch.from_numpy(X_train)
    yt = torch.from_numpy(y_train)
    model.train()
    for epoch in range(200):
        opt.zero_grad()
        out = model(Xt)
        loss = loss_fn(out, yt)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        acc = (model(torch.from_numpy(X_test)).argmax(1).numpy() == y_test).mean()
    print(f"MLP test acc = {acc:.4f}")
    return model


def train_rf(X_train, y_train, X_test, y_test) -> RandomForestClassifier:
    rf = RandomForestClassifier(n_estimators=200, random_state=RNG, n_jobs=1)
    rf.fit(X_train, y_train)
    acc = (rf.predict(X_test) == y_test).mean()
    print(f"RF  test acc = {acc:.4f}")
    return rf


def export_rf_onnx(rf: RandomForestClassifier, n_features: int, path: Path):
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    initial_type = [("input", FloatTensorType([None, n_features]))]
    onx = convert_sklearn(
        rf,
        initial_types=initial_type,
        target_opset=17,
        options={id(rf): {"zipmap": False}},
    )
    path.write_bytes(onx.SerializeToString())


def export_mlp_onnx(model: MLP, n_features: int, path: Path):
    model.eval()
    dummy = torch.zeros(1, n_features, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )


def main():
    X_train, X_test, y_train, y_test, scaler = load_data()
    n_features = X_train.shape[1]

    rf = train_rf(X_train, y_train, X_test, y_test)
    mlp = train_mlp(X_train, y_train, X_test, y_test)

    joblib.dump(rf, MODELS / "rf.pkl")
    torch.save(mlp.state_dict(), MODELS / "mlp.pt")

    export_rf_onnx(rf, n_features, MODELS / "rf.onnx")
    export_mlp_onnx(mlp, n_features, MODELS / "mlp.onnx")

    # Save test set for cross-language benchmarking (same inputs everywhere).
    np.save(MODELS / "X_test.npy", X_test)
    np.save(MODELS / "y_test.npy", y_test)
    (MODELS / "meta.json").write_text(
        json.dumps({"n_features": int(n_features), "n_test": int(X_test.shape[0])})
    )
    print(f"Saved artifacts to {MODELS}")


if __name__ == "__main__":
    main()
