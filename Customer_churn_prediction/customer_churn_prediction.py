# -*- coding: utf-8 -*-

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import lightgbm as lgb
from sklearn.metrics import roc_auc_score


def convert(data, feature_list):
    for f in feature_list:
        data[f] = data[f].replace({"Yes": 1, "No": 0}).astype(int)
    return data


class ChurnDataset(Dataset):
    def __init__(self, features, targets):
        self.X = torch.from_numpy(features.values).float()
        self.y = torch.tensor(
            targets.values if isinstance(targets, pd.Series) else targets,
            dtype=torch.float32
        ).view(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class ChurnPred(nn.Module):
    def __init__(self, input_size, loss_fn):
        super().__init__()
        self.loss_fn = loss_fn
        self.net = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, xb):
        return self.net(xb)

    def validation(self, batch):
        data, label = batch
        pred = self(data)
        loss = self.loss_fn(pred, label)
        acc = accuracy(pred, label)
        return {"val_loss": loss, "val_acc": acc}


def accuracy(output, label):
    probs = torch.sigmoid(output)
    preds = (probs > 0.5).float()
    return torch.sum(preds == label).item() / len(label)


def evaluate(model, val_dl):
    model.eval()
    with torch.no_grad():
        val_per_epoch = [model.validation(batch) for batch in val_dl]
    model.train()
    val_loss = [x["val_loss"] for x in val_per_epoch]
    val_acc = [x["val_acc"] for x in val_per_epoch]
    return sum(val_loss) / len(val_loss), sum(val_acc) / len(val_acc)


class LightGBMChurn:
    def __init__(self, n_estimators=1000, learning_rate=0.05, max_depth=5, random_state=0):
        self.model = LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=random_state,
        )
        self.scaler = StandardScaler()
        self.num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "AvgCharge"]

    def fit(self, X_train, y_train, X_val, y_val):
        X_train = X_train.copy()
        X_val = X_val.copy()
        X_train[self.num_cols] = self.scaler.fit_transform(X_train[self.num_cols])
        X_val[self.num_cols] = self.scaler.transform(X_val[self.num_cols])
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(10), lgb.log_evaluation(50)]
        )
        val_preds = self.model.predict_proba(X_val)[:, 1]
        print("LightGBM ROC-AUC:", roc_auc_score(y_val, val_preds))
        return self

    def predict_proba(self, X_test):
        X_test = X_test.copy()
        X_test[self.num_cols] = self.scaler.transform(X_test[self.num_cols])
        return self.model.predict_proba(X_test)[:, 1]


def fit(model, lr, epoch, train_dl, val_dl, opt=torch.optim.Adam):
    optimizer = opt(model.parameters(), lr)

    for i in range(epoch):
        total_loss = 0
        for xb, yb in train_dl:
            pred = model(xb)
            loss = model.loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_dl)
        e_l, e_acc = evaluate(model, val_dl)
        print("epoch", i, "eval_loss", e_l.item(), "eval_acc", e_acc, "training loss", avg_loss)


if __name__ == "__main__":

    # ------------------------------------------------------------------ #
    #  Approach 1: PyTorch MLP                                            #
    # ------------------------------------------------------------------ #

    data = pd.read_csv("./Data/train.csv")
    print("len of data ", len(data))
    print(data.dtypes)
    data = data.dropna(axis=0)
    print("len of data ", len(data))
    print(data.head(10))

    data = convert(data, ["Partner", "Dependents", "PhoneService", "PaperlessBilling", "Churn"])
    data["gender"] = data["gender"].replace({"Female": 1, "Male": 0}).astype(int)
    data = pd.get_dummies(data, drop_first=True)
    bool_cols = data.select_dtypes(include='bool').columns
    data[bool_cols] = data[bool_cols].astype(int)

    X = data.drop(columns=['Churn', 'id'])
    y = data['Churn']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    X_train[cols] = scaler.fit_transform(X_train[cols])
    X_test[cols] = scaler.transform(X_test[cols])

    num_neg = (y_train == 0).sum()
    num_pos = (y_train == 1).sum()
    pos_weight = torch.tensor([num_neg / num_pos], dtype=torch.float32)
    print("pos_weight:", pos_weight)
    print(X_train.head(5))

    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    train_dataset = ChurnDataset(X_train, y_train)
    test_dataset = ChurnDataset(X_test, y_test)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64)

    model = ChurnPred(X.shape[1], loss_fn)
    fit(model, lr=0.01, epoch=100, train_dl=train_loader, val_dl=test_loader)

    train = pd.read_csv("./Data/train.csv")
    print(train.info())
    print(train.isnull().sum())

    test = pd.read_csv("./Data/test.csv")

    train['Churn'] = train["Churn"].map({"Yes": 1, "No": 0})

    # coerce space-strings in TotalCharges to NaN before filling
    train["TotalCharges"] = pd.to_numeric(train["TotalCharges"], errors='coerce')
    test["TotalCharges"] = pd.to_numeric(test["TotalCharges"], errors='coerce')
    train = train.fillna(0)
    test = test.fillna(0)

    train["AvgCharge"] = train["TotalCharges"] / (train["tenure"] + 1)
    test["AvgCharge"] = test["TotalCharges"] / (test["tenure"] + 1)

    service = ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
               "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    for col in service:
        train[col] = train[col].astype(str)
        test[col] = test[col].astype(str)

    train["NumServices"] = train[service].apply(lambda x: (x != "No").sum(), axis=1)
    test["NumServices"] = test[service].apply(lambda x: (x != "No").sum(), axis=1)

    combined = pd.concat([train.drop(columns=["Churn"]), test])
    combined = pd.get_dummies(combined, drop_first=True)

    # save test IDs before dropping; drop id so it is never a feature
    test_ids = combined.iloc[len(train):, :]["id"]
    X = combined.iloc[:len(train), :].drop(columns=["id"])
    X_test = combined.iloc[len(train):, :].drop(columns=["id"])
    y = train["Churn"]

    # split first, then fit scaler on training data only
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    # ------------------------------------------------------------------ #
    #  Approach 3: LightGBM                                               #
    # ------------------------------------------------------------------ #

    lgbm = LightGBMChurn()
    lgbm.fit(X_train, y_train, X_val, y_val)
    lgbm_preds = lgbm.predict_proba(X_test)

    lgbm_submission = pd.DataFrame({"id": test_ids, "Churn": lgbm_preds})
    lgbm_submission.to_csv("Data/submission_lgbm.csv", index=False)

    # ------------------------------------------------------------------ #
    #  Approach 2: XGBoost (submission model)                             #
    # ------------------------------------------------------------------ #

    scaler = StandardScaler()
    cols = ["tenure", "MonthlyCharges", "TotalCharges", "AvgCharge"]
    X_train[cols] = scaler.fit_transform(X_train[cols])
    X_val[cols] = scaler.transform(X_val[cols])
    X_test[cols] = scaler.transform(X_test[cols])

    xgb_model = XGBClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=5,
        random_state=0,
        eval_metric='logloss',
        early_stopping_rounds=10
    )

    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)])

    val_preds = xgb_model.predict_proba(X_val)
    roc_score = roc_auc_score(y_val, val_preds[:, 1])
    print("ROC-AUC:", roc_score)

    test_preds = xgb_model.predict_proba(X_test)[:, 1]
    print(test_preds.sum())
    print(len(test_preds))

    submission = pd.DataFrame({
        "id": test_ids,
        "Churn": test_preds
    })

    submission.to_csv("submission_5.csv", index=False)
