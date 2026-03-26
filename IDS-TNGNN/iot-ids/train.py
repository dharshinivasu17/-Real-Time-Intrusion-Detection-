import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import Data
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import pandas as pd
import numpy as np
import joblib

from gnn_model import GNN_Model

# ----------------------------
# LOAD DATA
# ----------------------------

columns = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes",
    "land","wrong_fragment","urgent","hot","num_failed_logins",
    "logged_in","num_compromised","root_shell","su_attempted","num_root",
    "num_file_creations","num_shells","num_access_files","num_outbound_cmds",
    "is_host_login","is_guest_login","count","srv_count","serror_rate",
    "srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate",
    "diff_srv_rate","srv_diff_host_rate","dst_host_count","dst_host_srv_count",
    "dst_host_same_srv_rate","dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
    "dst_host_serror_rate","dst_host_srv_serror_rate",
    "dst_host_rerror_rate","dst_host_srv_rerror_rate",
    "label","difficulty"
]

train_df = pd.read_csv("dataset/KDDTrain+.txt", names=columns)
test_df = pd.read_csv("dataset/KDDTest+.txt", names=columns)

train_df['label'] = train_df['label'].apply(lambda x: 0 if x == 'normal' else 1)
test_df['label'] = test_df['label'].apply(lambda x: 0 if x == 'normal' else 1)

train_df = train_df.drop(columns=['difficulty'])
test_df = test_df.drop(columns=['difficulty'])

train_df = pd.get_dummies(train_df, columns=['protocol_type', 'service', 'flag'])
test_df = pd.get_dummies(test_df, columns=['protocol_type', 'service', 'flag'])

train_df, test_df = train_df.align(test_df, join='left', axis=1, fill_value=0)

# Optional: reduce size for faster training
train_df = train_df.iloc[:20000]

train_df = train_df.astype(float)
test_df = test_df.astype(float)

X_train = train_df.drop(columns=['label']).values
y_train = train_df['label'].values

X_test = test_df.drop(columns=['label']).values
y_test = test_df['label'].values

# ----------------------------
# SCALING
# ----------------------------

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Save scaler
joblib.dump(scaler, "scaler.pkl")

# ----------------------------
# GRAPH CREATION
# ----------------------------

X_all = np.vstack((X_train, X_test))
y_all = np.concatenate((y_train, y_test))

x_all = torch.tensor(X_all, dtype=torch.float)
y_all = torch.tensor(y_all, dtype=torch.long)

knn = NearestNeighbors(n_neighbors=5)
knn.fit(X_all)

edges = knn.kneighbors_graph(X_all).tocoo()

edge_index = torch.tensor(
    np.vstack((edges.row, edges.col)),
    dtype=torch.long
)

data = Data(x=x_all, edge_index=edge_index, y=y_all)

num_train = len(X_train)

train_mask = torch.zeros(len(X_all), dtype=torch.bool)
test_mask = torch.zeros(len(X_all), dtype=torch.bool)

train_mask[:num_train] = True
test_mask[num_train:] = True

data.train_mask = train_mask
data.test_mask = test_mask

# ----------------------------
# MODEL INIT
# ----------------------------

model = GNN_Model(input_dim=x_all.shape[1])
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# ----------------------------
# TRAINING
# ----------------------------

for epoch in range(50):
    model.train()
    optimizer.zero_grad()
    out = model(data)
    loss = criterion(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()

    if (epoch+1) % 5 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item()}")

# ----------------------------
# EVALUATION
# ----------------------------

model.eval()
with torch.no_grad():
    out = model(data)
    pred = out.argmax(dim=1)

    test_acc = accuracy_score(
        data.y[data.test_mask].numpy(),
        pred[data.test_mask].numpy()
    )

    print("\nTest Accuracy:", test_acc)
    print("\nClassification Report:")
    print(classification_report(
        data.y[data.test_mask].numpy(),
        pred[data.test_mask].numpy()
    ))

# ----------------------------
# SAVE MODEL
# ----------------------------

torch.save(model.state_dict(), "tn_gnn_model.pth")
print("\nModel and Scaler saved successfully!")