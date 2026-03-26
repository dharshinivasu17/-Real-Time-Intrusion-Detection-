from fastapi import FastAPI, Form, HTTPException
import numpy as np
import torch
from torch_geometric.data import Data
import joblib
import sys
import os

# Add parent directory to Python path
sys.path.append(os.path.abspath(".."))

from gnn_model import GNN_Model

app = FastAPI()

# Load trained model
model = GNN_Model(input_dim=122)
model.load_state_dict(torch.load("../tn_gnn_model.pth", map_location="cpu"))
model.eval()

# Load scaler
scaler = joblib.load("../scaler.pkl")


@app.get("/")
def home():
    return {"message": "IDS-TNGNN Intrusion Detection API Running"}


@app.post("/predict")
def predict(features: str = Form(...)):

    try:
        # Convert input string to list
        feature_list = [float(x) for x in features.split(",")]

        # Check feature length
        if len(feature_list) != 122:
            raise HTTPException(
                status_code=400,
                detail=f"Expected 122 features but got {len(feature_list)}"
            )

        # Convert to numpy array
        data = np.array(feature_list).reshape(1, -1)

        # Scale features
        data = scaler.transform(data)

        # Convert to tensor
        x = torch.tensor(data, dtype=torch.float32)

        # Create dummy graph structure
        edge_index = torch.tensor([[0], [0]], dtype=torch.long)

        graph_data = Data(x=x, edge_index=edge_index)

        # Run model
        with torch.no_grad():
            output = model(graph_data)

        prediction = torch.argmax(output, dim=1).item()

        return {"prediction": int(prediction)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))