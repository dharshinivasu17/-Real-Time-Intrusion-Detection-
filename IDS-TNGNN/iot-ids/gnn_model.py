import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv


class GNN_Model(nn.Module):
    """
    GNN + Transformer Network (TE-GNN) for Intrusion Detection

    Architecture:
    Input Features
        → GCN Layer 1
        → ReLU
        → GCN Layer 2
        → ReLU
        → Transformer Encoder (2 layers)
        → Fully Connected Layer
        → Output (2 classes: Normal / Attack)
    """

    def __init__(self, input_dim, hidden_dim=64, num_classes=2):
        super(GNN_Model, self).__init__()

        # Graph Convolution Layers
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        # Final Classification Layer
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, data):
        """
        Forward pass

        Args:
            data (torch_geometric.data.Data):
                data.x → Node features
                data.edge_index → Graph edges

        Returns:
            Tensor → Class logits
        """

        x, edge_index = data.x, data.edge_index

        # GCN Layer 1
        x = self.conv1(x, edge_index)
        x = torch.relu(x)

        # GCN Layer 2
        x = self.conv2(x, edge_index)
        x = torch.relu(x)

        # Transformer expects 3D input (batch, seq, features)
        x = x.unsqueeze(1)  # Add sequence dimension

        x = self.transformer(x)

        x = x.squeeze(1)  # Remove sequence dimension

        # Final Classification
        x = self.fc(x)

        return x