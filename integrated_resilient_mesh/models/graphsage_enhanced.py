
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GATConv, global_mean_pool
import sys
import os

# Add local path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

from ..config import *

class EnhancedGraphSAGEPolicy(nn.Module):
    """
    GraphSAGE Policy Network with Enhanced Feature Support.
    
    Extends the standard GraphSAGE model to accept an expanded feature vector
    that includes anomaly detection signals (anomaly score, interference, reliability).
    """
    
    def __init__(self, num_nodes, out_dim=None, node_feat_dim=TOTAL_NODE_FEAT_DIM):
        """
        Initialize the enhanced policy network.
        
        Args:
            num_nodes (int): Total number of nodes in the graph
            out_dim (int): Output dimension (usually matches num_nodes or max_neighbors)
            node_feat_dim (int): Input feature dimension. Default is Base(4) + Anomaly(3) = 7.
        """
        super().__init__()
        
        self.num_nodes = num_nodes
        self.node_feat_dim = node_feat_dim
        
        if out_dim is None:
            out_dim = num_nodes
            
        # Architecture configuration matching refined GraphSAGE
        h1 = num_nodes // 3
        h2 = num_nodes // 2
        
        # Graph Convolution Layers - Using Multi-Head GAT for enhanced feature processing
        self.conv1 = GATConv(node_feat_dim, h1, heads=4, edge_dim=1)
        self.conv2 = GATConv(h1 * 4, h2, heads=4, concat=False, edge_dim=1)
        
        # Fully Connected Layers for Action Selection
        self.fc1 = nn.Linear(h2, num_nodes)
        self.fc2 = nn.Linear(num_nodes, out_dim)
        
    def forward(self, state):
        """
        Forward pass - matches original GraphSAGE logic.
        
        Args:
            state: Tuple (loader, mask)
        
        Returns:
            torch.Tensor: Q-values for actions
        """
        loader, mask = state
        
        for batch in loader:
            x = batch.x
            edge_index = batch.edge_index
            edge_attr = batch.edge_attr
            
            # Graph Convolutions with Attention
            x = self.conv1(x, edge_index, edge_attr)
            x = torch.selu(x)
            
            x = self.conv2(x, edge_index, edge_attr)
            x = torch.selu(x)
            
            # Global pooling to get graph-level representation
            x = global_mean_pool(x, batch.batch)
            
        # Fully Connected Layers
        x = torch.selu(self.fc1(x))
        x = self.fc2(x)
        
        # Action Masking
        x[~mask] = float('-inf')
            
        return x
