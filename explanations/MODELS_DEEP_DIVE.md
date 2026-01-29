# GNN Architectures: Deep Dive

This document explains the "Brain" of the routing agent. We use two primary architectures: **Graph Convolutional Networks (GCN)** and **GraphSAGE (Graph Sample and Aggregate)**, both upgraded with **Graph Attention Layers (GAT)**.

---

## 1. Standard GCN (`RP15/models/GCN.py`)
The GCN is our baseline. It treats all neighbors equally when calculating the importance of a path.

### 🔑 Code Breakdown (Lines 22-61)
```python
class GCN(nn.Module):
    def __init__(self, num_nodes, out, node_feat_dim=3):
        super().__init__()
        # Layer 1: Aggregates features from 1-hop neighbors
        self.conv1 = GATConv(node_feat_dim, num_nodes//3, edge_dim=1)
        # Layer 2: Aggregates features from 2-hop neighbors (deeper context)
        self.conv2 = GATConv(num_nodes//3, num_nodes//2, edge_dim=1)
        
        # Fully Connected layers to map graph features to action Q-values
        self.x1 = nn.Linear(num_nodes * (num_nodes//2), num_nodes)
        self.x2 = nn.Linear(num_nodes, out)
```

---

## 2. Optimized Multi-Head GraphSAGE (`RP15/models/GraphSAGE.py`)
This is the advanced model. "SAGE" refers to Sampling and Aggregating. We use **Attention Heads** to let the model "Focus" on specific neighbors (e.g., focusing on the neighbor with the lowest latency).

### 🔑 Key Optimization: Multi-Head Attention (Line 28-30)
```python
# Layer 1: Uses 4 separate "Attention Heads"
# Think of this as 4 different experts looking at the network.
# Expert 1 looks for jamming. Expert 2 looks for shortest path, etc.
self.conv1 = GATConv(node_feat_dim, h1, heads=4, edge_dim=1)

# Layer 2: concat=False (Averaging)
# We average the 4 experts' opinions to make a final decision.
self.conv2 = GATConv(h1 * 4, h2, heads=4, concat=False, edge_dim=1)
```

---

## 3. The Reinforcement Learning Agent (DQN)
The `GraphSAGEAgent` (Lines 59-160) implements the **Deep Q-Network (DQN)** logic.

#### **A. Exploration vs Exploitation (Lines 81-105)**
- Uses **Exponential Epsilon Decay**.
- **Early Training**: High Epsilon (random moves) to discover the network topology.
- **Late Training**: Low Epsilon (use neural network) to exploit the best paths.

#### **B. Optimization & Huber Loss (Lines 149-158)**
- Uses `F.smooth_l1_loss`.
- **Why?**: It is more robust to outliers than MSE. In a network, a sudden burst of latency (jammer starts) creates a "spike" in loss. Huber loss prevents this spike from "breaking" the weights of the neural network.

---

## 🛠️ Implementation Decision: Action Masking (Line 53)
```python
x[~mask] = float('-inf')
```
**Why?**: In a mesh network, you can only move to a **Neighbor**. You cannot teleport to a random node. We "mask" illegal moves by setting their probability to negative infinity, ensuring the AI only chooses physical links.
