# RP15 System Internals (Low-Level)

This document provides a deep-dive into the technical implementation of the RP15 routing module, focusing on GNN architecture, feature engineering, and MARL logic.

## 1. Graph Neural Network Architecture

Despite being named `GraphSAGEPolicy`, the implementation utilizes **Graph Attention Network (GAT)** layers for spatial feature extraction.

### Layer Specifications
- **Layer 1 (GATConv)**:
  - Input: `node_feat_dim` (6)
  - Output: `h1` (num_nodes // 3)
  - Configuration: `heads=4`, `edge_dim=1`
  - Activation: `torch.selu`
  - *Mechanism*: Concatenates 4 attention heads, resulting in a feature vector of size $h1 \times 4$ per node.
- **Layer 2 (GATConv)**:
  - Input: $h1 \times 4$
  - Output: `h2` (num_nodes // 2)
  - Configuration: `heads=4`, `concat=False`, `edge_dim=1`
  - Activation: `torch.selu`
  - *Mechanism*: Averages the 4 attention heads to maintain output dimension $h2$.
- **Fully Connected Layer 1**:
  - Input: `num_nodes * h2` (flattened graph representation)
  - Output: `num_nodes`
  - Activation: `torch.selu`
- **Output Layer**:
  - Input: `num_nodes`
  - Output: `out_dim` (Action space)

## 2. Node Feature Engineering (The 6-Dim Tensor)

Every node in the graph is represented by a 6-dimensional feature vector $\mathbf{x}_i$:

| Index | Feature | Calculation | Purpose |
| :--- | :--- | :--- | :--- |
| 0 | **Source Flag** | Binary (1.0 if $i = \text{current}$) | Identifies state start. |
| 1 | **Destination Flag** | Binary (1.0 if $i = \text{target}$) | Identifies terminal goal. |
| 2 | **Mean Neighbor Latency** | $\frac{1}{|N(i)|} \sum_{j \in N(i)} w_{ij}$ | Local congestion metric. |
| 3 | **Mean Neighbor Capacity** | $\frac{1}{|N(i)|} \sum_{j \in N(i)} c_{ij}$ | Local throughput header. |
| 4 | **Visited Flag** | Binary (1.0 if $i \in \text{path}$) | Prevents infinite loops. |
| 5 | **Latency Delta** | $L_t - L_{t-3}$ | Temporal congestion trend. |

## 3. MARL Training Logic (Multi-Agent DQN)

The system uses a Deep Q-Network approach with the following internal parameters:
- **Optimization**: Adam ($\eta = 0.001$).
- **Scheduler**: StepLR (decay=0.9 every 80 steps).
- **Action Selection**: Epsilon-Greedy with exponential decay.
  - $\epsilon_{threshold} = \epsilon_{end} + (\epsilon_{start} - \epsilon_{end}) \times \exp(-1 \times \text{steps} / \epsilon_{decay})$
- **Loss Function**: Huber Loss (Smooth L1) with gradient clamping $[-1, 1]$.
- **Action Masking**: Invalid actions (non-neighbors) are masked by setting their Q-values to $-\infty$ before the softmax/max operation.

```python
x[~mask] = float('-inf')  # Prevents selection of non-connected nodes
```
