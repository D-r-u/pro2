# Project Research Documentation Index

This directory contains a comprehensive breakdown of the Resilient Mesh Network Routing project. It is designed to provide a step-by-step Technical Deep-Dive for research evaluation.

## 🗂️ Documentation Map

### 1. [System Architecture Overview](OVERVIEW.md)
The high-level "How it works" - combining Digital Twins with GNN-based Reinforcement Learning.

### 2. [Core Environment (RP15)](RP15_CORE.md)
Detailed explanation of the base Mesh Network simulation, network calculus, and reward functions.
- `graph_env.py`: The Markov Decision Process (MDP) formulation.
- `util.py`: Route generation and path metrics.

### 3. [Advanced Intelligence Layer](INTEGRATED_MESH.md)
Details on the resilient integration, anomaly detection, and Digital Twin bridging.
- `digital_twin.py`: Real-time state replication.
- `anomaly_bridge.py`: Translating sensor data to GNN features.
- `jammer_sim.py`: Modeling adversarial interference.

### 4. [GNN Architectures](MODELS_DEEP_DIVE.md)
Line-by-line breakdown of the Neural Network layers.
- `GraphSAGE` vs `GCN`.
- The Multi-Head Graph Attention (GAT) upgrade.

### 5. [Training & Evaluation Scripts](SCRIPTS.md)
How models are trained, compared, and benchmarked.
### 6. [Mathematics & Reward Logic](MATHEMATICS_LOGIC.md)
Detailed equations for reward shaping and GAT attention.

### 7. [Hyperparameter & Config Guide](CONFIG_GUIDE.md)
Analysis of the settings that drive model performance.

---
> [!TIP]
> Each document includes a **Line-by-Line Code Breakdown** for the most critical logic segments to ensure full transparency of the implementation.
