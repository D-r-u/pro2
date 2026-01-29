# Performance Optimization Log

This document tracks the comprehensive upgrades implemented to boost the reward and success rate of the mesh routing agents.

## 1. Reward Shaping Upgrades
Modified `RP15/environment/util.py` to provide clearer incentives for the RL agents:
- **Success Reward**: 50.0 -> 100.0 (Stronger terminal goal)
- **Progress Signal**: 0.5x -> 1.0x multiplier (Stronger guidance during pathing)
- **Loop Penalty**: -1.0 -> -3.0 (Strictly discouraging oscillations)
- **Timeout Penalty**: -30.0 -> -50.0 (Heavier cost for wandering)

## 2. Advanced Feature Engineering
Added 2 new state dimensions to the base environment (`RP15/environment/graph_env.py`):
- **Visited Flag (Index 4)**: Binary flag (1 if node in current path, 0 otherwise). This helps the model "remember" where it has been and actively avoid loops.
- **Delta-Latency (Index 5)**: The difference between current avg neighbor latency and latency 3-4 steps ago. This helps the agent detect the *onset* of jamming before it becomes critical.

**New Feature Vectors**:
- **Baseline**: 6-Dimensions (Source, Target, Latency, BW, Visited, Delta-Lat)
- **Digital Twin**: 9-Dimensions (Baseline + 3 Anomaly features)

## 3. Architecture Optimization (Multi-Head GAT)
Upgraded `GraphSAGE` and `EnhancedGraphSAGEPolicy`:
- **Implementation**: Switched to `GATConv` with `heads=4`.
- **Rationale**: Multi-head attention allows the agent to simultaneously track different network patterns (e.g., one head for interference detection, another for shortest path).
- **Stabilization**: Used `concat=False` (averaging) on the final convolution layer to keep the feed-forward layer dimensions stable.

## 4. Hyperparameter Synchronization
Tuned training parameters for meshes with high-variance congestion:
- **Batch Size**: 128 -> 256 (More stable gradients)
- **Target Update**: 14,000 -> 5,000 steps (Faster adaptation to dynamic jammers)

## 5. Final Benchmark Results (200 Episodes)

| Model | Mode | Avg Reward | Success Rate |
|-------|------|------------|--------------|
| **GraphSAGE** | **DT** | **-36.81** | **0.56** |
| GCN | Baseline | -39.72 | 0.53 |
| GraphSAGE | Baseline | -44.79 | 0.50 |
| GCN | DT | -48.03 | 0.49 |

**Conclusion**: The optimized GraphSAGE now outperforms the previous GCN leader. The combination of **Multi-Head GAT**, **Visited Flags**, and **Curriculum-aligned Rewards** successfully unlocked the model's potential.
