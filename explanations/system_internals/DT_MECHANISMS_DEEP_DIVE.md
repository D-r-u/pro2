# Deep-Dive: Digital Twin Mechanisms

This document provides a low-level technical explanation of how the Digital Twin (DT) clones the physical network, detects anomalies, and transforms raw signal data into actionable features for the Reinforcement Learning (RL) model.

## 1. Network Cloning: From Graph to Physical Space

The "cloning" process is the bridge between the abstract topology (Graph) and the simulated physical environment (Radio Map).

### Topology Replication
- **Input**: A `networkx.Graph` object (usually the Waxman or Barabási-Albert model from RP15).
- **Hard Copy**: The DT performs a deep copy (`graph.copy()`) to ensure the twin's topology is identical to the live network.
- **Node-to-Position Mapping**: 
    - The DT looks for a `pos` attribute on each node.
    - If missing, it applies the **Fruchterman-Reingold force-directed algorithm** (`nx.spring_layout`) to project nodes into a 2D coordinate space (scaled to $100 \times 100$ meters).
    - These coordinates are stored in `self.node_positions`, transforming a purely mathematical vertex into a physical "Radio Node."

### Radio Map Initialization
- For every node in the cloned graph, the DT creates a `Transmitter` instance in its internal `RadioMap`.
- Each node is initialized with a nominal transmission power (default: $20$ dBm).
- This creates a **baseline electromagnetic environment** which serves as the "Ground Truth" for normal operations.

---

## 2. Change Detection: The Residual Mechanism

The DT detects changes (like jamming) not by looking at the graph weights directly, but by monitoring signal disturbances.

### The Observation Loop
1. **Monitored Observation**: The DT queries the radio map to get the Received Signal Strength (RSSI) at every node's location.
    - If a jammer is active, the RSSI ($V$) at node $i$ is calculated as:
      $$V_i = V_{nominal} + \sum \text{Interference}_j$$
      $$\text{Interference}_j = P_{jam} - 20\log_{10}(\text{dist}_{ij})$$
2. **Baseline Comparison**: The `AnomalyBridge` holds the "Expected" observations (the nominal $-50$ dBm baseline).
3. **Residual Calculation**: The delta ($\delta$) is calculated for every node:
   $$\delta_i = |V_{monitored} - V_{expected}|$$

### Scoring System
- These residuals are passed to the **Unsupervised Threshold Classifier**.
- It uses a pre-calculated **percentile threshold** (trained on clean data) to determine if $\delta_i$ is significant enough to be an anomaly.
- **Output**: A probability score $\in [0, 1]$, where $1.0$ is a definite anomaly (jamming detected).

---

## 3. Data Transformation for the RL Model

The transformation process converts raw signal residuals into a structured state tensor that the GraphSAGE agent can understand.

### The Anomaly Feature Vector ($3 \times 1$)
For every node $i$, the `AnomalyBridge` generates a 3-dimensional feature vector $\mathbf{a}_i$:

| Index | Feature | Calculation | Rationale |
| :--- | :--- | :--- | :--- |
| 0 | **Anomaly Score** | $P(\text{Anomaly} \mid \delta_i)$ | direct detection probability. |
| 1 | **Intensity Metric** | $\min(\delta_i / 50.0, 1.0)$ | Normalized magnitude of interference. |
| 2 | **Reliability** | $1.0 - \text{Score}_i$ | Inverted confidence for routing preference. |

### Final Concatenation
The `ResilientMeshEnv` takes the 4 base features from the routing environment (RP15) and appends the 3 anomaly features:

$$\mathbf{x}_i = [\underbrace{f_{src}, f_{tgt}, f_{lat}, f_{bw}}_{\text{Base Features (RP15)}} \, \big\Vert \, \underbrace{a_{score}, a_{intensity}, a_{rel}}_{\text{DT Features}}]^T$$

Each node in the GNN is now aware of its **Routing Context** AND its **Physical Security Context**, allowing it to identify paths that are topologically short but physically compromised.
