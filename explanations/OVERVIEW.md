# System Architecture Overview: Resilient Mesh Routing

This research project implements an **AI-Driven Resilient Mesh Network** that utilizes a **Digital Twin (DT)** to detect network anomalies (like jamming) and adapts routing decisions using **Reinforcement Learning (RL)** and **Graph Neural Networks (GNN)**.

## 🏗️ High-Level Components

### 1. The Digital Twin (DT) Simulation
- **Purpose**: Acts as a "shadow" of the real network. It runs in parallel to monitor performance without interrupting data flow.
- **Role**: It collects telemetry data (latency, bandwidth, packet delivery) and runs an **Anomaly Detection** model to identify which nodes are being jammed.

### 2. The RL Agent (GraphSAGE / GCN)
- **Purpose**: Determines the best next hop for a packet.
- **Key Feature**: Unlike traditional Dijkstra (shortest path), this agent considers the "Health" of nodes provided by the DT.
- **Architecture**: Uses **Multi-Head Graph Attention (GAT)** to focus on different network stressors simultaneously.

### 3. The Integration Layer (Anomaly Bridge)
- **Purpose**: Translates RAW telemetry from the DT into "Feature Vectors" that the GNN can understand.
- **Information Flow**: 
  `Real Network Telemetry` -> `DT Prediction (Jamming Detected)` -> `Feature Injected into Graph` -> `GNN Policy Decision`.

---

## 🔄 Data Interaction Workflow

```mermaid
graph TD
    A[Mesh Environment] -->|Latency/BW| B[Digital Twin]
    B -->|Anomaly Score| C[Anomaly Bridge]
    C -->|Augmented State| D[GNN Agent]
    D -->|Routing Action| A
    A -->|Feedback/Reward| D
```

## 🎯 Research Objectives
1. **Survivability**: Can the network maintain connectivity during 50% node jamming?
2. **Speed**: Can the GNN re-route faster than traditional convergence?
3. **Accuracy**: Does the Digital Twin improve decision-making over baseline RL?

---
> [!IMPORTANT]
> The primary innovation is the **Augmented Feature Set**:
> We don't just give the agent `[Source, Target, Distance]`. We give it `[Source, Target, Distance, Is_Jammed, Jamming_Intensity, Delta_Latency]`. This allows the AI to "see" the jammer before the congestion becomes critical.
