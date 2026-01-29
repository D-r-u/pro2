# System Integration Logic (Low-Level)

This document describes the high-level coordination and low-level data flow between the RP15 routing module and the Digital Twin (DT) anomaly detector.

## 1. Architectural Overview

The integration is achieved through a three-tier hierarchy:
1. **Digital Twin Layer**: Simulates the physical physics and radio environment.
2. **Anomaly Bridge**: Translates low-level measurements into topology-aware anomaly scores.
3. **Resilient Environment**: Concatenates routing features with anomaly scores and enforces jamming-aware reward logic.

## 2. Low-Level Control Flow (The Resilience Loop)

```mermaid
sequenceDiagram
    participant S as Training Script
    participant E as ResilientMeshEnv
    participant DT as Digital Twin
    participant B as Anomaly Bridge
    participant A as Enhanced GraphSAGE

    S->>DT: Inject Jammer Scenario (Static/Dynamic)
    S->>E: reset()
    loop Step Loop (max 40)
        E->>DT: get_node_observations()
        DT-->>E: Measurement Delta (Residuals)
        E->>B: get_node_features(obs, twin)
        B-->>E: Anomaly Features (v1, v2, v3)
        E->>E: Concatenate [Base(4) | Anomaly(3)]
        E->>A: select_action(node_features_tensor)
        A-->>E: Route Decision (Action)
        E->>E: step(action)
        alt Traverse Jammed Link
            E->>E: Apply JAMMED_LINK_PENALTY
        else Normal Link
            E->>E: Standard Reward Calculation
        end
        E->>S: obs, reward, done
    end
```

## 3. Data Flow Internal Interfaces

### Feature Concatenation ($7 \times 1$ Tensor)
The `ResilientMeshEnv.compute_node_features()` method produces a unified feature vector for each node:
- **Base (4)**: `[Source_Flag, Target_Flag, Latency, Bandwidth]` (from RP15)
- **Anomaly (3)**: `[Detection_Score, Anomaly_Flag, Local_Delta]` (from Anomaly Bridge)

### Jamming Awareness in Rewards
The integration layer overrides the standard reward mechanism to include a "traversal cost" for unreliable areas:
- `JAMMED_LINK_PENALTY`: A heavy deduction applied if the link $(u, v)$ is flagged by the Digital Twin as being within the jammer's effective radius.
- This forces the GraphSAGE agent to learn "long-way-around" paths that avoid physically compromised zones, even if they have theoretically high base priority.

## 4. Phase-based Training Strategy
To ensure stability, the integration uses a graduated jamming schedule:
1. **Warm-up (0-100 eps)**: No jamming; agent learns basic routing.
2. **Light Exposure (100-300 eps)**: 20% probability of low-power jamming.
3. **Stress Test (300+ eps)**: 60% probability of full-power jamming scenarios.
