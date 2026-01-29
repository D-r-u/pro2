# Advanced Intelligence Layer: Digital Twin & Resilience

The `integrated_resilient_mesh` package is the core innovation of this research. It connects the **Physical Radio Environment** with the **Neural Routing Agent**.

---

## 📄 `mesh_twin.py`: The Digital Twin
This file simulates the "Shadow" network using physical radio models (RSAa).

### 🔑 Key Logic Breakdown (Lines 46-202)
- **`MeshNetworkTwin` Class**: Maps the logical NetworkX graph to physical (X, Y) coordinates.
- **Interference Calculation (Lines 164-182)**:
  ```python
  # Simplified path loss model: PL = 20log10(d)
  dist_u = np.linalg.norm(pos_u - j_pos)
  # Jamming influence is proportional to Power / Distance^2
  jamming_radius = j_power * 2
  if dist_u < jamming_radius:
      affected_edges.append((u, v))
  ```
- **Why?**: This allows us to simulate **Real-World Jamming** where signal strength drops based on distance, rather than just random failure.

---

## 📄 `anomaly_bridge.py`: The Perception Layer
This file bridges the Digital Twin's raw data with the AI's feature vectors.

### 🔑 Code Breakdown (Lines 43-157)
- **`AnomalyBridge` Class**: Uses Unsupervised Learning (Thresholding) to flags nodes as "Jammed".
- **Feature Generation (Lines 123-156)**:
  ```python
  def get_node_features(self, ...):
      # ...
      # Feature 1: Anomaly Score (Probability 0.0 to 1.0)
      # Feature 2: Interference Magnitude (Raw deviation)
      # Feature 3: Reliability Metric (1.0 - Score)
      # ...
      return torch.cat([base_features, anomaly_features], dim=1)
  ```
- **How it works**: It compares the **Real Measurements** with the **Digital Twin's Expected Values**. If there is a large difference, it knows a jammer is present even if the link hasn't failed yet.

---

## 📄 `jammer_simulator.py`: Adversarial Modeling
Simulates different "Attack Patterns" to test the system's resilience.

### 🚀 Attack Types
1. **`StaticJammer`**: Sits at a fixed coordinate and targets a specific node.
2. **`SweepJammer`**: Moves across the network area, cutting off different links sequentially.
3. **`JammerScenarioSimulator`**: Orchestrates these attacks during training to ensure the AI generalizes to different threats.

---

## ❓ Why this matters for Research
Traditionally, networks only re-route AFTER a link is down (Reactive). Our **Digital Twin Integration** allows the network to re-route AS SOON AS interference is detected (Proactive), significantly reducing packet loss during the onset of an attack.
