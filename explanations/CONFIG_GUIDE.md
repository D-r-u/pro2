# Configuration & Hyperparameter Guide

Global settings are managed across two main configuration files.

---

## 📄 `RP15/config.py`
Controls the base environment and device settings.
- `device`: Auto-detects `cuda` (GPU) or `cpu`.
- `NODE_FEATURE_DIM`: Set to 6 (Source, Target, Latency, BW, Visited, Delta-Lat).

---

## 📄 `integrated_resilient_mesh/config.py`
Controls the Digital Twin and Integration parameters.
- `TOTAL_NODE_FEAT_DIM`: Set to 3 (Anomaly Score, Interference, Reliability).
- `ENABLE_JAMMING`: Set to `True` for resilient training.
- `JAMMER_POWER_RANGE`: (10.0, 40.0) dBm.
- `DETECTION_METHOD`: Default is `unsupervised_threshold`.

---

## ⚙️ Hyperparameters for Research reproducible
| Parameter | Value | Rationale |
| :--- | :--- | :--- |
| **Batch Size** | 256 | Higher stability in dynamic mesh topologies. |
| **Gamma ($\gamma$)** | 0.99 | High value to prioritize long-term route completion over immediate reward. |
| **Epsilon Decay** | 3,000 | Slow enough to explore complex maze-like jams. |
| **Target Update** | 5,000 | Synchronizes the "Expert" and "Student" networks to prevent oscillation. |

---

## ❓ Why this matters for Research
Tuning these parameters (especially **Target Update**) was key to achieving a 56% success rate. If the update is too fast, the model forgets old routes; if too slow, it doesn't adapt to the jammer.
