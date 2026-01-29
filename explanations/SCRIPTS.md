# Orchestration & Evaluation Scripts

This document explains the entry points for training and testing the resilient mesh system.

---

## 📄 `train_integrated.py`: The Main Training Pipe
This is the "Full System" trainer. It brings together the Digital Twin, Anomaly Bridge, and the Enhanced GraphSAGE agent.

### 🔑 Key Logic Breakdown (Lines 113-233)
- **Phase-Based Jamming (Lines 119-124)**:
  - **Episodes 0-100**: No jamming (Warm-up for the agent to learn the topology).
  - **Episodes 100-300**: 20% jam probability (Light interference).
  - **Episodes 300+**: 60% jam probability (Heavy adversarial stress).
- **Step Loop (Lines 179-216)**:
  - Executes exactly like a real control loop. 
  - `Select Action` -> `Inject into Env` -> `Get DT Telemetry` -> `Train GNN`.

---

## 📄 `compare_models.py`: The Research Benchmark
This script is used to generate the scientific proof that the Digital Twin actually helps. It runs a **4-way tournament**:

| Configuration | Model type | Intel Mode |
| :--- | :--- | :--- |
| **GCN Baseline** | GCN | Pure Routing Graph |
| **GCN DT** | GCN | Routing + DT Feat |
| **SAGE Baseline** | GraphSAGE | Pure Routing Graph |
| **SAGE DT** | GraphSAGE | Routing + DT Feat |

### 🔑 Why we compare (Lines 205-230)
By running all four models on the **same 50nodes.brite topology**, we can isolate exactly how much the success rate increases when the Digital Twin is added.

---

## 📈 Evaluation Metrics
- **Success Rate**: Reaching the destination without timeout or loop.
- **Average Reward**: Sum of latency/bandwidth/hop penalties.
- **Average Steps**: Measures the efficiency of the route (Shorter is better).

---

## ❓ Why this matters for Research
The phase-based jamming in `train_integrated.py` simulates **Curriculum Learning**. We start with an easy task (routing in a clean network) and gradually increase the difficulty (jamming). This is known to lead to much more stable model weights than trying to learn everything at once.
