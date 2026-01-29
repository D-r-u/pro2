# Core Environment Breakdown (RP15)

The `RP15` folder contains the baseline infrastructure for the Mesh Network simulation. This is the "Physics Engine" of our research, where the graph topology, traffic flow, and rewards are defined.

---

## 📄 `graph_env.py`
This file defines the `Env` class, which is a custom **OpenAI Gym** environment.

### 🔑 Key Logic Breakdown

#### **1. Node Feature Construction (Lines 225-253)**
This is where the agent's "eyes" are created. Every node in the graph is represented by a feature vector.
```python
def compute_node_features(self):
    # Initializes a matrix of size [Num_Nodes x 6]
    x = torch.zeros((self.num_nodes_in_graph, NODE_FEATURE_DIM), device=device)

    for node in self.graph.nodes():
        # Calculate average neighbor latency and bandwidth
        neighbors = list(self.graph.neighbors(node))
        lat = sum(self.graph[node][n]['weight'] for n in neighbors) / len(neighbors)
        bw  = sum(self.graph[node][n]['capacity'] for n in neighbors) / len(neighbors)

        x[node, 2] = lat  # Feature Index 2: Neighbor Latency
        x[node, 3] = bw   # Feature Index 3: Neighbor Bandwidth
        
        # --- NEW OPTIMIZATIONS ---
        # 4. Visited Flag: 1.0 if the node is already in the current path.
        # This prevents the RL agent from creating infinite loops.
        if node in self.path:
            x[node, 4] = 1.0
        
        # 5. Delta Latency: Monitors the "Rate of Change" of latency.
        # Helps in detecting the START of a jamming attack.
        self.latency_history[node].append(lat)
        if len(self.latency_history[node]) > 1:
            idx = max(0, len(self.latency_history[node]) - 4)
            x[node, 5] = lat - self.latency_history[node][idx]

    x[self.current_node, 0] = 1.0   # Current position indicator
    x[self.target, 1] = 1.0         # Target goal indicator
```

#### **2. Step Function (Lines 73-95)**
The most critical method in RL. It processes an action (moving to a neighbor) and returns the result.
- **Why?**: It updates the path, calculates the reward, and returns the next "Observation" (PyTorch Geometric Data object).

---

## 📄 `util.py`
This utility file handles the mathematics of network calculus and reward shaping.

### 🔑 Reward Logic Breakdown (Lines 101-180)

The `compute_reward` function is the "Teacher" that guides the AI.

| Condition | Reward Change | Goal |
| :--- | :--- | :--- |
| **Success** | `+100.0` | Primary objective: Reaching the target. |
| **Living Cost** | `-0.05` | Efficiency: Don't take unnecessary hops. |
| **Progress** | `+1.0 * distance_delta` | Pathing: Reward moves that get closer to the goal. |
| **Loop Penalty** | `-3.0` | Stability: Discourage moving back and forth (A -> B -> A). |
| **Timeout** | `-50.0` | Survival: Fail the episode if the path gets too long. |

**Code Snippet Explanation:**
```python
# Lines 141-155: Progress Reward Calculation
progress = dist_prev - dist_now
# We clip the progress to [-5, 5] to prevent single-step reward explosions
# that could destabilize the neural network gradients.
progress = np.clip(progress, -5, 5)
reward += 1.0 * progress 
```

---

## ❓ Why this matters for Research
The combination of **Visited Flags** and **Delta Latency** gives the agent a "Memory" and "Prescience." It doesn't just see the current state; it sees where it was and how fast things are getting worse. This is crucial for **Resilient Routing**.
