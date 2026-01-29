# Mathematics & Reward Equations

This document details the mathematical framework for the research guide, focusing on how reinforcement learning signals are calculated.

---

## 1. Network Performance Metrics

### **Latency ($L$)**
The latency of a path $P$ is the sum of the weights of its constituent edges:
$$L(P) = \sum_{(u,v) \in P} w_{u,v}$$
Where $w_{u,v}$ represents the normalized link delay (0.0 to 1.0).

### **Throughput ($T$)**
The throughput is determined by the "Bottle-neck Capacity" of the path:
$$T(P) = \min_{(u,v) \in P} c_{u,v}$$
Where $c_{u,v}$ is the remaining capacity on a link.

---

## 2. The Reward Function ($R$)

The reward shaping is designed as a **Multi-Objective Optimization** problem. The scalar reward for a routing action is:

$$R = R_{terminal} + R_{living} + R_{progress} - P_{loop} - P_{timeout}$$

### **Breakdown:**
- **Terminal Reward ($R_{terminal}$)**:  
  If $S_{current} = S_{target}$: $R = +100 - (0.02 \cdot L(P)) + (0.3 \cdot T(P))$
- **Living Cost ($R_{living}$)**:  
  $-0.05$ per step (encourages shortest path).
- **Progress Reward ($R_{progress}$)**:  
  $1.0 \cdot (D_{prev} - D_{now})$ where $D$ is the A* distance to target.
- **Loop Penalty ($P_{loop}$)**:  
  $-3.0$ if the agent visits the same node twice within 3 steps.
- **Timeout Penalty ($P_{timeout}$)**:  
  $-50.0$ if path length > $3 \cdot N$ (Network failure).

---

## 3. Graph Attention (GAT) Equations
Each attention head $k$ calculates the importance of neighbor $j$ to node $i$:

$$\alpha_{ij}^k = \frac{\exp(\sigma(\vec{a}^T [W\vec{h}_i || W\vec{h}_j]))}{\sum_{k \in \mathcal{N}_i} \exp(\sigma(\vec{a}^T [W\vec{h}_i || W\vec{h}_k]))}$$

Where:
- $W$ is a learnable weight matrix.
- $||$ is the concatenation operator.
- $\sigma$ is the LeakyReLU activation.

---

## ❓ Why this matters for Research
By formalizing the reward as a combination of **Distance, Latency, and Throughput**, we ensure the agent doesn't just find the shortest path, but the **Fastest** and **Most Reliable** path in a jammed environment.
