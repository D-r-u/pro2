# Mathematical Foundations

Comprehensive mathematical breakdown of the rewards, losses, and transformations used across the project.

## 1. Multi-Agent Reward Function ($\mathcal{R}$)

The reward for a path $\mathcal{P} = (n_1, n_2, \dots, n_k)$ at step $t$ is calculated as follows:

### Step-wise Progress Reward
If the goal is not reached ($n_k \neq \text{target}$):
$$r_t = \text{LivingCost} + \text{ProgressReward} + \text{LoopPenalty}$$
- **Living Cost**: $-0.05$ per hop.
- **Progress**: $1.0 \times (D_{t-1} - D_t)$, where $D$ is the A* distance to target (Clipped to $[-5, 5]$).
- **Loop Penalty**: $-3.0$ if $n_k = n_{k-2}$.
- **Closer Penalty**: $-2.0$ if Dist to Target $< 2$ but not reached.

### Terminal Success Reward
If target reached ($n_k = \text{target}$):
$$R_{total} = +100.0 - (0.02 \times \text{Length}) + (0.3 \times \text{FlowValue})$$

### Failure/Timeout Penalty
If path exceeds $3 \times |V|$ nodes:
$$R_{total} = -50.0$$

## 2. Loss Optimization

The network is trained using the Huber Loss (Smooth L1) to ensure robustness against outliers in the Q-value estimation:

$$L = \begin{cases} 0.5(Q_{pred} - Q_{target})^2 & \text{if } |Q_{pred} - Q_{target}| < 1 \\ |Q_{pred} - Q_{target}| - 0.5 & \text{otherwise} \end{cases}$$

Where temporal difference target is:
$$Q_{target} = r + \gamma \max_{a'} \hat{Q}(s', a')$$

## 3. Digital Twin Anomaly Scores

### FSPL Detection Logic
For the Free Space Path Loss model, the system calculates the residual $\delta$ between observed measurements $M$ and expected baseline $B$:

$$\delta = |M - B|$$

The detection decision $Y$ for unsupervised thresholding is defined as:
$$Y = \begin{cases} 1 (\text{Anomaly}) & \text{if } \delta > \text{Percentile}(\Delta, 90) \\ 0 (\text{Normal}) & \text{otherwise} \end{cases}$$

## 4. GAT Attention Mechanism
The attention coefficient $\alpha_{ij}$ between node $i$ and $j$:
$$\alpha_{ij} = \frac{\exp(\text{LeakyReLU}(\vec{a}^T [W\vec{h}_i \, \Vert \, W\vec{h}_j]))}{\sum_{k \in \mathcal{N}_i} \exp(\text{LeakyReLU}(\vec{a}^T [W\vec{h}_i \, \Vert \, W\vec{h}_k]))}$$
where $\vec{h}$ are the node features and $W$ is a learnable weight matrix.
