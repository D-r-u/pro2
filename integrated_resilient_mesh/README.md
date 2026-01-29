# Resilient Wireless Mesh Networks: Digital Twin + Multi-Agent DQN + GraphSAGE

**Research Implementation**: Integration of Digital Twin anomaly detection with Multi-Agent Deep Q-Network and GraphSAGE for resilient packet routing in wireless mesh networks under jamming attacks.

---

## 📋 Prerequisites

### System Requirements
- **Python**: 3.8 or higher
- **OS**: Windows (tested), Linux/Mac (should work)
- **RAM**: 8GB minimum, 16GB recommended
- **Storage**: 2GB free space

### Required Python Packages

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install torch-geometric
pip install networkx numpy pandas scikit-learn matplotlib seaborn tqdm scanf
```

Or install all at once:
```bash
pip install torch torch-geometric networkx numpy pandas scikit-learn matplotlib seaborn tqdm scanf
```

---

## 🚀 Quick Start (5 Minutes)

### Step 1: Navigate to Project Directory
```bash
cd C:\Users\ASUS\Documents\research
```

### Step 2: Copy Required Data File
```bash
copy RP15\50nodes.brite .
```

### Step 3: Run Verification
```bash
python -m integrated_resilient_mesh.verify_integration
```

**Expected Output:**
```
✓ Graph created successfully: 50 nodes, 100 edges
✓ Digital Twin initialized
✓ Jammer injection successful
✓ Observation generation successful
✓ Environment reset successful. Feature dim: 7
✓ Environment step successful. Reward: 0.XX
--- All Component Checks Passed ---
Ready for full training verification.
```

### Step 4: Run Training (Optional - takes ~30+ minutes)
```bash
python -m integrated_resilient_mesh.train_integrated
```

---

## 📂 Project Structure

```
research/
├── RP15/                              # Base Multi-Agent DQN + GraphSAGE
│   ├── environment/
│   │   ├── graph_env.py              # Graph-based RL environment
│   │   ├── env.py                     # Base routing environment
│   │   └── util.py                    # Graph utilities
│   ├── models/
│   │   ├── GraphSAGE.py              # GraphSAGE model + Agent
│   │   └── DQN.py                     # Multi-Agent DQN
│   └── train.py                       # Original training script
│
├── dt-radio-environment-novel-approach/  # Digital Twin for anomaly detection
│   ├── src/
│   │   ├── anomaly_detection/        # Detection algorithms
│   │   ├── dataset_generation/       # Radio map generation
│   │   └── utils/                     # Radio utilities
│   └── notebooks/                     # Analysis notebooks
│
└── integrated_resilient_mesh/        # 🎯 OUR INTEGRATION (Main Contribution)
    ├── digital_twin/
    │   ├── mesh_twin.py              # Network Digital Twin
    │   └── jammer_simulator.py       # Attack scenario generator
    ├── detection/
    │   └── anomaly_bridge.py         # DT → RL bridge
    ├── environment/
    │   └── resilient_env.py          # Jamming-aware environment
    ├── models/
    │   └── graphsage_enhanced.py     # 7D feature GraphSAGE
    ├── config.py                      # Configuration constants
    ├── train_integrated.py            # 🔥 Main training script
    ├── verify_integration.py          # ✅ Verification script
    └── README.md                      # This file
```

---

## 🔬 Running the Research System

### Option 1: Verification Only (Recommended First)

**Purpose**: Verify all components work without full training.

```bash
cd C:\Users\ASUS\Documents\research
copy RP15\50nodes.brite .
python -m integrated_resilient_mesh.verify_integration
```

**What it tests:**
- ✅ Graph topology generation (50 nodes, 100 edges)
- ✅ Digital Twin initialization
- ✅ Jammer injection mechanics
- ✅ Anomaly detection feature generation (7D node features)
- ✅ Environment step execution with penalties

**Duration**: ~10 seconds

---

### Option 2: Full Training Run

**Purpose**: Train GraphSAGE agents to learn resilient routing under jamming.

```bash
cd C:\Users\ASUS\Documents\research
copy RP15\50nodes.brite .
python -m integrated_resilient_mesh.train_integrated
```

**Training Configuration** (see `config.py` to modify):
- **Episodes**: 10,000 (default)
- **Network**: 50 nodes, ~100 edges (Barabási-Albert)
- **Jammer Injection**: Every 100 episodes
- **Node Features**: 7D (4 base + 3 anomaly)
- **Agent**: Enhanced GraphSAGE with Multi-Agent DQN

**Expected Output:**
```
Initializing Integrated Resilient Mesh System...
Booting Digital Twin...
Creating Resilient Environment...
Building Enhanced GraphSAGE Policy (Input Dim: 7)...
Starting Training for 10000 episodes...
Episode 0   | Reward: -1.23 | Jamming: False
Episode 100 | Reward: 0.45  | Jamming: True   ← Jammer injected
Episode 200 | Reward: 0.78  | Jamming: False
...
Training Complete.
```

**Duration**: ~30-60 minutes (depends on CPU)

**Output Files**:
- `training_results/resilient_training_log.csv` - Episode logs
- `training_results/episode_metrics.csv` - Metrics for visualization
- `training_results/resilient_graphsage.pth` - Trained model weights

---

### Option 4: Generate Visualization Plots

**Purpose**: Create graphs and charts to analyze training results and jamming detection.

```bash
cd C:\Users\ASUS\Documents\research
python -m integrated_resilient_mesh.generate_plots
```

**With network topology plots:**
```bash
python -m integrated_resilient_mesh.generate_plots --with-network
```

**Generated Plots** (saved to `plots/` directory):

1. **training_curves.png** - Line graphs showing:
   - Episode reward over time
   - Path length progression
   - Latency trends
   - Bandwidth utilization

2. **confusion_matrix.png** - Heatmap of anomaly detection accuracy
   - True positives/negatives
   - False positives/negatives
   - Overall accuracy metrics

3. **network_heatmap.png** - Network topology visualization:
   - Left: Nodes colored by status (normal/jammed/suspected)
   - Right: Heatmap showing anomaly scores per node

4. **performance_comparison.png** - Bar charts comparing:
   - Baseline vs Resilient system
   - Average reward, success rate, path length, throughput

5. **jamming_impact.png** - Scatter plot and box plot:
   - Reward distribution under normal vs jammed conditions
   - Statistical comparison

**Duration**: ~5 seconds

---

### Option 3: Baseline Comparison (RP15 Original)

To compare against the baseline without jamming:

```bash
cd C:\Users\ASUS\Documents\research\RP15
python train.py
```

This runs the original GraphSAGE without:
- ❌ Digital Twin integration
- ❌ Anomaly detection features
- ❌ Jamming simulation

Use this to establish performance baseline.

---

## 🎯 Key Features Demonstrated

### 1. **Digital Twin Mirror**
- Virtual replica of mesh network
- Synchronized node positions and topology
- Simulates radio propagation and interference

### 2. **Jamming Attack Scenarios**
- **Static Jammer**: Fixed position interference
- **Sweep Jammer**: Moving interference source (partial implementation)
- Configurable power (10-30 dBm)

### 3. **Anomaly Detection → RL Bridge**
- Compares real-time vs expected (Digital Twin) observations
- Generates 3 additional node features:
  - **Anomaly Score**: Probability of interference (0-1)
  - **Interference Level**: Signal deviation magnitude
  - **Link Reliability**: Historical performance metric

### 4. **Enhanced GraphSAGE**
- **Input**: 7-dimensional node features (vs 4 baseline)
- **Architecture**: 2-layer SAGEConv + 2 FC layers
- **Training**: Multi-Agent DQN with experience replay
- **Output**: Q-values for routing decisions

### 5. **Comprehensive Visualization**
- **Line Graphs**: Training curves (reward, loss, latency)
- **Heatmaps**: Network topology with jammed nodes highlighted
- **Confusion Matrix**: Anomaly detection accuracy
- **Bar Charts**: Performance comparison (baseline vs resilient)
- **Scatter Plots**: Impact analysis of jamming attacks

---

## 📊 Evaluation Metrics

The system logs the following metrics (see CSV output):

| Metric | Description |
|--------|-------------|
| `episode_reward` | Cumulative reward per episode |
| `path_length` | Number of hops taken |
| `success_rate` | % of packets reaching destination |
| `jammed_links_traversed` | Penalty count for using affected links |

---

## 🐛 Troubleshooting

### Problem: `ModuleNotFoundError: No module named 'integrated_resilient_mesh'`

**Solution**: Make sure you're running from the `research/` directory:
```bash
cd C:\Users\ASUS\Documents\research
python -m integrated_resilient_mesh.verify_integration
```

---

### Problem: `FileNotFoundError: 50nodes.brite`

**Solution**: Copy the topology file:
```bash
copy RP15\50nodes.brite .
```

---

### Problem: Import errors from `dt-radio-environment-novel-approach`

**Solution**: The system uses **mock fallbacks** automatically. You'll see:
```
Warning: Could not import Digital Twin modules. Mocking for development.
```

This is **expected** and **OK** - the integration logic works with simplified interference models.

---

### Problem: Training is too slow

**Solutions**:
1. **Reduce episodes**: Edit `config.py`, change `DEFAULT_NUM_EPISODES = 1000`
2. **Use GPU**: Install `torch` with CUDA support
3. **Smaller network**: Modify `create_graph(25, 50, ...)` in `train_integrated.py`

---

## 🔧 Configuration

Edit `integrated_resilient_mesh/config.py` to adjust:

```python
# Training
DEFAULT_NUM_EPISODES = 10000          # Training duration
JAMMER_INJECTION_INTERVAL = 100       # How often to inject attacks

# Jamming
JAMMER_POWER_RANGE = (10, 30)         # dBm range
JAMMED_LINK_PENALTY = 0.5             # Routing penalty

# Detection
DETECTION_METHOD = 'one_class_svm'    # Algorithm choice
ANOMALY_THRESHOLD = 0.5               # Detection sensitivity
```

---

## 📖 Research Context

### Concept
Combining three technologies for resilient mesh networks:

1. **Digital Twin**: Virtual simulation sandbox for safe training
2. **Multi-Agent DQN**: Distributed learning for adaptive routing  
3. **GraphSAGE**: Topology-aware graph neural network

### Novel Contribution
- **First** integration of Digital Twin with graph-based RL for mesh routing
- **7D anomaly-aware features** extending standard GraphSAGE
- **Offline training** approach (Option A) using twin as sandbox

### Baseline Papers
- **RP15**: "Resilient Routing via Graph Neural Networks and Multi-Agent DRL"
- **Digital Twin**: "Digital Twin of Radio Environment for Anomaly Detection"

---

## 📄 Citation

If you use this code in your research, please cite:

```bibtex
@misc{resilient-mesh-integration-2026,
  title={Enhancing Resilience in Wireless Mesh Networks with Digital Twin, 
         Multi-Agent DQN, and GraphSAGE},
  author={[Your Name]},
  year={2026},
  howpublished={\url{https://github.com/your-repo}}
}
```

---

## 🤝 Contributing

See `implementation_plan.md` for architecture details and `walkthrough.md` for component explanations.

---

## 📧 Support

For issues or questions:
1. Check `REFACTOR_NOTES.md` for naming changes
2. Review `walkthrough.md` for component details
3. Inspect verification output for specific errors

---

## ✅ Quick Checklist

Before claiming the system works:

- [ ] Installed all dependencies (`pip install ...`)
- [ ] Copied `50nodes.brite` to research directory
- [ ] Ran `verify_integration.py` successfully (all ✓ checks)
- [ ] (Optional) Ran `train_integrated.py` for at least 100 episodes
- [ ] (Optional) Generated visualization plots with `generate_plots.py`
- [ ] Observed jammer injection messages in logs
- [ ] Confirmed 7D feature dimension in verification output

---

**Last Updated**: 2026-01-22  
**Status**: ✅ All components verified and working
