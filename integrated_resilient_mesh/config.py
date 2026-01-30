# Integrated Resilient Mesh Network System
# Combines Digital Twin + Multi-Agent DQN + GraphSAGE

import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Node feature dimensions
BASE_NODE_FEAT_DIM = 6      # Original(4) + visited(1) + delta_lat(1)
ANOMALY_FEAT_DIM = 3        # New: anomaly_score, interference, reliability
TOTAL_NODE_FEAT_DIM = BASE_NODE_FEAT_DIM + ANOMALY_FEAT_DIM

# Training configuration
DEFAULT_NUM_NODES = 50
DEFAULT_MAX_NEIGHBORS = 50
DEFAULT_NUM_EPISODES = 2000
#DEFAULT_NUM_EPISODES = 10000


# Jammer scenario configuration
JAMMER_INJECTION_INTERVAL = 100  # Inject jammer every N episodes
JAMMER_POWER_RANGE = (10, 30)    # dBm
JAMMER_DURATION_RANGE = (5, 20)  # episodes
ENABLE_JAMMING = True   # <<< TURN OFF / ON HERE


# Anomaly detection configuration  
DETECTION_METHOD = 'unsupervised_threshold'  # Options: one_class_svm, lof, unsupervised_threshold
ANOMALY_THRESHOLD = 0.5

# Reward penalties
JAMMED_LINK_PENALTY = 5
