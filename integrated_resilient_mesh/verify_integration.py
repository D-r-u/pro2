
import os
import sys
import torch
import logging
import numpy as np

# Setup paths
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "RP15")))

from integrated_resilient_mesh.config import *
from integrated_resilient_mesh.train_integrated import ResilientGraphSAGEAgent, train_resilient_routing
from integrated_resilient_mesh.digital_twin import MeshNetworkTwin, JammerScenarioSimulator
from integrated_resilient_mesh.environment import ResilientMeshEnv
from integrated_resilient_mesh.models import EnhancedGraphSAGEPolicy
from environment.util import create_graph, get_max_neighbors

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("VERIFIER")

def verify_system_components():
    logger.info("--- Starting System Verification ---")
    
    # 1. Verify Graph Creation
    try:
        G = create_graph(50, 100, "50nodes.brite")
        logger.info(f"✓ Graph created successfully: {len(G.nodes)} nodes, {len(G.edges)} edges")
    except Exception as e:
        logger.error(f"✗ Graph creation failed: {e}")
        return False
        
    # 2. Verify Digital Twin
    try:
        twin = MeshNetworkTwin(G)
        logger.info("✓ Digital Twin initialized")
        
        # Test Jammer Injection
        twin.inject_jammer(position=(50, 50), power=30)
        assert len(twin.active_jammers) == 1
        logger.info("✓ Jammer injection successful")
        
        # Test Observation
        obs = twin.get_node_observations()
        assert len(obs) == 50
        logger.info("✓ Observation generation successful")
        
    except Exception as e:
        logger.error(f"✗ Digital Twin check failed: {e}")
        return False
        
    # 3. Verify Environment & Anomaly Bridge
    try:
        # Mock bridge for speed
        class MockBridge:
            def train(self, data):
                # Dummy training (do nothing)
                pass

            def get_node_features(self, n, obs, twin):
                return torch.zeros((n, ANOMALY_FEAT_DIM))

        env = ResilientMeshEnv(
            save_file="test_log.csv",
            num_nodes=50,
            max_neighbors=50,
            graph=G,
            digital_twin=twin,
            anomaly_bridge=MockBridge()
        )
        
        # Test Reset
        data, _ = env.reset()
        assert data.x.shape[1] == TOTAL_NODE_FEAT_DIM # 4 base + 3 anomaly
        logger.info(f"✓ Environment reset successful. Feature dim: {data.x.shape[1]}")
        
        # Test Step with Jamming
        env.inject_jammer(target_node=0, power=30)
        assert env.jammer_active
        # Pick a valid neighbor action
        valid = env.get_valid_actions()
        action = torch.where(valid[0])[0][0].item()

        _, reward, _, _ = env.step(action)

        logger.info(f"✓ Environment step successful. Reward: {reward}")
        
    except Exception as e:
        logger.error(f"✗ Environment check failed: {e}")
        return False
        
    logger.info("--- All Component Checks Passed ---")
    return True

if __name__ == "__main__":
    success = verify_system_components()
    if success:
        print("\nReady for full training verification.")
    else:
        print("\nVerification failed.")
