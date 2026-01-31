
import gymnasium as gym 
import torch
import numpy as np
import sys
import os
from copy import deepcopy
from torch_geometric.data import Data

# Add local path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

from ..config import *

try:
    # Import base environment from RP15
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "RP15")))
    from environment.graph_env import Env as GraphEnv
    from environment.util import get_new_route, compute_reward
    from helper.graph import get_neighbors
except ImportError:
    print("Error: Could not import RP15 base environment.")
    raise

class ResilientMeshEnv(GraphEnv):
    """
    Resilient Mesh Network Environment.
    
    Wraps the standard GraphEnv to add:
    1. Jamming simulation via Digital Twin
    2. Anomaly detection via Anomaly Bridge
    3. Enhanced state representation with anomaly features
    4. Modified reward structure for resilience
    """
    
    def __init__(self, save_file, num_nodes, max_neighbors, graph, 
                 digital_twin, anomaly_bridge):
        """
        Initialize the resilient environment.
        
        Args:
            save_file (str): Path to save logs
            num_nodes (int): Number of nodes
            max_neighbors (int): Max neighbors per node
            graph (nx.Graph): Network topology
            digital_twin (MeshNetworkTwin): The connected digital twin
            anomaly_bridge (AnomalyBridge): Bridge for detection
        """
        # Initialize base environment
        super().__init__(save_file, num_nodes, max_neighbors, graph)
        
        self.digital_twin = digital_twin
        self.anomaly_bridge = anomaly_bridge
        
        self.affected_links = set()
        self.jammer_active = False
        self.current_step_reward = 0
        
        # Train the anomaly bridge on "clean" initial state
        self._warmup_anomaly_detection()
        
        # Store clean base graph to restore after episodes
        self.base_graph = deepcopy(self.graph)
        
    def _warmup_anomaly_detection(self):
        print("Warming up anomaly detector...")

        samples = []

        # Collect clean data
        for _ in range(50):
            obs = self.digital_twin.get_node_observations()
            expected = {n: -50.0 for n in obs}

            for n in obs:
                diff = abs(obs[n] - expected[n])
                samples.append([diff])

        if samples:
            self.anomaly_bridge.train(np.array(samples))
 

    def inject_jammer(self, position=None, power=20, target_node=None, duration=10):
        """Activate a jammer in the environment."""
        self.digital_twin.inject_jammer(position, power, target_node)
        self.jammer_active = True
        self._update_network_conditions()
        
    def clear_jammers(self):
        """Remove all jammers."""
        self.digital_twin.clear_jammers()
        self.jammer_active = False
        self.affected_links = set()
        # Reset network conditions (simplified)
        self.graph = deepcopy(self.digital_twin.graph)
        
    def _update_network_conditions(self):
        """Reflect jamming effects on the graph topology/weights."""
        self.affected_links = set(self.digital_twin.get_affected_links())
        
        # Degrade compromised links
        for u, v in self.affected_links:
            if self.graph.has_edge(u, v):
                # Increase latency significantly
                self.graph[u][v]['weight'] = min(self.graph[u][v]['weight'] * 5.0, 1.0)
                # Decrease capacity effectively to zero
                self.graph[u][v]['capacity'] = max(self.graph[u][v]['capacity'] * 0.1, 0.001)

    def compute_node_features(self):
        """
        Compute extended node features.
        Base (4) + Anomaly (3) = 7 dimensions.
        """
        # 1. Get base features from parent (Source, Target, Latency, BW)
        # Note: GCN_Env.compute_node_features returns a Tensor
        base_features = super().compute_node_features()
        
        # 2. Get anomaly features from Bridge
        # Need current real-time observations from Twin simulation
        current_obs = self.digital_twin.get_node_observations()
        
        anomaly_features = self.anomaly_bridge.get_node_features(
            self.num_nodes_in_graph, 
            current_obs, 
            self.digital_twin
        )
        
        # 3. Concatenate
        combined_features = torch.cat([base_features, anomaly_features], dim=1)
        
        return combined_features

    def step(self, action):
        """
        Execute step with modified reward logic for resilience.
        """
        # Execute base step
        # GraphEnv returns: Data, reward, done, info
        # But wait, parent step() calls compute_node_features() privately
        # We overrode compute_node_features(), so it should use ours?
        # Yes, standard method resolution.
        
        obs, reward, done, info = super().step(action)
        
        # Conflict #2 & Feedback #4: Continuous Reward Integration
        # Instead of binary penalty, use PDR (Packet Delivery Rate) to scale success/progress
        pdr = 1.0
        if len(self.path) >= 2:
            prev = self.path[-2]
            curr = self.path[-1]
            pdr = self.digital_twin.get_link_pdr(prev, curr)
            
            # Continuous penalty: reward is scaled by PDR
            if reward is not None:
                # If PDR is low (jammed), reward is heavily reduced
                # Using 0.05 + 0.95*pdr ensures even a totally jammed link has a tiny base
                # but basically kills the reward signal for that step.
                reward *= (0.05 + 0.95 * pdr)
        
        # Feedback #3: Low-Anomaly Reward Bonus
        # Reward the agent for choosing nodes that are behaving normally (clean spectrum)
        current_obs = self.digital_twin.get_node_observations()
        # Use current baseline from bridge
        baseline_expectation = {n: self.anomaly_bridge.baseline.get(n, -50) for n in current_obs}
        
        anomaly_scores = self.anomaly_bridge.detect(
            current_obs,
            baseline_expectation
        )
        
        score = anomaly_scores.get(self.current_node, 0.0)
        if reward is not None:
             reward += 0.2 * (1.0 - score)
        
        info['pdr'] = pdr
        
        
        # Conflict #5: Force recompute features to ensure consistency
        # REMOVED: super().step(action) calls overridden compute_node_features() implicitly.
        # Calling it again here causes double-updates to the anomaly baseline.
        # node_data = self.compute_node_features()
        # obs.x = node_data
        
        # Ensure edge attributes are added (GraphEnv doesn't include them by default)
        _, edge_weights = self.get_edge_list()
        obs.edge_attr = edge_weights
        
        return obs, reward, done, info

    def reset(self):
        """Reset environment state."""
        # Conflict #1: Restore graph to clean state after each episode
        # This prevents JAMMING weights from leaking into subsequent episodes
        self.graph = deepcopy(self.base_graph)
        
        # Force update edge list/weights for the base graph
        self.update_edges_weights()

        obs, info = super().reset()
        
        # Ensure initial observation has edge attributes
        _, edge_weights = self.get_edge_list()
        obs.edge_attr = edge_weights
        
        return obs, info
