
import logging
import time
import os
import sys
import pandas as pd
import torch
import numpy as np
import networkx as nx
from datetime import datetime

# Setup paths
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "RP15")))

# Import Core RP15 components
from environment.util import create_graph, get_max_neighbors, adjust_lat_band, get_flows
from models.GraphSAGE import GraphSAGEAgent  # Import GraphSAGEAgent instead

# Import Integration Components
from integrated_resilient_mesh.config import *
from integrated_resilient_mesh.digital_twin import MeshNetworkTwin, JammerScenarioSimulator
from integrated_resilient_mesh.detection import AnomalyBridge
from integrated_resilient_mesh.environment import ResilientMeshEnv
from integrated_resilient_mesh.models import EnhancedGraphSAGEPolicy
from models.DQN import ReplayMemory, Transition  # Reuse base logic from RP15

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ResilientGraphSAGEAgent(GraphSAGEAgent):
    """
    Enhanced GraphSAGE Agent for resilient mesh routing.
    Inherits from GraphSAGEAgent to support dual replay buffers.
    """
    def __init__(self, outputs, policy_net, target_net, num_nodes, env):
        super().__init__(outputs, policy_net, target_net, num_nodes, env)
        # Feedback #6: Dual buffers to prevent forgetting clean policy while jammed
        self.clean_memory = ReplayMemory(10000)
        self.jammed_memory = ReplayMemory(10000)
        # Default to clean
        self.memory = self.clean_memory
        
    def set_regime(self, jammed=False):
        """Switch memories based on environment regime."""
        self.memory = self.jammed_memory if jammed else self.clean_memory
        
        # Feedback #5: Regime-based Learning Rate
        lr = 5e-4 if jammed else 1e-3
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def optimize_model(self):
        """Override to sample from both buffers if desired, or active one."""
        # For now, we sample from the active regime's buffer to focus on current task
        # but the curriculum is preserved in the other buffer.
        super().optimize_model()

def train_resilient_routing(num_episodes=DEFAULT_NUM_EPISODES, save_path="training_results"):
    logger.info("Initializing Integrated Resilient Mesh System...")
    
    # 1. Initialize Graph
    G = create_graph(50, 100, "50nodes.brite")
    # Add initial traffic flows to set realistic weights
    flows = get_flows(G, 20)
    adjust_lat_band(G, flows)
    
    num_nodes = len(G.nodes)
    max_neighbors = get_max_neighbors(G)
    
    # 2. Initialize Integration Components
    logger.info("Booting Digital Twin...")
    twin = MeshNetworkTwin(G, radio_map_config={'scene_size': (1000, 1000)})
    
    logger.info("Initializing Anomaly Bridge...")
    bridge = AnomalyBridge(method=DETECTION_METHOD)
    # Optional: Pre-train bridge if data available
    
    simulator = JammerScenarioSimulator(twin)
    
    # 3. Create Environment
    logger.info("Creating Resilient Environment...")
    env = ResilientMeshEnv(
        save_file=os.path.join(save_path, "resilient_training_log.csv"),
        num_nodes=num_nodes,
        max_neighbors=max_neighbors,
        graph=G,
        digital_twin=twin,
        anomaly_bridge=bridge
    )
    
    # 4. Create Policy Networks
    logger.info(f"Building Enhanced GraphSAGE Policy (Input Dim: {TOTAL_NODE_FEAT_DIM})...")
    policy_net = EnhancedGraphSAGEPolicy(
        num_nodes=num_nodes,
        out_dim=num_nodes, # Output is Q-value for each neighbor (mapped to node index) or node?
                           # RP15 GraphSAGEAgent uses 'outputs=num_nodes' for action space
        node_feat_dim=TOTAL_NODE_FEAT_DIM
    ).to(device)
    
    target_net = EnhancedGraphSAGEPolicy(
        num_nodes=num_nodes,
        out_dim=num_nodes,
        node_feat_dim=TOTAL_NODE_FEAT_DIM
    ).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()
    
    # 5. Create Agent
    agent = ResilientGraphSAGEAgent(
        outputs=num_nodes,
        policy_net=policy_net,
        target_net=target_net,
        num_nodes=num_nodes,
        env=env
    )
    
    # 6. Training Loop
    logger.info(f"Starting Training for {num_episodes} episodes...")
    
    jammer_stats = {'episodes_jammed': 0, 'successful_routes_jammed': 0}
    
    # Track for visualization
    all_rewards = []
    jammer_active_episodes = []
    episode_metrics = []
    
    prev_jamming_active = False # Track for memory flushing
    
    for i_episode in range(num_episodes):
        # Scenario Management - RANDOM JAMMER INJECTION

        jamming_active = False

        # Phase-based jammer probability
        if i_episode < 100:
            jam_prob = 0.0          # No jamming (warm-up)
        elif i_episode < 300:
            jam_prob = 0.2          # Light jamming
        else:
            jam_prob = 0.6          # Heavy jamming


        # Inject jammer based on phase
        if ENABLE_JAMMING and np.random.random() < jam_prob:

            logger.info(f"Injecting Jamming Scenario at Episode {i_episode}")

            # Scale jammer power
            if i_episode < 300:
                jammer_power = np.random.uniform(5, 15)     # Weak jammer
            else:
                jammer_power = np.random.uniform(*JAMMER_POWER_RANGE)  # Full power

            simulator.inject_scenario('static', power=jammer_power)

            jamming_active = True
            jammer_stats['episodes_jammed'] += 1
            jammer_active_episodes.append(i_episode)

        else:
            # Clear jammers if active
            if env.jammer_active:
                simulator.clear()
                env.clear_jammers()
        
        # Feedback #5 & #6: Update agent regime (Memory & LR)
        if jamming_active != prev_jamming_active:
            logger.info(f"Jammer state changed to {jamming_active}. Switching regime.")
            agent.set_regime(jamming_active)
            prev_jamming_active = jamming_active

        
        # ORIGINAL INTERVAL-BASED CODE (COMMENTED OUT)
        # if i_episode > 0 and i_episode % JAMMER_INJECTION_INTERVAL == 0:
        #     logger.info(f"Injecting Jamming Scenario at Episode {i_episode}")
        #     simulator.inject_scenario('static', power=25)
        #     jamming_active = True
        #     jammer_stats['episodes_jammed'] += 1
        #     jammer_active_episodes.append(i_episode)
        # elif i_episode % JAMMER_INJECTION_INTERVAL == 20: # Stop after 20 eps
        #     simulator.clear()
        #     env.clear_jammers()
            
        # Agent Run (Single Episode usually handled by agent.run() in RP15, 
        # but we need step-by-step control for jamming injection OR modify run loop)
        
        # Since RP15 Agent.run() loops internally, we should probably implement our own loop 
        # or subclass allow callbacks. Writing explicit loop here for control.
        
        state, data = env.reset()
        mask = data['valid_actions']
        # GraphSAGEAgent.select_action expects: (Data object, mask) tuple
        # It will create the DataLoader internally
        state_input = (state, mask)
        
        total_reward = 0
        pdr_values = [] # Track PDR for average
        update_step = 0
        
        # Step loop
        for t in range(40): # Max steps per episode
            # Select Action - pass (Data, mask) directly
            action_idx = agent.select_action(state_input) 
            
            # Step
            next_state_data, rewards, done, info = env.step(action_idx.item())

            # Extract scalar reward safely
            if isinstance(rewards, (list, tuple)):
                reward = float(rewards[0])
            else:
                reward = float(rewards)

            total_reward += reward
            pdr_values.append(info.get('pdr', 1.0))

            
            # Prepare Next Input - (Data, mask) format
            next_mask = info['valid_actions']
            next_state_input = (next_state_data, next_mask)
            
            if done:
                next_state_input = None
                
            # Store Memory
            tensor_reward = torch.tensor([reward], dtype=torch.float32, device=device)
            agent.memory.push(state_input, action_idx, next_state_input, tensor_reward)
            
            # Move State
            state_input = next_state_input
            
            # Optimize
            update_step += 1
            if update_step % 4 == 0:
                agent.optimize_model()

            
            if done:
                break
                
        # Track metrics
        all_rewards.append(total_reward)
        avg_pdr = np.mean(pdr_values) if pdr_values else 1.0
        episode_metrics.append({
            'episode': i_episode,
            'reward': total_reward,
            'jammed': jamming_active,
            'jammed': jamming_active,
            'steps': t,
            'avg_pdr': float(avg_pdr),
            'success': (env.path[-1] == env.target) if len(env.path) > 0 else False
        })
                
        # Target Update
        if i_episode % 10 == 0:
            agent.target_net.load_state_dict(agent.policy_net.state_dict())
            
            # Save metrics periodically
            metrics_df = pd.DataFrame(episode_metrics)
            metrics_path = os.path.join(save_path, "episode_metrics.csv")
            metrics_df.to_csv(metrics_path, index=False)
            
        if i_episode % 1 == 0: # Log every episode for debugging
            last_metric = episode_metrics[-1]
            logger.info(f"Episode {i_episode} | Reward: {total_reward:.2f} | PDR: {last_metric['avg_pdr']:.4f} | Success: {last_metric['success']} | Jamming: {env.jammer_active}")

    logger.info("Training Complete.")
    
    # Save metrics for visualization
    # import pandas as pd # Removed to use global pd
    metrics_df = pd.DataFrame(episode_metrics)
    metrics_path = os.path.join(save_path, "episode_metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)
    logger.info(f"Saved episode metrics to {metrics_path}")
    
    # Save Model
    torch.save(agent.policy_net.state_dict(), os.path.join(save_path, "resilient_graphsage.pth"))

if __name__ == "__main__":
    if not os.path.exists("training_results"):
        os.makedirs("training_results")
    train_resilient_routing()

