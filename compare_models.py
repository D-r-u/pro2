
import logging
import time
import os
import sys
import pandas as pd
import torch
import numpy as np
import networkx as nx
from datetime import datetime
from tqdm import tqdm

# Setup paths
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "RP15")))
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

# Core RP15 imports
from environment.util import create_graph, get_max_neighbors, adjust_lat_band, get_flows
from environment.graph_env import Env as BaseEnv
from models.GraphSAGE import GraphSAGEPolicy, GraphSAGEAgent
from models.GCN import GCN, GCN_Agent
from models.DQN import ReplayMemory

# Integration imports
from integrated_resilient_mesh.config import *
from integrated_resilient_mesh.digital_twin import MeshNetworkTwin, JammerScenarioSimulator
from integrated_resilient_mesh.detection import AnomalyBridge
from integrated_resilient_mesh.environment import ResilientMeshEnv
from integrated_resilient_mesh.models import EnhancedGraphSAGEPolicy

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def run_experiment(model_type, use_dt, num_episodes, save_dir):
    """
    Runs a training experiment for a specific configuration.
    
    Args:
        model_type: 'GCN' or 'GraphSAGE'
        use_dt: Boolean, whether to use Digital Twin integration
        num_episodes: Number of episodes to train
        save_dir: Directory to save results
    """
    exp_name = f"{model_type}_{'DT' if use_dt else 'Baseline'}"
    logger.info(f"--- Starting Experiment: {exp_name} ---")
    
    # 1. Setup Graph
    G = create_graph(50, 100, "50nodes.brite")
    flows = get_flows(G, 20)
    adjust_lat_band(G, flows)
    num_nodes = len(G.nodes)
    max_neighbors = get_max_neighbors(G)

    # 2. Setup Environment
    if use_dt:
        twin = MeshNetworkTwin(G, radio_map_config={'scene_size': (1000, 1000)})
        bridge = AnomalyBridge(method=DETECTION_METHOD)
        simulator = JammerScenarioSimulator(twin)
        
        env = ResilientMeshEnv(
            save_file=os.path.join(save_dir, f"{exp_name}_log.csv"),
            num_nodes=num_nodes,
            max_neighbors=max_neighbors,
            graph=G,
            digital_twin=twin,
            anomaly_bridge=bridge
        )
        feat_dim = TOTAL_NODE_FEAT_DIM
    else:
        env = BaseEnv(
            os.path.join(save_dir, f"{exp_name}_log.csv"),
            num_nodes_in_graph=num_nodes,
            max_neighbors=max_neighbors,
            graph=G
        )
        feat_dim = 6 # (src, tgt, lat, bw, visited, delta_lat)

    # 3. Setup Model
    if model_type == 'GraphSAGE':
        if use_dt:
            policy_net = EnhancedGraphSAGEPolicy(num_nodes, num_nodes, feat_dim).to(device)
            target_net = EnhancedGraphSAGEPolicy(num_nodes, num_nodes, feat_dim).to(device)
        else:
            policy_net = GraphSAGEPolicy(num_nodes, num_nodes, feat_dim).to(device)
            target_net = GraphSAGEPolicy(num_nodes, num_nodes, feat_dim).to(device)
        
        agent = GraphSAGEAgent(num_nodes, policy_net, target_net, num_nodes, env)
    
    elif model_type == 'GCN':
        # GCN in RP15 doesn't take feat_dim in constructor, it's hardcoded to 3 in GATConv? 
        # Actually GCN.py line 30: self.conv1 = GATConv(3, conv1_out, edge_dim=1)
        # We might need to adjust this if using DT (feat_dim=7)
        if use_dt:
            policy_net = GCN(num_nodes, num_nodes, feat_dim).to(device)
            target_net = GCN(num_nodes, num_nodes, feat_dim).to(device)
        else:
            policy_net = GCN(num_nodes, num_nodes, feat_dim).to(device)
            target_net = GCN(num_nodes, num_nodes, feat_dim).to(device)
        agent = GCN_Agent(num_nodes, policy_net, target_net, num_nodes, env)

    # 4. Training Loop
    start_time = time.time()
    
    # We use agent.run() if it supports the environment, 
    # but for DT we need jammer injection.
    
    episode_metrics = []
    
    try:
        for i_episode in tqdm(range(num_episodes), desc=exp_name):
            # Jammer Injection for DT
            jamming_active = False
            if use_dt and ENABLE_JAMMING:
                if i_episode >= 100: # Wait for warm up
                    jam_prob = 0.2 if i_episode < 300 else 0.6
                    if np.random.random() < jam_prob:
                        jammer_power = np.random.uniform(10, 30)
                        simulator.inject_scenario('static', power=jammer_power)
                        jamming_active = True
                    else:
                        if env.jammer_active:
                            simulator.clear()
                            env.clear_jammers()

            # Run Episode
            obs, data = env.reset()
            mask = data['valid_actions']
            state = (obs, mask)
            total_reward = 0
            success = False
            
            for t in range(50): # Max steps
                action = agent.select_action(state)
                next_obs, reward, done, info = env.step(action.item())
                
                total_reward += reward
                next_mask = info['valid_actions']
                next_state = (next_obs, next_mask) if not done else None
                
                # Record Success (reward > 0.5 usually indicates reaching destination or a positive outcome)
                if reward > 0.5:
                    success = True
                
                agent.memory.push(state, action, next_state, torch.tensor([reward], device=device))
                state = next_state
                
                if t % 4 == 0:
                    agent.optimize_model()
                
                if done:
                    break
            
            episode_metrics.append({
                'episode': i_episode,
                'reward': total_reward,
                'success': 1 if success else 0,
                'jammed': 1 if jamming_active else 0,
                'steps': t
            })

            if i_episode % 10 == 0:
                agent.target_net.load_state_dict(agent.policy_net.state_dict())
    except Exception as loop_err:
        logger.error(f"Error during training loop of {exp_name}: {loop_err}")
        import traceback
        traceback.print_exc()
        if not episode_metrics: # If it failed on first few eps, return empty
            return None

    duration = time.time() - start_time
    
    # 5. Summarize
    df = pd.DataFrame(episode_metrics)
    summary = {
        'model': model_type,
        'mode': 'DT' if use_dt else 'Baseline',
        'avg_reward': df['reward'].mean(),
        'success_rate': df['success'].mean(),
        'avg_steps': df['steps'].mean(),
        'training_time': duration
    }
    
    # Save detailed logs
    df.to_csv(os.path.join(save_dir, f"{exp_name}_results.csv"), index=False)
    
    return summary

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--outdir", type=str, default="comparison_results")
    args = parser.parse_args()

    if not os.path.exists(args.outdir):
        os.makedirs(args.outdir)

    results = []

    # Run 4 Configurations
    configs = [
        ('GraphSAGE', False),
        ('GraphSAGE', True),
        ('GCN', False),
        ('GCN', True)
    ]

    for model, use_dt in configs:
        try:
            summary = run_experiment(model, use_dt, args.episodes, args.outdir)
            results.append(summary)
        except Exception as e:
            logger.error(f"Failed to run {model} (DT={use_dt}): {e}")
            import traceback
            traceback.print_exc()

    # Save Comparison Report
    results_df = pd.DataFrame(results)
    report_path = os.path.join(args.outdir, "comparison_summary.csv")
    results_df.to_csv(report_path, index=False)
    
    print("\n" + "="*30)
    print("COMPARISON SUMMARY")
    print("="*30)
    print(results_df.to_string(index=False))
    print("="*30)
    print(f"Full report saved to {report_path}")

if __name__ == "__main__":
    main()
