from helper.graph import compute_flow_value
import networkx as nx
from environment.util import create_graph, get_flows, adjust_lat_band
import os
from environment.env import Env as link_hop_env
from models.DQN import *
import time
#from models.GCN import GCN_Agent, GCN
from environment.graph_env import Env
from models.GraphSAGE import GraphSAGEPolicy, GraphSAGEAgent
import pandas as pd
from datetime import datetime

directory = "training_data"
results_file = "training_results.csv"


if not os.path.exists(directory):
    os.makedirs(directory)

# uncomment to use seeds
# torch.manual_seed(1)
# np.random.seed(1)
# random.seed(1)
# torch.cpu.manual_seed(1)

lwr = -1.51  # used for evaluating models based on reward function
NODE_FEATURE_DIM = 4


def save_results(model_name, training_time, metrics, num_episodes):
    """Save training results to CSV file"""
    if len(metrics['loss']) > 0:
        avg_loss = sum(metrics['loss']) / len(metrics['loss'])
    else:
        avg_loss = 0
    
    avg_reward = sum(metrics['reward']) / len(metrics['reward']) if metrics['reward'] else 0
    avg_path_length = sum(metrics['path_length']) / len(metrics['path_length']) if metrics['path_length'] else 0
    avg_eps_reward = sum(metrics['eps_reward']) / len(metrics['eps_reward']) if metrics['eps_reward'] else 0
    
    result = {
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'model': model_name,
        'episodes': num_episodes,
        'training_time_seconds': training_time,
        'avg_loss': avg_loss,
        'avg_reward': avg_reward,
        'avg_path_length': avg_path_length,
        'avg_episode_reward': avg_eps_reward,
        'total_steps': len(metrics['reward'])
    }
    
    # Create or append to CSV file
    if os.path.exists(results_file):
        df_existing = pd.read_csv(results_file)
        df_new = pd.DataFrame([result])
        df = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df = pd.DataFrame([result])
    
    df.to_csv(results_file, index=False)
    print(f"\n✓ Results saved to {results_file}")
    print(f"  Model: {model_name}")
    print(f"  Time: {training_time:.2f}s")
    print(f"  Avg Reward: {avg_reward:.4f}")
    print(f"  Avg Loss: {avg_loss:.6f}")
    print("-" * 50)



def ma():
    t0 = time.time()
    contn = "yes"
    env = link_hop_env(directory +
                       "/" + "50Nodes_wax" + ".csv",  G)

    env.graph = adjust_lat_band(env.graph, flows)
    model = MultiAgent(env)
    model.run(10000)
    eps_run = 1000
    while contn == "yes":
        model.run(eps_run)
        inp = input("continue training?")
        sp = inp.split(" ")
        contn = sp[0]
        if len(sp) > 1:
            eps_run = int(sp[1])

    evlt = ""
    evlt = input("evaluate model?")
    if evlt == "yes":
        model.test(2000)
    model.env.graph.remove_nodes_from(nodes_to_remove)
    retrn = input("retrain?")
    while retrn == "yes":
        model.run(2000)
        retrn = input("retrain?")

    t1 = time.time()
    total = t1-t0
    print(f"Multi Agent {round(total/60, 2)} mins")
    
def gcn():
    num_nodes = 50
    max_neighbors = 50

    environment = Env("training_data/save_file",
                      num_nodes_in_graph=num_nodes, 
                      max_neighbors=max_neighbors,
                      graph = G )

    policy_net = GCN(num_nodes, max_neighbors).to(device)
    target_net = GCN(num_nodes, max_neighbors).to(device)

    gcn = GraphSAGEAgent(
        outputs=num_nodes,
        policy_net=policy_net,
        target_net=target_net,
        num_nodes=num_nodes,
        env=environment
    )
    start_time = time.time()
    num_episodes = 10000
    gcn.run(num_episodes)
    training_time = time.time() - start_time
    print(f'GCN took {training_time:.2f} (s)')
    
    # Save results to CSV
    save_results('GCN', training_time, gcn.metrics, num_episodes)

def graph_sage():
    num_nodes = 50
    max_neighbors = 50

    environment = Env("training_data/save_file",
                      num_nodes_in_graph=num_nodes, 
                      max_neighbors=max_neighbors,
                      graph = G )

    policy_net = GraphSAGEPolicy(
        num_nodes=num_nodes,
        out_dim=max_neighbors,
        node_feat_dim=NODE_FEATURE_DIM
    ).to(device)

    target_net = GraphSAGEPolicy(
        num_nodes=num_nodes,
        out_dim=max_neighbors,
        node_feat_dim=NODE_FEATURE_DIM
    ).to(device)


    gcn = GraphSAGEAgent(
        outputs=num_nodes,
        policy_net=policy_net,
        target_net=target_net,
        num_nodes=num_nodes,
        env=environment
    )
    start_time = time.time()
    num_episodes = 10000
    gcn.run(num_episodes)
    training_time = time.time() - start_time
    print(f'GraphSAGE took {training_time:.2f} (s)')
    
    # Save results to CSV
    save_results('GraphSAGE', training_time, gcn.metrics, num_episodes)



def spf():
    t0 = time.time()
    env = link_hop_env(directory +
                       "/" + "spf_150" + ".csv",  G)
    env.graph = adjust_lat_band(env.graph, flows)
    env.graph.remove_nodes_from(nodes_to_remove)

    good = 0
    bad = 0
    reward = 0
    for _ in range(10000):

        obs, done = env.reset(), False

        path = nx.shortest_path(env.graph, obs[0], obs[1])

        for i in range(1, len(path)):
            action = env.neighbors.index(path[i])
            obs, reward, done, infos = env.step(action)

        if reward == 1.01 or reward == lwr:
            good += 1
        else:
            bad += 1
    t1 = time.time()
    total = t1-t0
    success_rate = good / float(good + bad)
    print(f"spf {round(total/60, 2)} mins")
    print(f"spf % Routed: {success_rate}")
    
    # Save SPF results to CSV
    spf_result = {
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'model': 'SPF',
        'episodes': 10000,
        'training_time_seconds': total,
        'success_rate': success_rate,
        'good_routes': good,
        'bad_routes': bad
    }
    
    if os.path.exists(results_file):
        df_existing = pd.read_csv(results_file)
        df_new = pd.DataFrame([spf_result])
        df = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df = pd.DataFrame([spf_result])
    
    df.to_csv(results_file, index=False)
    print(f"✓ SPF results saved to {results_file}\n")



def ecmp():
    t0 = time.time()
    env = link_hop_env(directory +
                       "/" + "ecmp_150" + ".csv",    G)
    env.graph.remove_nodes_from(nodes_to_remove)

    good = 0
    bad = 0
    reward = 0
    for _ in range(10_000):

        obs, done = env.reset(), False
        # print(obs)

        paths = nx.all_shortest_paths(env.graph, obs[0], obs[1])
        path = []
        b = -1

        for p in paths:
            if compute_flow_value(env.graph, tuple(p)) > b:
                b = compute_flow_value(env.graph, tuple(p))
                path = p

        for i in range(1, len(path)):
            action = env.neighbors.index(path[i])
            obs, reward, done, infos = env.step(action)

        if reward == 1.01 or reward == lwr:
            good += 1
        else:
            bad += 1

    t1 = time.time()
    total = t1-t0
    success_rate = good / float(good + bad)
    print(f"ecmp {round(total/60, 2)} mins")
    print(f"ecmp % Routed: {success_rate}")
    
    # Save ECMP results to CSV
    ecmp_result = {
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'model': 'ECMP',
        'episodes': 10000,
        'training_time_seconds': total,
        'success_rate': success_rate,
        'good_routes': good,
        'bad_routes': bad
    }
    
    if os.path.exists(results_file):
        df_existing = pd.read_csv(results_file)
        df_new = pd.DataFrame([ecmp_result])
        df = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df = pd.DataFrame([ecmp_result])
    
    df.to_csv(results_file, index=False)
    print(f"✓ ECMP results saved to {results_file}\n")



def genrt_flows(num_flows):
    env = link_hop_env(directory +
                       "/" + "flow_genrtr" + ".csv", G)
    flows = get_flows(env.graph, num_flows)
    return flows


G = create_graph(50,   100,   "50nodes.brite")
flows = genrt_flows(70)
nodes_to_remove = []
#ma()
graph_sage()
#gcn()
ecmp()
spf()
