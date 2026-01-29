import networkx as nx
from random import choice
from helper.graph import compute_path_length,  compute_flow_value
from typing import Tuple
import numpy as np

# reads data from a .brite file and generates graphs
def create_graph(numNodes=100, numEdges=200, fileName="Waxman.brite") -> nx.Graph:
    f = open(fileName)
    for i in range(1, 5):
        f.readline()
    g = nx.Graph()
    for i in range(numNodes):
        q = f.readline().strip()
        line = q.split("\t")
        g.add_node(i, pos=(int(line[1]), int(line[2])))
    for i in range(3):
        f.readline()
    for i in range(numEdges):
        q = f.readline().strip()
        line = q.split("\t")
        g.add_edge(int(line[1]), int(line[2]),
                   weight=float(line[4]), capacity=float(line[5])/100)
    return g


# Create a random route in the network
def get_new_route(graph: nx.Graph) -> Tuple[int, int]:
    nodes = list(graph.nodes)
    done = False
    node1 = -1
    node2 = -1
    while not done:
        try:
            node1 = choice(nodes)
            node2 = choice(nodes)
            while node1 == node2:
                node2 = choice(nodes)
            nx.shortest_path(graph, node1, node2)
            done = True
        except:
            done = False
    # node1 = 0
    # node2 = 20
    return node1, node2

# get new route try catch safe. To be used when nodes are removed from network


def _get_new_route(graph: nx.Graph) -> Tuple[int, int]:
    nodes = list(graph.nodes)
    done = False
    node1 = -1
    node2 = -1
    while not done:
        try:
            node1 = choice(nodes)
            node2 = choice(nodes)
            while node1 == node2:
                node2 = choice(nodes)
            nx.shortest_path(graph, node1, node2)
            done = True
        except:
            done = False

    return node1, node2


def get_flows(graph: nx.Graph, num_flows: int) -> Tuple[int, int]:
    paths = []
    for i in range(num_flows):
        s, t = _get_new_route(graph)
        paths.append(nx.shortest_path(graph, s, t))
    return paths

# adjust the latency and bandwidth to simulate traffic in the network


def adjust_lat_band(graph: nx.Graph, paths: list):
    edges = []
    for path in paths:
        for i in range(len(path)-1):
            if ((path[i], path[i+1])) not in edges and ((path[i+1], path[i])) not in edges:
                edges.append((path[i], path[i+1]))
            # increase latency
            graph[path[i]][path[i+1]]["weight"] = graph[path[i]
                                                        ][path[i+1]]["weight"] ** .3
            if graph[path[i]][path[i+1]]["weight"] > 0.999:
                graph[path[i]][path[i+1]]["weight"] = 0.999
            # decrease bandwidth
            graph[path[i]][path[i+1]]["capacity"] = (graph[path[i]
                                                           ][path[i+1]]["capacity"])**1.2
            if graph[path[i]][path[i+1]]["capacity"] < 0.001:
                graph[path[i]][path[i+1]]["capacity"] = 0.001
    return graph


def cached_method(graph, source, target):
    return nx.astar_path_length(graph, source, target, weight="weight")

def compute_reward(graph, target, path):

    reward = 0.0
    done = False

    current = path[-1]

    # Distance to target
    try:
        dist_now = cached_method(graph, current, target)
    except:
        dist_now = 1e6


    # =========================
    # 1. SUCCESS (Dominant)
    # =========================
    if current == target:

        done = True

        path_len = compute_path_length(graph, tuple(path))
        flow = compute_flow_value(graph, tuple(path))

        reward += 100.0                # Stronger success signal
        reward -= 0.02 * path_len      # Mild length penalty
        reward += 0.3 * flow           # Mild throughput bonus

        return [reward, path_len, flow], done


    # =========================
    # 2. LIVING COST (Small)
    # =========================
    reward -= 0.05


    # =========================
    # 3. PROGRESS (Stronger)
    # =========================
    if len(path) >= 2:

        prev = path[-2]

        try:
            dist_prev = cached_method(graph, prev, target)
        except:
            dist_prev = 1e6

        progress = dist_prev - dist_now

        # Prevent reward explosion
        progress = np.clip(progress, -5, 5)

        reward += 1.0 * progress       # Stronger progress signal


    # =========================
    # 4. LOOP PENALTY (Heavy)
    # =========================
    if len(path) >= 3 and path[-1] == path[-3]:
        reward -= 3.0


    # =========================
    # 5. DEAD-END TERMINATION
    # =========================
    if len(path) > 3 * len(graph.nodes):

        reward -= 50.0                 # Heavy timeout penalty
        done = True
    # Penalize hovering near target without finishing
    if dist_now < 2 and current != target:
        reward -= 2.0
    # =========================
    # 6. FINAL CLIP
    # =========================
    reward = np.clip(reward, -100, 100)

    return [reward], done


def compute_reward_GCN(graph: nx.Graph, target: int, path: list) -> Tuple[list, bool]:
    actual_path_length = compute_path_length(graph, tuple(path))
    actual_flow_value = compute_flow_value(graph, tuple(path))
    if path[-1] == target:
        return [1, actual_path_length, actual_flow_value], True
    elif len(path) >= 3 and path[-1] == path[-3]:
        # print(path, path[-1], path[-3])
        return [-1], False
    else:
        return [-graph[path[-1]][path[-2]]['weight']], False


# Return the max number of neighbors in the graph

def get_max_neighbors(graph: nx.Graph) -> int:
    max_neighbors = 0
    for node in graph.nodes:
        node_neighbors = list(graph.neighbors(node))
        if len(node_neighbors) > max_neighbors:
            max_neighbors = len(node_neighbors)
    return max_neighbors
