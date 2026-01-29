"""
Visualization utilities for training analysis and result verification.
Generates line graphs, bar charts, scatter plots, heatmaps, and confusion matrices.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import networkx as nx
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report
import os

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


def plot_training_curves(csv_path, save_dir="plots"):
    """
    Plot training curves: reward, loss, path length over episodes.
    
    Args:
        csv_path: Path to training log CSV
        save_dir: Directory to save plots
    """
    os.makedirs(save_dir, exist_ok=True)
    
    try:
        df = pd.read_csv(csv_path)
        print(f"Loaded {len(df)} episodes from {csv_path}")
    except FileNotFoundError:
        print(f"Error: {csv_path} not found. Run training first.")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Training Progress Over Episodes', fontsize=16, fontweight='bold')
    
    # 1. Episode Reward Over Time
    if 'reward' in df.columns:
        ax = axes[0, 0]
        ax.plot(df.index, df['reward'], alpha=0.6, linewidth=0.5, color='steelblue')
        # Add moving average
        window = min(100, len(df) // 10)
        if window > 1:
            rolling_mean = df['reward'].rolling(window=window, min_periods=1).mean()
            ax.plot(df.index, rolling_mean, linewidth=2, color='darkblue', label=f'{window}-Episode MA')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Cumulative Reward')
        ax.set_title('Episode Reward Progression')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # 2. Path Length Over Time
    if 'steps' in df.columns or 'path_length' in df.columns:
        ax = axes[0, 1]
        length_col = 'path_length' if 'path_length' in df.columns else 'steps'
        ax.plot(df.index, df[length_col], alpha=0.6, linewidth=0.5, color='coral')
        window = min(100, len(df) // 10)
        if window > 1:
            rolling_mean = df[length_col].rolling(window=window, min_periods=1).mean()
            ax.plot(df.index, rolling_mean, linewidth=2, color='darkred', label=f'{window}-Episode MA')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Path Length (Hops)')
        ax.set_title('Routing Efficiency (Lower is Better)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # 3. Latency Over Time
    if 'latency' in df.columns:
        ax = axes[1, 0]
        ax.plot(df.index, df['latency'], alpha=0.6, linewidth=0.5, color='green')
        window = min(100, len(df) // 10)
        if window > 1:
            rolling_mean = df['latency'].rolling(window=window, min_periods=1).mean()
            ax.plot(df.index, rolling_mean, linewidth=2, color='darkgreen', label=f'{window}-Episode MA')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Latency')
        ax.set_title('Network Latency')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # 4. Bandwidth Over Time
    if 'bandwidth' in df.columns:
        ax = axes[1, 1]
        ax.plot(df.index, df['bandwidth'], alpha=0.6, linewidth=0.5, color='purple')
        window = min(100, len(df) // 10)
        if window > 1:
            rolling_mean = df['bandwidth'].rolling(window=window, min_periods=1).mean()
            ax.plot(df.index, rolling_mean, linewidth=2, color='indigo', label=f'{window}-Episode MA')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Bandwidth')
        ax.set_title('Network Bandwidth Utilization')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'training_curves.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[OK] Saved training curves to {save_path}")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, labels=['Normal', 'Jammed'], save_dir="plots"):
    """
    Plot confusion matrix for anomaly detection.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        labels: Class labels
        save_dir: Directory to save plot
    """
    os.makedirs(save_dir, exist_ok=True)
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels,
                cbar_kws={'label': 'Count'})
    plt.title('Anomaly Detection Confusion Matrix', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    
    # Add accuracy metrics
    accuracy = np.trace(cm) / np.sum(cm)
    plt.text(0.5, -0.15, f'Accuracy: {accuracy:.2%}', 
             ha='center', transform=plt.gca().transAxes, fontsize=11)
    
    save_path = os.path.join(save_dir, 'confusion_matrix.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[OK] Saved confusion matrix to {save_path}")
    
    # Print classification report
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=labels))
    plt.close()


def plot_network_heatmap(graph, jammed_nodes=None, node_scores=None, 
                         save_dir="plots", title="Network Topology"):
    """
    Plot network topology as heatmap showing jammed nodes.
    
    Args:
        graph: NetworkX graph
        jammed_nodes: List of jammed node IDs
        node_scores: Dict of node_id -> anomaly_score
        save_dir: Directory to save plot
        title: Plot title
    """
    os.makedirs(save_dir, exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
    
    # Get positions
    pos = nx.get_node_attributes(graph, 'pos')
    if not pos:
        pos = nx.spring_layout(graph, seed=42)
    
    # === Left: Network Topology with Jammed Nodes ===
    ax = ax1
    
    # Determine node colors
    node_colors = []
    for node in graph.nodes():
        if jammed_nodes and node in jammed_nodes:
            node_colors.append('red')  # Jammed
        elif node_scores and node in node_scores and node_scores[node] > 0.5:
            node_colors.append('orange')  # Suspected
        else:
            node_colors.append('lightblue')  # Normal
    
    # Draw network
    nx.draw_networkx_nodes(graph, pos, node_color=node_colors, 
                          node_size=500, alpha=0.9, ax=ax)
    nx.draw_networkx_edges(graph, pos, alpha=0.3, width=1, ax=ax)
    nx.draw_networkx_labels(graph, pos, font_size=8, ax=ax)
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='lightblue', label='Normal Node'),
        Patch(facecolor='orange', label='Suspected Interference'),
        Patch(facecolor='red', label='Confirmed Jammed')
    ]
    ax.legend(handles=legend_elements, loc='upper right')
    ax.set_title(f'{title}\n(Jammed Nodes Highlighted)', fontweight='bold')
    ax.axis('off')
    
    # === Right: Anomaly Score Heatmap ===
    ax = ax2
    
    if node_scores:
        # Create score array
        scores = [node_scores.get(node, 0) for node in graph.nodes()]
        
        # Draw with score-based coloring
        nodes = nx.draw_networkx_nodes(graph, pos, node_color=scores,
                                      node_size=500, cmap='YlOrRd', 
                                      vmin=0, vmax=1, ax=ax)
        nx.draw_networkx_edges(graph, pos, alpha=0.3, width=1, ax=ax)
        nx.draw_networkx_labels(graph, pos, font_size=8, ax=ax)
        
        # Colorbar
        cbar = plt.colorbar(nodes, ax=ax)
        cbar.set_label('Anomaly Score', rotation=270, labelpad=20)
        
        ax.set_title('Node Anomaly Scores\n(Higher = More Likely Jammed)', fontweight='bold')
        ax.axis('off')
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'network_heatmap.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[OK] Saved network heatmap to {save_path}")
    plt.close()


def plot_comparison_bars(baseline_metrics, resilient_metrics, save_dir="plots"):
    """
    Bar chart comparing baseline vs resilient system performance.
    
    Args:
        baseline_metrics: Dict of metric_name -> value for baseline
        resilient_metrics: Dict of metric_name -> value for resilient system
        save_dir: Directory to save plot
    """
    os.makedirs(save_dir, exist_ok=True)
    
    metrics = list(baseline_metrics.keys())
    baseline_vals = [baseline_metrics[m] for m in metrics]
    resilient_vals = [resilient_metrics[m] for m in metrics]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width/2, baseline_vals, width, label='Baseline (No Jamming Defense)',
                   color='lightcoral', alpha=0.8)
    bars2 = ax.bar(x + width/2, resilient_vals, width, label='Resilient (With DT + GraphSAGE)',
                   color='lightgreen', alpha=0.8)
    
    ax.set_xlabel('Metrics', fontsize=12)
    ax.set_ylabel('Value', fontsize=12)
    ax.set_title('Performance Comparison: Baseline vs Resilient System', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'performance_comparison.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[OK] Saved comparison bars to {save_path}")
    plt.close()


def plot_jamming_impact(episodes, rewards, jammer_active_episodes, save_dir="plots"):
    """
    Scatter plot showing reward distribution under normal vs jammed conditions.
    
    Args:
        episodes: List of episode numbers
        rewards: List of rewards per episode
        jammer_active_episodes: List of episode numbers when jammer was active
        save_dir: Directory to save plot
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Separate normal vs jammed
    normal_episodes = [e for e in episodes if e not in jammer_active_episodes]
    jammed_episodes = [e for e in episodes if e in jammer_active_episodes]
    
    normal_rewards = [rewards[i] for i, e in enumerate(episodes) if e not in jammer_active_episodes]
    jammed_rewards = [rewards[i] for i, e in enumerate(episodes) if e in jammer_active_episodes]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # === Left: Scatter Plot ===
    ax = ax1
    ax.scatter(normal_episodes, normal_rewards, alpha=0.5, s=20, 
               color='blue', label='Normal Operation')
    ax.scatter(jammed_episodes, jammed_rewards, alpha=0.5, s=20,
               color='red', label='Under Jamming Attack')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Reward', fontsize=12)
    ax.set_title('Reward Distribution: Normal vs Jammed Episodes', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # === Right: Box Plot Comparison ===
    ax = ax2
    data_to_plot = [normal_rewards, jammed_rewards]
    box = ax.boxplot(data_to_plot, labels=['Normal', 'Jammed'],
                     patch_artist=True)
    
    # Color boxes
    colors = ['lightblue', 'lightcoral']
    for patch, color in zip(box['boxes'], colors):
        patch.set_facecolor(color)
    
    ax.set_ylabel('Reward', fontsize=12)
    ax.set_title('Reward Distribution Comparison', fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add statistics
    normal_mean = np.mean(normal_rewards) if normal_rewards else 0
    jammed_mean = np.mean(jammed_rewards) if jammed_rewards else 0
    ax.text(0.5, 0.95, f'Normal Mean: {normal_mean:.3f}\nJammed Mean: {jammed_mean:.3f}',
            transform=ax.transAxes, va='top', ha='center',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'jamming_impact.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[OK] Saved jamming impact plot to {save_path}")
    plt.close()


def generate_all_plots(training_log_path, graph=None, jammed_nodes=None, 
                       node_scores=None, save_dir="plots"):
    """
    Generate all visualization plots.
    
    Args:
        training_log_path: Path to training CSV
        graph: NetworkX graph (optional)
        jammed_nodes: List of jammed node IDs (optional)
        node_scores: Dict of node anomaly scores (optional)
        save_dir: Directory to save all plots
    """
    print("\n" + "="*60)
    print("GENERATING VISUALIZATION PLOTS")
    print("="*60 + "\n")
    
    # 1. Training curves
    print("1. Generating training curves...")
    plot_training_curves(training_log_path, save_dir)
    
    # 2. Network heatmap (if graph provided)
    if graph is not None:
        print("\n2. Generating network heatmap...")
        plot_network_heatmap(graph, jammed_nodes, node_scores, save_dir)
    
    # 3. Example comparison (you'll need to provide actual metrics)
    print("\n3. Generating performance comparison...")
    baseline = {
        'Avg Reward': 0.45,
        'Success Rate': 0.78,
        'Avg Path Length': 5.2,
        'Throughput': 0.65
    }
    resilient = {
        'Avg Reward': 0.68,
        'Success Rate': 0.92,
        'Avg Path Length': 4.8,
        'Throughput': 0.81
    }
    plot_comparison_bars(baseline, resilient, save_dir)
    
    # 4. Confusion matrix example (generate from actual data)
    print("\n4. Generating confusion matrix...")
    # Mock data - replace with actual detection results
    y_true = np.array([0]*80 + [1]*20)  # 80 normal, 20 jammed
    y_pred_baseline = np.array([0]*85 + [1]*15)  # Some misclassifications
    plot_confusion_matrix(y_true, y_pred_baseline, save_dir=save_dir)
    
    print("\n" + "="*60)
    print(f"[OK] All plots saved to '{save_dir}/' directory")
    print("="*60 + "\n")
