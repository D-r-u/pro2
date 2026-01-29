"""
Generate all visualization plots for the resilient mesh network system.

Usage:
    python -m integrated_resilient_mesh.generate_plots

Optional arguments:
    --log-path: Path to training log CSV (default: training_results/resilient_training_log.csv)
    --save-dir: Directory to save plots (default: plots/)
"""

import sys
import os
import argparse
import networkx as nx

# Add paths
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "RP15")))

from integrated_resilient_mesh.visualization import generate_all_plots
from environment.util import create_graph


def main():
    parser = argparse.ArgumentParser(description='Generate visualization plots')
    parser.add_argument('--log-path', type=str, 
                       default='training_results/resilient_training_log.csv',
                       help='Path to training log CSV')
    parser.add_argument('--save-dir', type=str, default='plots',
                       help='Directory to save plots')
    parser.add_argument('--with-network', action='store_true',
                       help='Include network topology plots')
    
    args = parser.parse_args()
    
    # Check if training log exists
    if not os.path.exists(args.log_path):
        print(f"❌ Training log not found: {args.log_path}")
        print("Run training first: python -m integrated_resilient_mesh.train_integrated")
        return
    
    # Create graph if network plots requested
    graph = None
    jammed_nodes = None
    node_scores = None
    
    if args.with_network:
        print("Loading network topology...")
        try:
            graph = create_graph(50, 100, "50nodes.brite")
            # Example: mark some nodes as jammed (replace with actual data)
            jammed_nodes = [5, 12, 27, 34]
            # Example: node scores (replace with actual detection results)
            node_scores = {i: 0.1 + (0.8 if i in jammed_nodes else 0) 
                          for i in range(50)}
        except Exception as e:
            print(f"Warning: Could not load network: {e}")
            print("Skipping network plots...")
    
    # Generate all plots
    generate_all_plots(
        training_log_path=args.log_path,
        graph=graph,
        jammed_nodes=jammed_nodes,
        node_scores=node_scores,
        save_dir=args.save_dir
    )
    
    print(f"\n[DONE] Visualization complete! Check '{args.save_dir}/' for all plots.")


if __name__ == "__main__":
    main()
