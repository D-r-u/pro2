
import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_metrics(results_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    files = {
        'GCN Baseline': 'GCN_Baseline_results.csv',
        'GCN Digital Twin': 'GCN_DT_results.csv',
        'GraphSAGE Baseline': 'GraphSAGE_Baseline_results.csv',
        'GraphSAGE Digital Twin': 'GraphSAGE_DT_results.csv'
    }
    
    data = {}
    for label, filename in files.items():
        path = os.path.join(results_dir, filename)
        if os.path.exists(path):
            data[label] = pd.read_csv(path)
        else:
            print(f"Warning: {path} not found.")

    if not data:
        print("No data found to plot.")
        return

    window_size = 20 # Smoothing window

    # 1. Reward Plot
    plt.figure(figsize=(12, 6))
    for label, df in data.items():
        smoothed_reward = df['reward'].rolling(window=window_size).mean()
        plt.plot(df['episode'], smoothed_reward, label=label)
    
    plt.title(f'Training Reward Comparison (Moving Average {window_size})')
    plt.xlabel('Episode')
    plt.ylabel('Average Reward')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'reward_comparison.png'), dpi=300)
    plt.close()

    # 2. Success Rate Plot
    plt.figure(figsize=(12, 6))
    for label, df in data.items():
        # Cumulative success rate
        # df['success_rate'] = df['success'].expanding().mean()
        # Moving window success rate for better temporal understanding
        success_rate = df['success'].rolling(window=window_size).mean()
        plt.plot(df['episode'], success_rate, label=label)
    
    plt.title(f'Success Rate Comparison (Moving Average {window_size})')
    plt.xlabel('Episode')
    plt.ylabel('Success Rate (Ratio)')
    plt.ylim(0, 1.1)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'success_rate_comparison.png'), dpi=300)
    plt.close()

    print(f"Graphs saved to {output_dir}")

if __name__ == "__main__":
    plot_metrics('comparison_results', 'plots/comparison')
