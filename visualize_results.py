#!/usr/bin/env python3
"""Visualize retrieval results with tables and graphs"""
import json
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np
from pathlib import Path

plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['font.size'] = 10

print("\n" + "=" * 80)
print("PERFORMANCE COMPARISON TABLE")
print("=" * 80)

# Load dense results
with open('experiments/retrieval_results/test_metrics.json') as f:
    dense_data = json.load(f)

# Try to load hybrid
try:
    with open('experiments/hybrid_results/test_metrics.json') as f:
        hybrid_data = json.load(f)
    has_hybrid = True
except:
    has_hybrid = False
    print("⚠️  Hybrid results not available")

# Extract dense metrics
dense_metrics = dense_data['metrics_all_k']
dense_per_k = dense_metrics['per_k']

# Table header
print("\n┌" + "─" * 78 + "┐")
print(f"│ {'Method':<14} │ {'K':<3} │ {'Precision':<11} │ {'Recall':<11} │ {'F1':<11} │ {'Latency':<10} │")
print("├" + "─" * 78 + "┤")

# Dense rows
k_values = [1, 5, 10, 20]
latency = dense_metrics['latency_ms']['mean']

for i, k in enumerate(k_values):
    metrics = dense_per_k[str(k)]
    method = "Dense (FAISS)" if i == 0 else ""
    lat_str = f"{latency:.1f} ms" if i == 0 else ""
    
    print(f"│ {method:<14} │ {k:<3} │ {metrics['precision']:.4f} ({metrics['precision']*100:5.2f}%) │ {metrics['recall']:.4f} ({metrics['recall']*100:5.2f}%) │ {metrics['f1']:.4f} ({metrics['f1']*100:5.2f}%) │ {lat_str:<10} │")

# Hybrid rows
if has_hybrid:
    hybrid_metrics = hybrid_data.get('metrics_all_n', hybrid_data.get('metrics_all_k', {}))
    hybrid_per_k = hybrid_metrics.get('per_n', hybrid_metrics.get('per_k', {}))
    hybrid_latency = hybrid_metrics.get('latency_ms', {}).get('mean', 0)
    
    print("├" + "─" * 78 + "┤")
    
    for i, k in enumerate([5, 10, 15, 20]):
        if str(k) in hybrid_per_k:
            metrics= hybrid_per_k[str(k)]
            method = "Hybrid (D+BM25)" if i == 0 else ""
            lat_str = f"{hybrid_latency:.1f} ms" if i == 0 else ""
            
            print(f"│ {method:<14} │ {k:<3} │ {metrics.get('precision', 0):.4f} ({metrics.get('precision', 0)*100:5.2f}%) │ {metrics.get('recall', 0):.4f} ({metrics.get('recall', 0)*100:5.2f}%) │ {metrics.get('f1', 0):.4f} ({metrics.get('f1', 0)*100:5.2f}%) │ {lat_str:<10} │")

print("└" + "─" * 78 + "┘")

print(f"\nDataset: {dense_metrics['num_queries']:,} test cases")
print(f"Average relevant articles per case: {dense_metrics['avg_labels_per_case']:.1f}")

# Generate graphs
print("\n" + "=" * 80)
print("GENERATING GRAPHS")
print("=" * 80)

output_dir = Path("experiments/visualizations")
output_dir.mkdir(exist_ok=True)

# Graph 1: Dense metrics across K
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Dense Retrieval Performance Analysis', fontsize=16, fontweight='bold')

k_vals = [1, 5, 10, 20]
precisions = [dense_per_k[str(k)]['precision'] for k in k_vals]
recalls = [dense_per_k[str(k)]['recall'] for k in k_vals]
f1s = [dense_per_k[str(k)]['f1'] for k in k_vals]

# Precision@K
axes[0, 0].plot(k_vals, precisions, marker='o', linewidth=2.5, markersize=10, color='steelblue')
axes[0, 0].set_xlabel('K', fontsize=11, fontweight='bold')
axes[0, 0].set_ylabel('Precision', fontsize=11, fontweight='bold')
axes[0, 0].set_title('Precision@K', fontsize=12, fontweight='bold')
axes[0, 0].grid(alpha=0.3)
for k, p in zip(k_vals, precisions):
    axes[0, 0].text(k, p, f'{p:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

# Recall@K
axes[0, 1].plot(k_vals, recalls, marker='s', linewidth=2.5, markersize=10, color='coral')
axes[0, 1].set_xlabel('K', fontsize=11, fontweight='bold')
axes[0, 1].set_ylabel('Recall', fontsize=11, fontweight='bold')
axes[0, 1].set_title('Recall@K', fontsize=12, fontweight='bold')
axes[0, 1].grid(alpha=0.3)
for k, r in zip(k_vals, recalls):
    axes[0, 1].text(k, r, f'{r:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

# F1@K
axes[1, 0].plot(k_vals, f1s, marker='^', linewidth=2.5, markersize=10, color='forestgreen')
axes[1, 0].set_xlabel('K', fontsize=11, fontweight='bold')
axes[1, 0].set_ylabel('F1 Score', fontsize=11, fontweight='bold')
axes[1, 0].set_title('F1@K', fontsize=12, fontweight='bold')
axes[1, 0].grid(alpha=0.3
)
for k, f in zip(k_vals, f1s):
    axes[1, 0].text(k, f, f'{f:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

# All metrics together
x = np.arange(len(k_vals))
width = 0.25
axes[1, 1].bar(x - width, precisions, width, label='Precision', alpha=0.8, color='steelblue')
axes[1, 1].bar(x, recalls, width, label='Recall', alpha=0.8, color='coral')
axes[1, 1].bar(x + width, f1s, width, label='F1', alpha=0.8, color='forestgreen')
axes[1, 1].set_xlabel('K', fontsize=11, fontweight='bold')
axes[1, 1].set_ylabel('Score', fontsize=11, fontweight='bold')
axes[1, 1].set_title('All Metrics Comparison', fontsize=12, fontweight='bold')
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels(['K=1', 'K=5', 'K=10', 'K=20'])
axes[1, 1].legend(fontsize=10)
axes[1, 1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / 'performance_overview.png', dpi=300, bbox_inches='tight')
print(f"✅ Saved: {output_dir}/performance_overview.png")
plt.close()

# Graph 2: Comparison at K=10
if has_hybrid and '10' in hybrid_per_k:
    fig, ax = plt.subplots(figsize=(10, 6))
    
    metrics_names = ['Precision', 'Recall', 'F1']
    dense_vals = [dense_per_k['10']['precision'], dense_per_k['10']['recall'], dense_per_k['10']['f1']]
    hybrid_vals = [hybrid_per_k['10']['precision'], hybrid_per_k['10']['recall'], hybrid_per_k['10']['f1']]
    
    x = np.arange(len(metrics_names))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, dense_vals, width, label='Dense (FAISS)', alpha=0.8, color='steelblue')
    bars2 = ax.bar(x + width/2, hybrid_vals, width, label='Hybrid (FAISS+BM25)', alpha=0.8, color='coral')
    
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Dense vs Hybrid Comparison at K=10', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names, fontsize=11)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'dense_vs_hybrid_k10.png', dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_dir}/dense_vs_hybrid_k10.png")
    plt.close()

print("\n" + "=" * 80)
print("✅ VISUALIZATION COMPLETE")
print("=" * 80)
print(f"\nGraphs saved in: {output_dir}/")
print("\nTo view:")
print(f"  ls -lh {output_dir}/")
print(f"  display {output_dir}/performance_overview.png  # On Linux")
print(f"  open {output_dir}/performance_overview.png     # On Mac")
print()

