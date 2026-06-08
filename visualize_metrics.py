import matplotlib.pyplot as plt
import numpy as np
import os

def plot_robustness_tradeoff():
    # Data extracted from evaluation runs
    labels = ['Baseline CNN', 'Standard ResNet18', 'Pure Robust ResNet18', 'Mixed Robust ResNet18']
    clean_acc = [76.31, 83.83, 65.30, 74.56]
    fgsm_acc = [6.12, 9.78, 39.22, 36.00]
    pgd_acc = [0.36, 0.02, 32.30, 10.35]

    x = np.arange(len(labels))  # the label locations
    width = 0.25  # the width of the bars

    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plotting the grouped bars
    rects1 = ax.bar(x - width, clean_acc, width, label='Clean Accuracy', color='#2ca02c')
    rects2 = ax.bar(x, fgsm_acc, width, label='FGSM (0.03)', color='#ff7f0e')
    rects3 = ax.bar(x + width, pgd_acc, width, label='PGD (0.03)', color='#d62728')

    # Add text for labels, title and custom x-axis tick labels
    ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title('The Accuracy vs. Robustness Tradeoff in Vision Models', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    # Attach a text label above each bar, displaying its height
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    fig.tight_layout()
    os.makedirs('assets', exist_ok=True)
    plt.savefig('assets/robustness_chart.png', dpi=300)
    print("Bar chart saved to assets/robustness_chart.png")

if __name__ == "__main__":
    plot_robustness_tradeoff()