import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

out_dir = Path("outputs")
out_dir.mkdir(parents=True, exist_ok=True)

# 1. Overall Test mAP Comparison Chart
metrics = ['mAP@50', 'mAP(0.50:0.95)', 'mAP@75', 'Hat AP(50:95)', 'Person AP(50:95)']
rcnn_scores = [91.79, 58.66, 62.15, 70.26, 47.06]
yolo_scores = [91.29, 58.11, 60.37, 69.60, 46.62]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 5.5))
rects1 = ax.bar(x - width/2, rcnn_scores, width, label='Faster R-CNN (ResNet-50 FPN)', color='#2563EB', edgecolor='black', linewidth=0.8)
rects2 = ax.bar(x + width/2, yolo_scores, width, label='YOLOv8 Nano (yolov8n.pt)', color='#F97316', edgecolor='black', linewidth=0.8)

ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
ax.set_title('Test Set Evaluation: Faster R-CNN vs. YOLOv8 Nano (1,517 Test Images)', fontsize=14, fontweight='bold', pad=12)
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=11, fontweight='bold')
ax.set_ylim(0, 105)
ax.legend(fontsize=11, loc='upper right')
ax.grid(axis='y', linestyle='--', alpha=0.5)

# Value labels on bars
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.2f}%',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9.5, fontweight='bold')

autolabel(rects1)
autolabel(rects2)

plt.tight_layout()
chart_path1 = out_dir / "comparison_map_chart.png"
plt.savefig(chart_path1, dpi=200)
plt.close()
print("Saved:", chart_path1)

# 2. Efficiency Trade-Off Chart (Speed & Size)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))

models = ['Faster R-CNN', 'YOLOv8 Nano']
colors = ['#2563EB', '#F97316']

# Inference Throughput (FPS)
fps = [25.0, 122.0]
bars1 = ax1.bar(models, fps, color=colors, edgecolor='black', width=0.45)
ax1.set_ylabel('Frames Per Second (FPS)', fontsize=11, fontweight='bold')
ax1.set_title('Inference Speed (Higher is Better)', fontsize=12, fontweight='bold')
ax1.grid(axis='y', linestyle='--', alpha=0.5)
ax1.set_ylim(0, 145)
for b in bars1:
    h = b.get_height()
    ax1.annotate(f'{h:.0f} FPS', xy=(b.get_x() + b.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points", ha='center', fontsize=11, fontweight='bold')

# Model Disk Footprint (MB)
sizes = [165.8, 6.5]
bars2 = ax2.bar(models, sizes, color=colors, edgecolor='black', width=0.45)
ax2.set_ylabel('Model File Size (MB)', fontsize=11, fontweight='bold')
ax2.set_title('Disk Footprint (Lower is Better)', fontsize=12, fontweight='bold')
ax2.grid(axis='y', linestyle='--', alpha=0.5)
ax2.set_ylim(0, 190)
for b in bars2:
    h = b.get_height()
    ax2.annotate(f'{h:.1f} MB', xy=(b.get_x() + b.get_width() / 2, h),
                 xytext=(0, 4), textcoords="offset points", ha='center', fontsize=11, fontweight='bold')

plt.tight_layout()
chart_path2 = out_dir / "comparison_efficiency_chart.png"
plt.savefig(chart_path2, dpi=200)
plt.close()
print("Saved:", chart_path2)

