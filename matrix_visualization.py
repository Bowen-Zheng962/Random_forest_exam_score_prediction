import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 创建一个随机矩阵
np.random.seed(42)
matrix = np.random.rand(10, 10) * 100  # 生成10x10的随机矩阵，值在0-100之间

# 创建热力图
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 左图：使用seaborn绘制热力图
sns.heatmap(matrix, annot=True, fmt='.1f', cmap='YlOrRd', cbar=True, ax=axes[0])
axes[0].set_title('矩阵热力图', fontsize=14, fontweight='bold')
axes[0].set_xlabel('列')
axes[0].set_ylabel('行')

# 右图：使用imshow绘制矩阵
im = axes[1].imshow(matrix, cmap='viridis', aspect='auto')
axes[1].set_title('矩阵可视化', fontsize=14, fontweight='bold')
axes[1].set_xlabel('列')
axes[1].set_ylabel('行')
axes[1].set_xticks(range(10))
axes[1].set_yticks(range(10))
fig.colorbar(im, ax=axes[1])

plt.tight_layout()
plt.savefig('matrix_visualization.png', dpi=300, bbox_inches='tight')
print("矩阵图已保存到 matrix_visualization.png")
plt.show()

# 打印矩阵基本信息
print(f"\n矩阵大小: {matrix.shape}")
print(f"矩阵最小值: {matrix.min():.2f}")
print(f"矩阵最大值: {matrix.max():.2f}")
print(f"矩阵平均值: {matrix.mean():.2f}")
print(f"\n矩阵内容：\n{matrix}")
