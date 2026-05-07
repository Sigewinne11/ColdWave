import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

# ========== 1. 配置区 ==========
OUTPUT_DIR = r"D:\Brainstorm\Exogenous-Features-Prediction\Visualization_Of_Original_Data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 4个风场的数据路径与名称
FARM_DATA = {
    '1243': r"D:\Brainstorm\Exogenous-Features-Prediction\1243\Combined_Data_1243.csv",
    '1245': r"D:\Brainstorm\Exogenous-Features-Prediction\1245\Data_1245.csv",
    '1249': r"D:\Brainstorm\Exogenous-Features-Prediction\1249\Data_1249.csv",
    '1259': r"D:\Brainstorm\Exogenous-Features-Prediction\1259\Data_1259.csv"
}

speed_col = 'Speed10'
dir_col = 'Direction10'
SAMPLE_SIZE = 30000

# 分箱参数配置 (严格对齐文献风格)
speed_bins = [0, 1.7, 3.1, 5.3, 6.7, 8.3, 10, np.inf]
speed_labels = ['[0, 1.7)', '[1.7, 3.1)', '[3.1, 5.3)', '[5.3, 6.7)', '[6.7, 8.3)', '[8.3, 10)', '>= 10']
colors = ['#1d2b53', '#253f86', '#1a5bb0', '#1886a5', '#16a682', '#32b85e', '#009e4f']
dir_bins = np.arange(-11.25, 371.25, 22.5)
dir_labels = np.arange(0, 16)

def read_csv_safe(path):
    for enc in ['gbk', 'utf-8', 'gb18030']:
        try:
            return pd.read_csv(path, encoding=enc)
        except:
            continue
    return pd.read_csv(path, encoding='utf-8', errors='replace')

# ========== 2. 初始化画布 (2x2 极坐标) ==========
fig, axes = plt.subplots(2, 2, figsize=(14, 12), subplot_kw={'projection': 'polar'})
axes = axes.flatten()

# 极坐标角度转换为弧度 (16个扇区)
theta = np.linspace(0, 2 * np.pi, 16, endpoint=False)
width = 2 * np.pi / 16

print("Processing Wind Farm data and generating subplots...")

# ========== 3. 循环处理4个风场的数据并绘图 ==========
for idx, (farm_name, path) in enumerate(FARM_DATA.items()):
    print(f"  -> Processing Farm {farm_name}...")
    df_raw = read_csv_safe(path)
    
    # 提取需要的列 -> 剔除空值 -> 限制数据量为30000条
    if speed_col in df_raw.columns and dir_col in df_raw.columns:
        df_plot = df_raw[[speed_col, dir_col]].dropna().head(SAMPLE_SIZE).copy()
    else:
        print(f"     [Error] Required columns missing in {farm_name}. Skipping.")
        continue
        
    # 风向分箱处理 (处理360度正北越界)
    df_plot['dir_binned'] = pd.cut(df_plot[dir_col], bins=dir_bins, labels=dir_labels, right=False)
    df_plot.loc[df_plot[dir_col] >= 348.75, 'dir_binned'] = 0  
    
    # 风速分箱处理
    df_plot['speed_binned'] = pd.cut(df_plot[speed_col], bins=speed_bins, labels=speed_labels, right=False)

    # 构造交叉透视表计算百分比
    total_count = len(df_plot)
    pivot_table = pd.crosstab(df_plot['dir_binned'], df_plot['speed_binned']) / total_count * 100

    # 选取当前子图
    ax = axes[idx]
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    
    # 设置外圈刻度与标签
    ax.set_xticks(np.linspace(0, 2*np.pi, 8, endpoint=False))
    ax.set_xticklabels(['N(0°)', 'NE(45°)', 'E(90°)', 'SE(135°)', 'S(180°)', 'SW(225°)', 'W(270°)', 'NW(315°)'], 
                       fontsize=10, color='#333333')
    
    # 逐层堆叠绘制柱状图
    bottom = np.zeros(16)
    for i, speed_label in enumerate(speed_labels):
        if speed_label in pivot_table.columns:
            radii = pivot_table[speed_label].reindex(range(16), fill_value=0).values
            ax.bar(theta, radii, width=width, bottom=bottom, color=colors[i], 
                   edgecolor='white', linewidth=0.5, label=speed_label, alpha=0.95)
            bottom += radii

    # 动态设定Y轴径向频率刻度
    max_radius = np.ceil(bottom.max() / 2) * 2
    if max_radius < 4: max_radius = 4
    y_ticks = np.arange(2, max_radius + 2, max(2, int(max_radius/4)))
    
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([f"{int(y)}%" for y in y_ticks], color='gray', fontsize=9)
    ax.set_rlabel_position(335) 
    
    # 图形美化
    ax.spines['polar'].set_visible(False)
    ax.grid(True, color='#e0e0e0', linestyle='--', linewidth=0.8)
    ax.set_title(f"Wind Farm {farm_name}", pad=15, fontsize=14, fontweight='bold')

# ========== 4. 提取全局图例并优化排版 ==========
# 从最后一个绘制成功的子图中提取句柄
handles, labels = ax.get_legend_handles_labels()
fig.legend(reversed(handles), reversed(labels), loc='center right', bbox_to_anchor=(1.08, 0.5), 
           title="Wind Speed (m/s)", title_fontsize=13, fontsize=11, frameon=False, labelspacing=1.0)

# 调整子图间距以适应主标题和右侧图例
plt.subplots_adjust(left=0.05, right=0.92, top=0.90, bottom=0.05, wspace=0.3, hspace=0.3)
fig.suptitle('Wind Rose Distributions Across Multiple Wind Farms', fontsize=20, fontweight='bold', y=0.98)

# ========== 5. 导出为高清晰度 SVG 文件 ==========
output_path = os.path.join(OUTPUT_DIR, 'Cross_Domain_Wind_Roses.svg')
plt.savefig(output_path, format='svg', bbox_inches='tight')
plt.close()

print(f"  ✓ Composite SVG successfully saved to: {output_path}")