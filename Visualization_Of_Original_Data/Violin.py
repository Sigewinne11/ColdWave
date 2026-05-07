import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

# ========== 1. 配置区 ==========
OUTPUT_DIR = r"D:\Brainstorm\Exogenous-Features-Prediction\Visualization_Of_Original_Data"
os.makedirs(OUTPUT_DIR, exist_ok=True)
FILE_PATH = r"D:\Brainstorm\Exogenous-Features-Prediction\1245\Data_1245.csv"

# 需要对比的特征列表
TARGET_FEATURES = ['Speed10', 'Temper10', 'Humidity10', 'Pressure', 'Precipitation', 'Power']

# 颜色主题 (正常天气: 温暖的浅绿 ; 寒潮天气: 冰冷的浅蓝)
PALETTE = {'Normal (September)': '#a1d99b', 'Cold Wave (Dec 12-20)': '#9ecae1'}

print("Loading data for Split Violin Plot...")

# 读取数据
def read_csv_safe(path):
    for enc in ['gbk', 'utf-8', 'gb18030']:
        try:
            return pd.read_csv(path, encoding=enc)
        except:
            continue
    return pd.read_csv(path, encoding='utf-8', errors='replace')

df_raw = read_csv_safe(FILE_PATH)

# ========== 2. 数据清洗与对齐 ==========
# 兼容列名映射 (根据之前的经验)
col_mapping = {'Temp2': 'Temper10', 'Humidity2': 'Humidity10', 'Perssure': 'Pressure', 'PrecipitationHour': 'Precipitation'}
df_raw.rename(columns=col_mapping, inplace=True)

# 确保存在时间列并转换为 datetime (请确认你的时间列名为 'Datetime'，如有不同请修改此处)
time_col = 'Datetime' if 'Datetime' in df_raw.columns else df_raw.columns[0] 
df_raw[time_col] = pd.to_datetime(df_raw[time_col])

# 剔除无关空值，保留目标列
df_clean = df_raw[[time_col] + TARGET_FEATURES].dropna().copy()

# ========== 3. 划分对比区段 ==========
print("Splitting data into Normal and Cold Wave periods...")

# 定义正常天气区段 (9月份，取8天以保证样本量与寒潮相当)
mask_normal = (df_clean[time_col] >= '2023-09-10') & (df_clean[time_col] < '2023-09-18')
df_normal = df_clean[mask_normal].copy()
df_normal['Weather_Condition'] = 'Normal (September)'

# 定义寒潮天气区段 (12.12 - 12.20)
mask_cold = (df_clean[time_col] >= '2023-12-15') & (df_clean[time_col] < '2023-12-23')
df_cold = df_clean[mask_cold].copy()
df_cold['Weather_Condition'] = 'Cold Wave (Dec 12-20)'

# 合并数据
df_plot = pd.concat([df_normal, df_cold], axis=0)

# 构造一个 dummy 的 X 轴变量，这是 seaborn 画 Split Violin 的必要条件
df_plot['Feature_Dist'] = '' 

# ========== 4. 绘制 2x3 小提琴图矩阵 ==========
print("Generating Split Violin Plots...")

# 设置全局绘图风格
sns.set_theme(style="whitegrid", rc={"axes.facecolor": "#f8f9fa"})
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

for i, feature in enumerate(TARGET_FEATURES):
    ax = axes[i]
    
    # 画分裂小提琴图 (split=True 是核心)
    sns.violinplot(
        data=df_plot, 
        x='Feature_Dist', 
        y=feature, 
        hue='Weather_Condition',
        split=True,          # 开启左右拼接
        inner="quartile",    # 内部显示四分位数虚线
        palette=PALETTE, 
        linewidth=1.2,
        ax=ax
    )
    
    # 图表美化
    ax.set_title(f'{feature} Distribution', fontsize=14, fontweight='bold', pad=10)
    ax.set_xlabel('')
    ax.set_ylabel('Value', fontsize=11)
    ax.tick_params(axis='y', labelsize=10)
    
    # 移除每个子图的默认图例，后续统一放置
    if ax.get_legend() is not None:
        ax.get_legend().remove()
        
    # 去除多余边框
    sns.despine(ax=ax, left=True)

# ========== 5. 提取全局图例并导出 ==========
# 从最后一个子图提取图例句柄
handles, labels = axes[-1].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.05), 
           ncol=2, fontsize=13, title="Weather Scenario", title_fontsize=14, frameon=False)

plt.tight_layout()
plt.subplots_adjust(top=0.90) # 给顶部图例留出空间

output_path = os.path.join(OUTPUT_DIR, '02_Cold_Wave_Split_Violin.svg')
plt.savefig(output_path, format='svg', bbox_inches='tight')
plt.close()

print(f"  ✓ Split Violin SVG successfully saved to: {output_path}")