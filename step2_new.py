import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import jieba
import os
import glob
import sys
from matplotlib.patches import Circle, RegularPolygon
from matplotlib.path import Path
from matplotlib.projections.polar import PolarAxes
from matplotlib.projections import register_projection
from matplotlib.spines import Spine
from matplotlib.transforms import Affine2D

# ================= 配置区域 =================
INPUT_DIR = "processed_data"  # step1 生成的文件目录
OUTPUT_DIR = "Final_Charts_Advanced"   # 图片输出目录 (换了个名字，方便你区分)
FONT_PATH = "msyh.ttc"        # 字体 (Mac用户请改为 /System/Library/Fonts/PingFang.ttc)
# ===========================================

def setup_plotting():
    """配置专业级绘图风格"""
    system_name = sys.platform
    # 字体设置
    if system_name.startswith('win'):
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    elif system_name.startswith('darwin'):
        plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']
    else:
        plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei']
    
    plt.rcParams['axes.unicode_minus'] = False
    
    # 启用 Seaborn 高级风格
    sns.set_theme(style="whitegrid", font=plt.rcParams['font.sans-serif'][0])
    # 设置一套高级配色 (莫兰迪色系)
    sns.set_palette(sns.color_palette(["#5D6D7E", "#58D68D", "#F5B041", "#EC7063", "#AF7AC5", "#5DADE2"]))

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

def radar_factory(num_vars, frame='circle'):
    """创建雷达图所需的投影 (Matplotlib官方黑魔法)"""
    theta = np.linspace(0, 2*np.pi, num_vars, endpoint=False)
    
    class RadarAxes(PolarAxes):
        name = 'radar'
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.set_theta_zero_location('N')

        def fill(self, *args, closed=True, **kwargs):
            return super().fill(closed=closed, *args, **kwargs)

        def plot(self, *args, **kwargs):
            lines = super().plot(*args, **kwargs)
            for line in lines:
                self._close_line(line)

        def _close_line(self, line):
            x, y = line.get_data()
            if x[0] != x[-1]:
                x = np.append(x, x[0])
                y = np.append(y, y[0])
                line.set_data(x, y)

        def set_varlabels(self, labels):
            self.set_thetagrids(np.degrees(theta), labels)

        def _gen_axes_patch(self):
            return Circle((0.5, 0.5), 0.5)

    register_projection(RadarAxes)
    return theta

def plot_radar_chart(df):
    """图1：五大品牌能力雷达图 (情感/互动/声量/话题广度/正评率)"""
    print("正在绘制雷达图...")
    # 准备数据：按品牌聚合
    brands = df[~df['brand'].str.contains("通用")]['brand'].unique()
    if len(brands) == 0: return

    # 计算五个维度的指标
    radar_data = []
    for brand in brands:
        sub = df[df['brand'] == brand]
        if len(sub) < 5: continue
        
        # 1. 情感均分 (归一化到 0-1)
        sent_score = (sub['sentiment_score'].mean() + 1) / 2
        # 2. 互动热度 (取对数后归一化，简单模拟)
        interact = np.log1p(sub['comments'].mean() + sub['likes'].mean()) / 5 
        interact = min(interact, 1.0)
        # 3. 正评占比
        pos_ratio = len(sub[sub['sentiment']=='正面']) / len(sub)
        # 4. 话题丰富度 (话题种类的熵，这里简单用覆盖率模拟)
        topic_cover = sub['topic'].nunique() / df['topic'].nunique()
        # 5. 抗压能力 (负面评论的点赞数越低，抗压越好。反之这里用 1-负面热度)
        neg_hot = sub[sub['sentiment']=='负面']['likes'].mean()
        pressure_score = 1.0 / (np.log1p(neg_hot) + 1) if not pd.isna(neg_hot) else 0.5
        
        radar_data.append([sent_score, interact, pos_ratio, topic_cover, pressure_score])

    if not radar_data: return

    # 绘图
    labels = ['情感均分', '互动热度', '正评占比', '话题覆盖', '抗压指数']
    theta = radar_factory(len(labels))
    
    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(projection='radar'))
    colors = sns.color_palette("Set2", len(brands))
    
    for d, color, brand in zip(radar_data, colors, brands):
        ax.plot(theta, d, color=color, label=brand, linewidth=2)
        ax.fill(theta, d, facecolor=color, alpha=0.2)
        
    ax.set_varlabels(labels)
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    plt.title('各品牌舆论表现雷达图', y=1.08, fontsize=16)
    plt.savefig(os.path.join(OUTPUT_DIR, "1_品牌雷达图.png"), dpi=300, bbox_inches='tight')
    plt.close()

def plot_violin(df):
    """图2：情感分布小提琴图"""
    print("正在绘制小提琴图...")
    plt.figure(figsize=(12, 6))
    # 过滤掉通用数据
    plot_df = df[~df['brand'].str.contains("通用")]
    
    sns.violinplot(x="brand", y="sentiment_score", data=plot_df, 
                   palette="muted", inner="quartile", linewidth=1.5)
    
    plt.axhline(0, color='gray', linestyle='--', alpha=0.5)
    plt.title('各品牌情感分布密度 (小提琴图)', fontsize=14)
    plt.ylabel('情感得分 (-1到1)')
    plt.xlabel('')
    plt.savefig(os.path.join(OUTPUT_DIR, "2_情感分布小提琴图.png"), dpi=300)
    plt.close()

def plot_heatmap(df):
    """图3：品牌-话题 热力图"""
    print("正在绘制热力图...")
    # 计算每个品牌在每个话题下的提及次数
    pivot = pd.crosstab(df['brand'], df['topic'])
    # 归一化：看每个品牌内部的话题侧重（行归一化）
    pivot_norm = pivot.div(pivot.sum(axis=1), axis=0)
    
    plt.figure(figsize=(12, 8))
    sns.heatmap(pivot_norm, annot=True, fmt=".1%", cmap="YlGnBu", cbar_kws={'label': '话题占比'})
    plt.title('品牌话题关注度热力图', fontsize=14)
    plt.savefig(os.path.join(OUTPUT_DIR, "3_话题热力图.png"), dpi=300)
    plt.close()

def plot_multi_line(df):
    """图4：多品牌情感时间走势"""
    print("正在绘制时序图...")
    if df['publish_time'].isnull().all(): return

    df['date'] = df['publish_time'].dt.date
    # 按天、按品牌计算均值
    daily = df.groupby(['date', 'brand'])['sentiment_score'].mean().reset_index()
    # 过滤掉数据太少的点
    daily = daily[daily['brand'] != '其他/通用']
    
    plt.figure(figsize=(14, 7))
    sns.lineplot(x='date', y='sentiment_score', hue='brand', data=daily, 
                 marker='o', markersize=4, linewidth=2, palette="tab10")
    
    plt.axhline(0, color='black', linestyle='--', alpha=0.3)
    plt.title('品牌情感波动趋势竞速图', fontsize=14)
    plt.ylabel('情感均分')
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "4_时序趋势图.png"), dpi=300)
    plt.close()

def plot_bubble(df):
    """图5：话题气泡图 (X:声量, Y:情感, Size:互动)"""
    print("正在绘制气泡图...")
    # 按话题聚合
    topic_stats = df.groupby('topic').agg({
        'sentiment_score': 'mean',
        'content': 'count', # 声量
        'comments': 'mean'  # 平均互动
    }).reset_index()
    
    plt.figure(figsize=(12, 7))
    # 气泡大小
    sizes = topic_stats['comments'] * 20 
    
    sns.scatterplot(data=topic_stats, x='content', y='sentiment_score', 
                    size='comments', sizes=(100, 1000), hue='topic', alpha=0.7, palette='deep')
    
    # 标注文字
    for i, row in topic_stats.iterrows():
        plt.text(row['content']+0.5, row['sentiment_score'], row['topic'], fontsize=10)
        
    plt.title('话题象限分析 (气泡大小=平均评论数)', fontsize=14)
    plt.xlabel('讨论声量 (条数)')
    plt.ylabel('平均情感倾向')
    plt.axhline(0, linestyle='--', color='gray', alpha=0.3)
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', title="互动热度")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "5_话题气泡图.png"), dpi=300)
    plt.close()

def plot_advanced_wordcloud(df):
    """图6：分品牌词云 (拼图)"""
    print("正在绘制对比词云...")
    brands = df['brand'].unique()[:4] # 取前4个主要品牌
    if len(brands) < 2: return

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()
    
    stop_words = {"微博", "视频", "链接", "查看", "回复", "图片", "转发", "新能源", "汽车", "车型", "但是", "还是"}
    
    for i, brand in enumerate(brands):
        if i >= 4: break
        text = " ".join(df[df['brand']==brand]['content'].astype(str))
        words = [w for w in jieba.cut(text) if len(w) > 1 and w not in stop_words]
        
        if not words: continue
        
        wc = WordCloud(width=800, height=500, background_color='white', font_path=FONT_PATH, 
                       colormap='viridis', max_words=100).generate(" ".join(words))
        
        axes[i].imshow(wc)
        axes[i].set_title(f"{brand} 核心词云", fontsize=14)
        axes[i].axis('off')
        
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "6_品牌对比词云.png"), dpi=300)
    plt.close()

def generate_charts_advanced():
    setup_plotting()
    print("正在合并分析结果...")
    
    files = glob.glob(os.path.join(INPUT_DIR, "*.xlsx"))
    if not files:
        print("❌ 错误: processed_data 文件夹是空的！")
        return

    dfs = []
    for f in files:
        try:
            d = pd.read_excel(f)
            # 确保时间列格式正确
            if 'publish_time' in d.columns:
                d['publish_time'] = pd.to_datetime(d['publish_time'])
            dfs.append(d)
        except: pass
            
    df = pd.concat(dfs, ignore_index=True)
    print(f"✅ 数据加载完成，共 {len(df)} 条。开始生成高级图表...")

    # 执行绘图函数
    try: plot_radar_chart(df)
    except Exception as e: print(f"雷达图失败: {e}")
    
    try: plot_violin(df)
    except Exception as e: print(f"小提琴图失败: {e}")
    
    try: plot_heatmap(df)
    except Exception as e: print(f"热力图失败: {e}")
    
    try: plot_multi_line(df)
    except Exception as e: print(f"趋势图失败: {e}")
    
    try: plot_bubble(df)
    except Exception as e: print(f"气泡图失败: {e}")
    
    try: plot_advanced_wordcloud(df)
    except Exception as e: print(f"词云失败: {e}")

    print(f"🎉 高级图表生成完毕！请查看 {OUTPUT_DIR} 文件夹。")

if __name__ == "__main__":
    generate_charts_advanced()