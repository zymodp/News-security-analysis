import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import jieba
import os
import glob
import sys

# ================= 配置区域 =================
INPUT_DIR = "processed_data"  # step1 生成的文件目录
OUTPUT_DIR = "Final_Charts"   # 图片输出目录
FONT_PATH = "msyh.ttc"        # 字体
# ===========================================

def setup_plotting():
    """解决中文乱码"""
    system_name = sys.platform
    if system_name.startswith('win'):
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    elif system_name.startswith('darwin'):
        plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
    plt.style.use('ggplot')
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

def generate_charts():
    setup_plotting()
    print("正在合并所有分析结果...")
    
    # 1. 自动搜索 processed_data 下所有的 Excel
    files = glob.glob(os.path.join(INPUT_DIR, "*.xlsx"))
    if not files:
        print("❌ 错误: processed_data 文件夹是空的！请先运行 step1。")
        return

    dfs = []
    for f in files:
        try:
            d = pd.read_excel(f)
            dfs.append(d)
            print(f"已加载: {os.path.basename(f)} - {len(d)} 条")
        except:
            pass
            
    df = pd.concat(dfs, ignore_index=True)
    print(f"✅ 合并完成，共 {len(df)} 条数据。正在绘图...")
    
    # 保存一份总表
    df.to_excel(os.path.join(OUTPUT_DIR, "All_Data_Merged.xlsx"), index=False)

    # --- 开始绘图 ---

    # 图1：情感分布
    plt.figure(figsize=(10, 8))
    colors = ['#ff9999','#66b3ff','#99ff99','#ffcc99']
    if 'sentiment' in df.columns:
        df['sentiment'].value_counts().plot.pie(autopct='%1.1f%%', colors=colors, startangle=90)
        plt.title('舆论情感倾向总览')
        plt.ylabel('')
        plt.savefig(os.path.join(OUTPUT_DIR, "1_情感分布.png"), dpi=300)
        plt.close()

    # 图2：品牌情感对比 (排除通用)
    plt.figure(figsize=(12, 7))
    brand_df = df[~df['brand'].astype(str).str.contains("通用")]
    if not brand_df.empty and 'brand' in brand_df.columns:
        pivot = pd.crosstab(brand_df['brand'], brand_df['sentiment'], normalize='index')
        pivot.plot(kind='bar', stacked=True, color=['#99ff99','#ff9999','#ffcc99','#66b3ff'], figsize=(12,7))
        plt.title('品牌情感构成对比')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "2_品牌对比.png"), dpi=300)
        plt.close()

    # 图3：话题榜
    if 'topic' in df.columns:
        plt.figure(figsize=(12, 8))
        sns.countplot(y='topic', data=df, order=df['topic'].value_counts().index, palette='viridis')
        plt.title('热门话题分布')
        plt.savefig(os.path.join(OUTPUT_DIR, "3_话题榜.png"), dpi=300)
        plt.close()

    # 图4：词云
    print("正在生成词云（可能较慢）...")
    text = " ".join(df['content'].astype(str))
    stop_words = {"微博", "视频", "链接", "查看", "回复", "图片", "转发", "新能源", "汽车", "车型"}
    words = [w for w in jieba.cut(text) if len(w) > 1 and w not in stop_words]
    
    try:
        wc = WordCloud(width=1600, height=900, background_color='white', 
                       font_path=FONT_PATH, max_words=200).generate(" ".join(words))
        plt.figure(figsize=(16, 9))
        plt.imshow(wc)
        plt.axis('off')
        plt.savefig(os.path.join(OUTPUT_DIR, "4_词云.png"), dpi=300)
        plt.close()
    except Exception as e:
        print(f"词云生成失败: {e}")

    print(f"🎉 全部完成！图表已保存在 {OUTPUT_DIR} 文件夹。")

if __name__ == "__main__":
    generate_charts()