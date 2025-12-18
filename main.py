import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import jieba
import json
import time
import re
import os
import sys
from datetime import datetime
from openai import OpenAI
from tqdm import tqdm

# ================= 核心配置区域 (请务必修改这里) =================

# 1. DeepSeek API 配置
API_KEY = "sk-b5282b707d7d4243be94c636dca1c49d"  # 替换你的 Key
BASE_URL = "https://api.deepseek.com/v1"

# 2. 数据文件映射配置
# 格式: "你的Excel文件名.xlsx": "该文件代表的品牌或类别"
# 请确保文件名完全正确（包含后缀）
FILES_CONFIG = {
    # 组合A：通用搜索结果
    "A.xlsx": "通用/行业",  
    
    # 组合B：五大品牌定向文件 (文件名换成你实际的)
    "B_tesila.xlsx": "特斯拉",
    "B_biyadi.xlsx": "比亚迪",
    "B_xiaomi.xlsx": "小米",
    "B_lixiang.xlsx": "理想",
    "B_jike.xlsx": "极氪" 
}

# 3. 输出配置
OUTPUT_DIR = "Final_Report_Output"  # 结果输出文件夹
FONT_PATH = "msyh.ttc"              # 词云字体(Windows用msyh.ttc, Mac用PingFang.ttc)

# ===============================================================

class DataNewsAnalyzer:
    def __init__(self):
        self.client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
        if not os.path.exists(OUTPUT_DIR):
            os.makedirs(OUTPUT_DIR)
        self.setup_plotting_style()

    def setup_plotting_style(self):
        """配置图表风格，解决中文乱码"""
        system_name = sys.platform
        if system_name.startswith('win'):
            plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
        elif system_name.startswith('darwin'):
            plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'PingFang SC']
        else:
            plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei']
        plt.rcParams['axes.unicode_minus'] = False
        plt.style.use('ggplot')

    def clean_weibo_date(self, date_val):
        """
        深度清洗微博时间格式
        支持: '2025-12-16 10:38', '12月15日 10:11', '今天 08:00', '10分钟前'
        """
        if pd.isna(date_val): return None
        date_str = str(date_val).strip()
        
        try:
            # 1. 标准日期格式 2025-12-16...
            if re.match(r'^\d{4}-\d{2}-\d{2}', date_str):
                return pd.to_datetime(date_str)
            
            # 2. 微博常见格式 "12月15日 10:11" -> 补全年份
            if "月" in date_str and "日" in date_str:
                # 简单策略：默认补全为当前年份，或者根据采集时间推算
                # 这里假设数据是最近一年的
                current_year = datetime.now().year
                clean_str = date_str.replace("月", "-").replace("日", "")
                # 拼接: 2025-12-15 10:11
                full_date_str = f"{current_year}-{clean_str}"
                return pd.to_datetime(full_date_str, errors='coerce')
                
            return pd.to_datetime(date_str, errors='coerce')
        except:
            return None

    def load_and_merge_data(self):
        """读取所有配置的文件并合并"""
        print(f"[{datetime.now().strftime('%H:%M:%S')}] 开始加载数据...")
        all_dfs = []
        
        for filename, label in FILES_CONFIG.items():
            if not os.path.exists(filename):
                print(f"⚠️ 警告: 找不到文件 {filename}，已跳过。")
                continue
                
            try:
                # 兼容 xlsx 和 csv
                if filename.endswith('.csv'):
                    df = pd.read_csv(filename)
                else:
                    df = pd.read_excel(filename)
                
                # 核心步骤：给数据打上来源标签
                df['source_label'] = label
                
                # 如果是通用文件，品牌列设为'待识别'，如果是品牌文件，直接设为该品牌
                if label == "通用/行业":
                    df['brand'] = "其他/通用" # 后续可以通过内容微调
                else:
                    df['brand'] = label # 强行指定，信任文件名
                
                all_dfs.append(df)
                print(f"✅ 已加载 {filename} ({label}): {len(df)} 条数据")
            except Exception as e:
                print(f"❌ 读取 {filename} 失败: {e}")

        if not all_dfs:
            raise ValueError("没有加载到任何有效数据，请检查路径配置！")

        full_df = pd.concat(all_dfs, ignore_index=True)
        
        # 字段映射（根据你的 demo.xlsx）
        # 你的列名是: 关键词, 页面网址, 博主昵称, 发布时间, ..., 博文内容, ...
        # 我们重命名为标准字段方便处理
        full_df.rename(columns={
            '博文内容': 'content',
            '发布时间': 'publish_time',
            '博主昵称': 'author',
            '点赞数': 'likes',
            '评论数': 'comments',
            '转发数': 'reposts'
        }, inplace=True)

        # 清洗
        original_count = len(full_df)
        full_df.dropna(subset=['content'], inplace=True)
        full_df['publish_time'] = full_df['publish_time'].apply(self.clean_weibo_date)
        
        print(f"数据合并完成。原始: {original_count}条 -> 清洗后: {len(full_df)}条")
        return full_df

    def analyze_with_llm(self, text):
        """调用 DeepSeek 进行单条分析"""
        prompt = f"""
        请分析这条关于新能源汽车的微博评论。
        评论内容："{text}"
        
        务必输出严格的JSON格式（不包含Markdown标记），包含以下字段：
        1. "sentiment": 情感倾向 (选项: 正面, 负面, 中立, 讽刺)
        2. "sentiment_score": 情感打分 (-1.0到1.0)
        3. "topic": 核心话题 (选项: 价格/降价, 续航/电池, 智驾/配置, 售后/服务, 外观/内饰, 品牌/营销)
        4. "user_type": 用户画像 (选项: 老车主, 潜在车主, 吃瓜路人, 意见领袖)
        5. "keywords": 提取1-2个具体痛点或爽点关键词
        """
        try:
            response = self.client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": "你是一个专业的数据分析师，只输出JSON。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                response_format={"type": "json_object"}
            )
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            return None # 失败返回空

    def run_batch_analysis(self, df):
        """批量执行分析"""
        print(f"[{datetime.now().strftime('%H:%M:%S')}] 开始 DeepSeek API 深度分析 (全量模式)...")
        
        results = []
        # 创建进度条
        pbar = tqdm(total=len(df), desc="DeepSeek 分析中")
        
        for idx, row in df.iterrows():
            analysis = self.analyze_with_llm(row['content'])
            
            row_data = row.to_dict()
            if analysis:
                row_data.update(analysis)
            else:
                # 如果API失败，填入默认值防止报错
                row_data.update({
                    "sentiment": "中立", "sentiment_score": 0, 
                    "topic": "其他", "user_type": "未知", "keywords": ""
                })
            
            results.append(row_data)
            pbar.update(1)
            
            # 每500条保存一次备份，防止断电白跑
            if len(results) % 500 == 0:
                pd.DataFrame(results).to_excel(f"{OUTPUT_DIR}/backup_data.xlsx", index=False)
                
        pbar.close()
        return pd.DataFrame(results)

    def generate_visuals(self, df):
        """生成全套 30页 报告所需的图表"""
        print(f"[{datetime.now().strftime('%H:%M:%S')}] 正在生成高清图表...")
        
        # 1. 宏观情感分布 (饼图)
        plt.figure(figsize=(10, 8))
        colors = ['#ff9999','#66b3ff','#99ff99','#ffcc99']
        df['sentiment'].value_counts().plot.pie(autopct='%1.1f%%', colors=colors, startangle=90)
        plt.title('舆论情感倾向总览')
        plt.ylabel('')
        plt.savefig(f"{OUTPUT_DIR}/1_情感分布饼图.png", dpi=300)
        plt.close()

        # 2. 五大品牌情感对比 (堆叠柱状图) - 核心图表
        plt.figure(figsize=(12, 7))
        # 过滤掉"通用/行业"数据，只看有明确品牌的
        brand_df = df[df['brand'] != '其他/通用']
        if not brand_df.empty:
            pivot = pd.crosstab(brand_df['brand'], brand_df['sentiment'], normalize='index')
            pivot.plot(kind='bar', stacked=True, color=['#99ff99','#ff9999','#ffcc99','#66b3ff'], figsize=(12,7))
            plt.title('各大品牌情感构成对比')
            plt.xlabel('品牌')
            plt.ylabel('比例')
            plt.xticks(rotation=0)
            plt.legend(title='情感', bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()
            plt.savefig(f"{OUTPUT_DIR}/2_品牌情感对比图.png", dpi=300)
            plt.close()

        # 3. 话题关注度 (水平柱状图)
        plt.figure(figsize=(12, 8))
        sns.countplot(y='topic', data=df, order=df['topic'].value_counts().index, palette='viridis')
        plt.title('用户核心讨论话题 TOP榜')
        plt.xlabel('讨论量')
        plt.savefig(f"{OUTPUT_DIR}/3_核心话题榜.png", dpi=300)
        plt.close()

        # 4. 情感时间趋势 (折线图)
        if df['publish_time'].notnull().sum() > 0:
            df['date_only'] = df['publish_time'].dt.date
            daily = df.groupby('date_only')['sentiment_score'].mean()
            
            plt.figure(figsize=(14, 6))
            daily.plot(marker='o', linestyle='-', color='#1f77b4', linewidth=2)
            plt.axhline(0, color='r', linestyle='--', alpha=0.5)
            plt.title('舆论情感波动趋势 (按日)')
            plt.ylabel('情感均分 (-1负面 ~ 1正面)')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(f"{OUTPUT_DIR}/4_情感趋势图.png", dpi=300)
            plt.close()

        # 5. 用户互动分析 (散点图)
        plt.figure(figsize=(10, 6))
        # 使用对数坐标处理点赞数的巨大差异
        plt.scatter(df['comments'], df['likes'], alpha=0.5, c=df['sentiment_score'], cmap='coolwarm')
        plt.colorbar(label='情感分数')
        plt.title('互动分析：评论数 vs 点赞数 (颜色代表情感)')
        plt.xlabel('评论数')
        plt.ylabel('点赞数')
        plt.xscale('log')
        plt.yscale('log')
        plt.savefig(f"{OUTPUT_DIR}/5_互动散点图.png", dpi=300)
        plt.close()

        # 6. 词云生成
        text_corpus = " ".join(df['content'].astype(str))
        ignore_words = {"微博", "视频", "链接", "查看", "回复", "图片", "转发", "新能源", "汽车"}
        words = [w for w in jieba.cut(text_corpus) if len(w) > 1 and w not in ignore_words]
        
        try:
            wc = WordCloud(
                width=1600, height=900, 
                background_color='white',
                font_path=FONT_PATH, # 务必保证字体文件存在
                max_words=200
            ).generate(" ".join(words))
            
            plt.figure(figsize=(16, 9))
            plt.imshow(wc, interpolation='bilinear')
            plt.axis('off')
            plt.savefig(f"{OUTPUT_DIR}/6_高频词云.png", dpi=300)
            plt.close()
        except Exception as e:
            print(f"⚠️ 词云生成失败 (通常是字体路径错误): {e}")

    def main(self):
        # 1. 加载
        df_raw = self.load_and_merge_data()
        
        # 2. 分析
        df_analyzed = self.run_batch_analysis(df_raw)
        
        # 3. 存档 (这是你写论文最重要的附录)
        final_path = f"{OUTPUT_DIR}/Final_Analyzed_Data.xlsx"
        df_analyzed.to_excel(final_path, index=False)
        print(f"✅ 最终数据已保存至: {final_path}")
        
        # 4. 绘图
        self.generate_visuals(df_analyzed)
        print("\n🎉 全部任务完成！请查看 Final_Report_Output 文件夹。")

# ================= 运行入口 =================
if __name__ == "__main__":
    analyzer = DataNewsAnalyzer()
    analyzer.main()