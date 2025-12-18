import pandas as pd
import json
import os
import re
import sys
import time
from datetime import datetime
from openai import OpenAI
from tqdm import tqdm

# ================= 配置区域 =================
API_KEY = "sk-b5282b707d7d4243be94c636dca1c49d" # 替换你的Key
BASE_URL = "https://api.deepseek.com/v1"

# 文件清单配置 (文件名 : 对应的品牌/标签)
# 确保文件名和你文件夹里的完全一致
FILE_MAP = [
    {"file": "A.xlsx", "label": "通用/行业"},
    {"file": "B_tesila.xlsx", "label": "特斯拉"},
    {"file": "B_biyadi.xlsx", "label": "比亚迪"},
    {"file": "B_xiaomi.xlsx", "label": "小米"},
    {"file": "B_lixiang.xlsx", "label": "理想"},
    {"file": "B_jike.xlsx", "label": "极氪"}
]

OUTPUT_DIR = "processed_data" # 结果保存路径
# ===========================================

class SingleFileAnalyzer:
    def __init__(self, file_config):
        self.client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
        self.file_path = file_config['file']
        self.brand_label = file_config['label']
        
        if not os.path.exists(OUTPUT_DIR):
            os.makedirs(OUTPUT_DIR)

    def clean_weibo_date(self, date_val):
        """清洗时间"""
        if pd.isna(date_val): return None
        date_str = str(date_val).strip()
        try:
            if re.match(r'^\d{4}-\d{2}-\d{2}', date_str):
                return pd.to_datetime(date_str)
            if "月" in date_str and "日" in date_str:
                current_year = datetime.now().year
                clean_str = date_str.replace("月", "-").replace("日", "")
                full_date_str = f"{current_year}-{clean_str}"
                return pd.to_datetime(full_date_str, errors='coerce')
            return pd.to_datetime(date_str, errors='coerce')
        except:
            return None

    def analyze_row(self, text):
        """API 调用"""
        prompt = f"""
        分析微博评论："{text}"
        输出JSON（无Markdown）：
        1. "sentiment": 情感倾向 (选项: 正面, 负面, 中立, 讽刺)
        2. "sentiment_score": 情感打分 (-1.0到1.0)
        3. "topic": 核心话题 (选项: 价格/降价, 续航/电池, 智驾/配置, 售后/服务, 外观/内饰, 品牌/营销)
        4. "user_type": 用户画像 (选项: 老车主, 潜在车主, 吃瓜路人, 意见领袖)
        5. "keywords": 提取1-2个痛点或爽点关键词
        """
        try:
            response = self.client.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "system", "content": "输出纯JSON"},
                          {"role": "user", "content": prompt}],
                temperature=0.1,
                response_format={"type": "json_object"},
                timeout=30 # 设置超时防止卡死
            )
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            # print(f"API Error: {e}") 
            return None

    def run(self):
        print(f"🚀 开始处理: {self.file_path} (品牌: {self.brand_label})")
        
        # 1. 读取
        try:
            if self.file_path.endswith('.csv'):
                df = pd.read_csv(self.file_path)
            else:
                df = pd.read_excel(self.file_path)
        except FileNotFoundError:
            print(f"❌ 错误: 找不到文件 {self.file_path}")
            return

        # 2. 预处理
        # 统一列名 (根据你的Demo)
        col_map = {'博文内容': 'content', '发布时间': 'publish_time', '博主昵称': 'author', 
                   '点赞数': 'likes', '评论数': 'comments', '转发数': 'reposts'}
        df.rename(columns=col_map, inplace=True)
        
        if 'content' not in df.columns:
            print("❌ 错误: 数据中找不到 '博文内容' 列，请检查表头。")
            return

        df.dropna(subset=['content'], inplace=True)
        df['publish_time'] = df['publish_time'].apply(self.clean_weibo_date)
        df['brand'] = self.brand_label # 这一步很关键！打上标签
        
        # 3. 循环分析 (带断点续传逻辑)
        # 检查是否已经有处理了一半的文件
        save_path = os.path.join(OUTPUT_DIR, f"processed_{self.file_path}.xlsx") # 防止后缀重复，稍微丑点但安全
        if save_path.endswith(".xlsx.xlsx"): save_path = save_path.replace(".xlsx.xlsx", ".xlsx")

        start_idx = 0
        results = []
        
        # 如果目标文件已存在，尝试读取已处理的数据
        if os.path.exists(save_path):
            try:
                existing_df = pd.read_excel(save_path)
                start_idx = len(existing_df)
                results = existing_df.to_dict('records')
                print(f"🔄 检测到进度存档，从第 {start_idx} 条继续...")
            except:
                pass

        total = len(df)
        print(f"📊 总数据量: {total} 条，剩余: {total - start_idx} 条")

        # 进度条
        pbar = tqdm(total=total, initial=start_idx)
        
        # 遍历数据 (从断点开始)
        for idx in range(start_idx, total):
            row = df.iloc[idx]
            analysis = self.analyze_row(row['content'])
            
            row_data = row.to_dict()
            if analysis:
                row_data.update(analysis)
            else:
                row_data.update({"sentiment": "中立", "sentiment_score": 0, "topic": "其他"})
            
            results.append(row_data)
            pbar.update(1)

            # 每 100 条保存一次 (高频保存，防止崩溃)
            if len(results) % 100 == 0:
                pd.DataFrame(results).to_excel(save_path, index=False)
        
        # 最后保存一次
        pd.DataFrame(results).to_excel(save_path, index=False)
        pbar.close()
        print(f"✅ 完成！结果已保存在: {save_path}")

if __name__ == "__main__":
    print("=== DeepSeek 并行分析启动器 ===")
    print("请选择当前窗口要处理的文件编号：")
    for i, item in enumerate(FILE_MAP):
        print(f"[{i+1}] {item['file']} ({item['label']})")
    
    try:
        choice = int(input("\n请输入编号 (1-6): ")) - 1
        if 0 <= choice < len(FILE_MAP):
            analyzer = SingleFileAnalyzer(FILE_MAP[choice])
            analyzer.run()
        else:
            print("输入无效")
    except ValueError:
        print("请输入数字")
    
    input("\n按回车键退出...")