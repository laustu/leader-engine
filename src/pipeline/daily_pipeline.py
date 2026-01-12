from src.utils.logger import log
from src.utils.data_utils import DataUtils
from src.utils.time_utils import TimeUtils
from src.data.data_fetcher import DataFetcher
from src.data.data_processor import DataProcessor
from src.leader_screening.multi_factor_screener import MultiFactorScreener
from src.trend_prediction.predictor import Predictor
import pandas as pd
import numpy as np

class DailyPipeline:
    def __init__(self, config_path="config/config.yaml"):
        self.config = DataUtils.load_yaml_config(config_path)
        self.data_fetcher = DataFetcher(config_path)
        self.processor = DataProcessor()
        self.screener = MultiFactorScreener(self.config.get('strategy'))
        self.predictor = Predictor(self.config)

    def run(self, date: str = None):
        """执行每日任务"""
        if not date:
            date = TimeUtils.get_current_date_str()
        
        log.info(f"Starting daily pipeline for {date}")
        
        # 1. 获取数据 (示例：获取几只股票)
        # 实际生产中应获取全市场股票列表
        stock_list = ["000001.SZ", "600000.SH", "000002.SZ"] 
        start_date = TimeUtils.shift_date(date, -365) # 获取过去一年的数据用于计算指标
        
        stock_data = {}
        for code in stock_list:
            # 获取日线
            df = self.data_fetcher.fetch_stock_daily(code, start_date, date)
            # 可以在这里获取基本面数据等，传入 processor
            
            if not df.empty:
                # 2. 特征工程 (使用 DataProcessor)
                df = self.processor.process_stock_data(stock_df=df)
                
                if not df.empty:
                    stock_data[code] = df
        
        # 3. 龙头筛选
        log.info("Screening for market leaders...")
        leaders_df = self.screener.screen(stock_data)
        if leaders_df.empty:
            log.warning("No leaders found.")
            return

        log.info(f"Top leaders:\n{leaders_df.head()}")
        
        # 4. 对头部股票进行走势预测
        top_leaders = leaders_df.head(3)['ts_code'].tolist()
        for code in top_leaders:
            df = stock_data[code]
            # 简单构建数据集: 使用过去60天的数据预测下一天
            # 注意：这里仅演示，未进行严格的 Train/Test Split 和归一化
            
            # 假设我们用 Close 预测 Close
            seq_len = 10
            feature_cols = ['close', 'open', 'high', 'low', 'vol']
            data_values = df[feature_cols].values
            
            # 归一化 (简单 MinMax)
            min_val = np.min(data_values, axis=0)
            max_val = np.max(data_values, axis=0)
            data_norm = (data_values - min_val) / (max_val - min_val + 1e-8)
            
            X = []
            if len(data_norm) > seq_len:
                X.append(data_norm[-seq_len:])
                X = np.array(X)
                
                # 预测
                pred_norm = self.predictor.predict(X)
                
                # 反归一化 (只反归一化 close)
                pred_price = pred_norm * (max_val[0] - min_val[0]) + min_val[0]
                
                log.info(f"Prediction for {code}: Next Close Price ~= {pred_price.item():.2f}")
            else:
                log.warning(f"Not enough data for prediction for {code}")

        log.info("Daily pipeline completed.")
