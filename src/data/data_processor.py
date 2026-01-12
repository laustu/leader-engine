import pandas as pd
from typing import List, Optional
from src.utils.logger import log
from src.data.features.technical_features import TechnicalFeatures
from src.data.features.fundamental_features import FundamentalFeatures
from src.data.features.market_features import MarketFeatures
from src.data.features.sentiment_features import SentimentFeatures

class DataProcessor:
    """
    数据处理器
    负责清洗、合并和特征工程
    """
    def __init__(self):
        pass

    def process_stock_data(self, 
                          stock_df: pd.DataFrame, 
                          daily_basic_df: Optional[pd.DataFrame] = None,
                          index_df: Optional[pd.DataFrame] = None,
                          news_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        处理单只股票的全流程数据
        """
        if stock_df.empty:
            return pd.DataFrame()
            
        df = stock_df.copy()
        
        # 1. 基础清洗
        df = self.clean_data(df)
        
        # 2. 技术特征
        try:
            df = TechnicalFeatures.add_all_features(df)
        except Exception as e:
            log.error(f"Error adding technical features: {e}")
            
        # 3. 基本面特征
        if daily_basic_df is not None and not daily_basic_df.empty:
            try:
                basic_processed = FundamentalFeatures.process_daily_basic(daily_basic_df)
                df = FundamentalFeatures.add_valuation_features(df, basic_processed)
            except Exception as e:
                log.error(f"Error adding fundamental features: {e}")
                
        # 4. 市场特征
        if index_df is not None and not index_df.empty:
            try:
                df = MarketFeatures.add_index_features(df, index_df)
            except Exception as e:
                log.error(f"Error adding market features: {e}")
                
        # 5. 情绪特征
        if news_df is not None and not news_df.empty:
            try:
                df = SentimentFeatures.add_sentiment_features(df, news_df)
            except Exception as e:
                log.error(f"Error adding sentiment features: {e}")
                
        # 6. 处理缺失值 (特征工程后可能会产生 NaN)
        df = df.dropna()
        
        return df

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        数据清洗
        """
        # 确保按日期排序
        if 'trade_date' in df.columns:
            df['trade_date'] = pd.to_datetime(df['trade_date'])
            df = df.sort_values('trade_date').reset_index(drop=True)
            # 转回字符串格式以便统一处理，或者保留 datetime 取决于下游需求
            # 这里暂时保留 datetime 对象方便时间操作，但在输出前可能需要转换
            
        # 去除重复
        df = df.drop_duplicates()
        
        return df
