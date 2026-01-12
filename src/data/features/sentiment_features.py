import pandas as pd
import numpy as np

class SentimentFeatures:
    """
    情绪特征工程
    """
    
    @staticmethod
    def calculate_news_sentiment(news_df: pd.DataFrame) -> float:
        """
        计算新闻情感分数 (简单平均)
        """
        if news_df.empty or 'score' not in news_df.columns:
            return 0.5 # 中性
            
        return news_df['score'].mean()

    @staticmethod
    def add_sentiment_features(price_df: pd.DataFrame, news_df: pd.DataFrame) -> pd.DataFrame:
        """
        将新闻情感并入日线数据 (按日聚合)
        """
        if price_df.empty or news_df.empty:
            return price_df
            
        price_df = price_df.copy()
        
        # 确保日期列存在且格式匹配 (这里假设 news_df 有 datetime 列，需要转为 trade_date)
        if 'datetime' in news_df.columns:
            news_df['trade_date'] = pd.to_datetime(news_df['datetime']).dt.strftime('%Y%m%d')
        
        # 按日聚合情感分数
        daily_sentiment = news_df.groupby('trade_date')['score'].mean().reset_index()
        daily_sentiment = daily_sentiment.rename(columns={'score': 'sentiment_score'})
        
        # 合并
        merged_df = pd.merge(price_df, daily_sentiment, on='trade_date', how='left')
        
        # 缺失填充为 0.5 (中性)
        merged_df['sentiment_score'] = merged_df['sentiment_score'].fillna(0.5)
        
        return merged_df
