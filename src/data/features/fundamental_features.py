import pandas as pd
import numpy as np

class FundamentalFeatures:
    """
    基本面特征工程
    """
    
    @staticmethod
    def process_daily_basic(df: pd.DataFrame) -> pd.DataFrame:
        """
        处理每日基本面数据
        """
        if df.empty:
            return df
            
        df = df.copy()
        
        # 确保数值类型
        numeric_cols = ['pe', 'pb', 'total_mv', 'turnover_rate']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # 计算估值分位数 (如果有历史数据)
        # 这里仅做简单的特征生成，如倒数
        if 'pe' in df.columns:
            df['ep_ratio'] = 1 / df['pe'].replace(0, np.nan)  # 盈利收益率
        
        return df

    @staticmethod
    def add_valuation_features(price_df: pd.DataFrame, basic_df: pd.DataFrame) -> pd.DataFrame:
        """
        将基本面数据合并到价格数据中
        """
        if price_df.empty or basic_df.empty:
            return price_df
            
        # 确保日期格式一致
        if 'trade_date' in price_df.columns and 'trade_date' in basic_df.columns:
             # 假设都是 YYYYMMDD 字符串或 datetime
             merged_df = pd.merge(price_df, basic_df[['trade_date', 'pe', 'pb', 'total_mv', 'turnover_rate']], 
                                on='trade_date', how='left')
             return merged_df
        
        return price_df
