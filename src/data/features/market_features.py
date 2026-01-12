import pandas as pd
import numpy as np

class MarketFeatures:
    """
    市场特征工程 (大盘环境、板块效应等)
    """
    
    @staticmethod
    def add_index_features(stock_df: pd.DataFrame, index_df: pd.DataFrame) -> pd.DataFrame:
        """
        添加大盘指数特征
        """
        if stock_df.empty or index_df.empty:
            return stock_df
            
        stock_df = stock_df.copy()
        index_df = index_df.copy()
        
        # 重命名指数列，避免冲突
        index_features = index_df[['trade_date', 'close', 'pct_chg']].rename(columns={
            'close': 'index_close',
            'pct_chg': 'index_pct_chg'
        })
        
        # 合并
        merged_df = pd.merge(stock_df, index_features, on='trade_date', how='left')
        
        # 计算相对强弱 (RS)
        if 'close' in merged_df.columns and 'index_close' in merged_df.columns:
            # 简单的相对收益：个股涨跌幅 - 指数涨跌幅
            if 'pct_chg' in merged_df.columns and 'index_pct_chg' in merged_df.columns:
                merged_df['rs_daily'] = merged_df['pct_chg'] - merged_df['index_pct_chg']
            
            # 价格比率
            merged_df['price_rel_index'] = merged_df['close'] / merged_df['index_close']
            
        return merged_df
