import pandas as pd
import numpy as np
from typing import List

class FeatureEngineer:
    """
    高级特征工程模块
    为机器学习模型生成高维技术特征
    """
    
    @staticmethod
    def generate_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        生成全量特征
        """
        if df.empty:
            return df
        
        df = df.copy()
        
        # 1. 基础收益率特征 (ROC)
        for window in [1, 3, 5, 10, 20, 60]:
            df[f'roc_{window}'] = df['close'].pct_change(window)
            
        # 2. 均线乖离率 (Bias)
        # 反映价格偏离均线的程度
        for window in [5, 10, 20, 60]:
            ma = df['close'].rolling(window).mean()
            df[f'bias_{window}'] = (df['close'] - ma) / ma
            
        # 3. 波动率特征
        # 历史波动率 (Historical Volatility)
        df['log_ret'] = np.log(df['close'] / df['close'].shift(1))
        for window in [20, 60]:
            df[f'volatility_{window}'] = df['log_ret'].rolling(window).std() * np.sqrt(252)
            
        # 4. 相对强弱指标 (RSI) 及其趋势
        # 使用简单的 RSI 计算，也可以调用 talib
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        df['rsi_14'] = 100 - (100 / (1 + rs))
        # RSI 的变动率 (RSI Momentum)
        df['rsi_slope'] = df['rsi_14'].diff(3)
        
        # 5. MACD 特征
        exp1 = df['close'].ewm(span=12, adjust=False).mean()
        exp2 = df['close'].ewm(span=26, adjust=False).mean()
        macd = exp1 - exp2
        signal = macd.ewm(span=9, adjust=False).mean()
        hist = macd - signal
        # 标准化 MACD (除以价格，使其具有跨股票可比性)
        df['macd_norm'] = macd / df['close']
        df['macd_hist_norm'] = hist / df['close']
        
        # 6. 成交量特征
        # 量比 (Volume Ratio): 今日量 / 过去5日均量
        vol_ma5 = df['vol'].rolling(5).mean()
        df['vol_ratio'] = df['vol'] / vol_ma5
        # 资金流向代理 (Close * Vol * sign(Change))
        df['money_flow'] = df['close'] * df['vol'] * np.sign(df['close'].diff())
        df['obv_proxy'] = df['money_flow'].cumsum()
        
        # 7. 价格位置特征
        # 当前价格在过去 N 天 Range 中的位置 (Stochastic Oscillator 概念)
        for window in [20, 60, 250]:
            low_n = df['low'].rolling(window).min()
            high_n = df['high'].rolling(window).max()
            df[f'position_{window}'] = (df['close'] - low_n) / (high_n - low_n + 1e-8)
            
        # 8. 滞后特征 (Lag Features) - 仅对关键指标做滞后
        # 这是一个时序预测问题，通常需要过去的信息
        cols_to_lag = ['roc_1', 'vol_ratio', 'rsi_14']
        for col in cols_to_lag:
            for lag in [1, 2, 3]:
                df[f'{col}_lag_{lag}'] = df[col].shift(lag)
                
        # 清理中间变量和 NaN
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        
        return df

    @staticmethod
    def get_feature_columns(df: pd.DataFrame) -> List[str]:
        """获取特征列名 (排除基础行情列)"""
        exclude_cols = ['ts_code', 'trade_date', 'open', 'high', 'low', 'close', 'pre_close', 
                        'change', 'pct_chg', 'vol', 'amount', 'date_parsed', 'log_ret']
        return [c for c in df.columns if c not in exclude_cols]
