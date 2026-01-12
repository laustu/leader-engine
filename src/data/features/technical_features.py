import pandas as pd
import numpy as np

class TechnicalFeatures:
    """
    技术指标特征工程封装
    手动实现常见指标，避免依赖复杂库
    """
    
    @staticmethod
    def add_all_features(df: pd.DataFrame) -> pd.DataFrame:
        """添加常用技术指标"""
        df = df.copy()
        # 确保数据按日期排序
        if 'trade_date' in df.columns:
            df['date_parsed'] = pd.to_datetime(df['trade_date'])
            df = df.sort_values('date_parsed')
        
        close = df['close']
        
        # 1. 趋势指标
        # MA
        df['MA5'] = close.rolling(window=5).mean()
        df['MA20'] = close.rolling(window=20).mean()
        df['MA60'] = close.rolling(window=60).mean()
        
        # MACD
        exp1 = close.ewm(span=12, adjust=False).mean()
        exp2 = close.ewm(span=26, adjust=False).mean()
        macd = exp1 - exp2
        signal = macd.ewm(span=9, adjust=False).mean()
        df['MACD'] = macd
        df['MACD_signal'] = signal
        df['MACD_hist'] = macd - signal

        # 2. 动量指标
        # RSI
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI_14'] = 100 - (100 / (1 + rs))
        
        # 3. 波动率指标
        # Bollinger Bands
        std20 = close.rolling(window=20).std()
        df['BBL_20_2.0'] = df['MA20'] - 2 * std20
        df['BBM_20_2.0'] = df['MA20']
        df['BBU_20_2.0'] = df['MA20'] + 2 * std20
            
        # 4. 成交量指标
        # OBV (简单实现)
        if 'vol' in df.columns:
            df['OBV'] = (np.sign(df['close'].diff()) * df['vol']).fillna(0).cumsum()
        
        return df

    @staticmethod
    def get_momentum_features(df: pd.DataFrame, window: int = 20) -> pd.Series:
        """计算动量 (N日收益率)"""
        return df['close'].pct_change(periods=window)
