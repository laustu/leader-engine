import pandas as pd
import numpy as np
from typing import List, Dict, Optional

class TechnicalFilter:
    """技术面筛选器"""
    
    def __init__(self, config: Dict):
        self.config = config
        self._init_parameters()
    
    def _init_parameters(self):
        """初始化参数"""
        self.min_price = self.config.get('min_price', 5)  # 最低价格
        self.max_price = self.config.get('max_price', 200)  # 最高价格
        self.min_rsi = self.config.get('min_rsi', 30)  # 最低RSI
        self.max_rsi = self.config.get('max_rsi', 70)  # 最高RSI
        self.min_volume_ratio = self.config.get('min_volume_ratio', 0.8)  # 最低成交量比率
        self.require_uptrend = self.config.get('require_uptrend', True)  # 是否需要上升趋势
    
    def filter(self, stock_data: pd.DataFrame) -> pd.DataFrame:
        """技术面筛选"""
        filtered = stock_data.copy()
        
        # 价格筛选
        if 'close' in filtered.columns:
            filtered = filtered[
                (filtered['close'] >= self.min_price) & 
                (filtered['close'] <= self.max_price)
            ]
        
        # RSI筛选
        if 'rsi' in filtered.columns:
            filtered = filtered[
                (filtered['rsi'] >= self.min_rsi) & 
                (filtered['rsi'] <= self.max_rsi)
            ]
        
        # 成交量筛选
        if 'volume_ratio' in filtered.columns:
            filtered = filtered[filtered['volume_ratio'] >= self.min_volume_ratio]
        
        # 趋势筛选
        if self.require_uptrend and 'ma_5' in filtered.columns and 'ma_20' in filtered.columns:
            filtered = filtered[filtered['ma_5'] > filtered['ma_20']]
        
        return filtered
    
    def calculate_technical_score(self, stock_data: pd.DataFrame) -> pd.Series:
        """计算技术面分数"""
        scores = pd.Series(0.0, index=stock_data.index)
        
        # RSI分数（50分最佳）
        if 'rsi' in stock_data.columns:
            rsi = stock_data['rsi']
            rsi_score = 100 - 2 * abs(rsi - 50)  # 距离50越远分数越低
            scores += rsi_score.clip(0, 100) * 0.3
        
        # 成交量比率分数
        if 'volume_ratio' in stock_data.columns:
            vol_ratio = stock_data['volume_ratio']
            # 1-2倍为最佳
            vol_score = np.where(
                (vol_ratio >= 1) & (vol_ratio <= 2), 100,
                np.where(vol_ratio < 1, vol_ratio * 100, 200 / vol_ratio)
            )
            scores += vol_score.clip(0, 100) * 0.2
        
        # 趋势分数
        if 'ma_5' in stock_data.columns and 'ma_20' in stock_data.columns:
            ma_ratio = stock_data['ma_5'] / stock_data['ma_20']
            trend_score = np.where(ma_ratio > 1, 100, ma_ratio * 100)
            scores += trend_score.clip(0, 100) * 0.25
        
        # 突破分数
        if 'is_breakout' in stock_data.columns:
            scores += stock_data['is_breakout'] * 100 * 0.25
        
        return scores
