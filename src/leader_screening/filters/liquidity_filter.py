import pandas as pd
import numpy as np
from typing import List, Dict, Optional

class LiquidityFilter:
    """流动性筛选器"""
    
    def __init__(self, config: Dict):
        self.config = config
        self._init_parameters()
    
    def _init_parameters(self):
        """初始化参数"""
        self.min_avg_amount = self.config.get('min_avg_amount', 1e7)  # 最低平均成交额
        self.min_turnover_rate = self.config.get('min_turnover_rate', 1)  # 最低换手率（%）
        self.max_turnover_rate = self.config.get('max_turnover_rate', 20)  # 最高换手率（%）
        self.min_market_cap = self.config.get('min_market_cap', 5e9)  # 最低市值
        self.max_market_cap = self.config.get('max_market_cap', 500e9)  # 最高市值
    
    def filter(self, stock_data: pd.DataFrame) -> pd.DataFrame:
        """流动性筛选"""
        filtered = stock_data.copy()
        
        # 平均成交额筛选
        if 'avg_amount' in filtered.columns:
            filtered = filtered[filtered['avg_amount'] >= self.min_avg_amount]
        
        # 换手率筛选
        if 'turnover_rate' in filtered.columns:
            filtered = filtered[
                (filtered['turnover_rate'] >= self.min_turnover_rate) & 
                (filtered['turnover_rate'] <= self.max_turnover_rate)
            ]
        
        # 市值筛选
        if 'market_cap' in filtered.columns:
            filtered = filtered[
                (filtered['market_cap'] >= self.min_market_cap) & 
                (filtered['market_cap'] <= self.max_market_cap)
            ]
        
        return filtered
    
    def calculate_liquidity_score(self, stock_data: pd.DataFrame) -> pd.Series:
        """计算流动性分数"""
        scores = pd.Series(0.0, index=stock_data.index)
        
        # 成交额分数
        if 'avg_amount' in stock_data.columns:
            amount = stock_data['avg_amount']
            # 使用对数刻度，因为成交额差异很大
            log_amount = np.log1p(amount)
            amount_score = log_amount / np.log1p(amount.max()) * 100
            scores += amount_score * 0.4
        
        # 换手率分数（2-5%最佳）
        if 'turnover_rate' in stock_data.columns:
            turnover = stock_data['turnover_rate']
            turnover_score = np.where(
                (turnover >= 2) & (turnover <= 5), 100,
                np.where(turnover < 2, turnover / 2 * 100, 500 / (turnover * turnover))
            )
            scores += turnover_score.clip(0, 100) * 0.3
        
        # 市值分数（适中最好，避免过大或过小）
        if 'market_cap' in stock_data.columns:
            cap = stock_data['market_cap']
            # 50-200亿市值比较理想
            ideal_min = 50e8
            ideal_max = 200e8
            
            cap_score = np.where(
                (cap >= ideal_min) & (cap <= ideal_max), 100,
                np.where(cap < ideal_min, cap / ideal_min * 100, 
                        ideal_max / cap * 100)
            )
            scores += cap_score.clip(0, 100) * 0.3
        
        return scores
