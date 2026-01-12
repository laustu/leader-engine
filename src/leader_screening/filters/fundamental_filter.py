import pandas as pd
import numpy as np
from typing import List, Dict, Optional

class FundamentalFilter:
    """基本面筛选器"""
    
    def __init__(self, config: Dict):
        self.config = config
        self._init_parameters()
    
    def _init_parameters(self):
        """初始化参数"""
        self.min_roe = self.config.get('min_roe', 8)  # 最低ROE（%）
        self.max_pe = self.config.get('max_pe', 50)  # 最高PE
        self.min_peg = self.config.get('min_peg', 0)  # 最低PEG
        self.max_peg = self.config.get('max_peg', 2)  # 最高PEG
        self.min_profit_growth = self.config.get('min_profit_growth', 10)  # 最低利润增长率（%）
        self.require_profit = self.config.get('require_profit', True)  # 是否需要盈利
    
    def filter(self, stock_data: pd.DataFrame) -> pd.DataFrame:
        """基本面筛选"""
        filtered = stock_data.copy()
        
        # ROE筛选
        if 'roe' in filtered.columns:
            filtered = filtered[filtered['roe'] >= self.min_roe]
        
        # PE筛选
        if 'pe_ratio' in filtered.columns:
            filtered = filtered[
                (filtered['pe_ratio'] > 0) &  # 排除负值
                (filtered['pe_ratio'] <= self.max_pe)
            ]
        
        # PEG筛选
        if 'peg_ratio' in filtered.columns:
            filtered = filtered[
                (filtered['peg_ratio'] >= self.min_peg) & 
                (filtered['peg_ratio'] <= self.max_peg)
            ]
        
        # 利润增长筛选
        if 'profit_growth' in filtered.columns:
            filtered = filtered[filtered['profit_growth'] >= self.min_profit_growth]
        
        # 盈利要求
        if self.require_profit and 'net_profit' in filtered.columns:
            filtered = filtered[filtered['net_profit'] > 0]
        
        return filtered
    
    def calculate_fundamental_score(self, stock_data: pd.DataFrame) -> pd.Series:
        """计算基本面分数"""
        scores = pd.Series(0.0, index=stock_data.index)
        
        # ROE分数（越高越好）
        if 'roe' in stock_data.columns:
            roe = stock_data['roe']
            roe_score = np.minimum(roe / 30 * 100, 100)  # 30% ROE为满分
            scores += roe_score * 0.3
        
        # PE分数（10-20倍最佳）
        if 'pe_ratio' in stock_data.columns:
            pe = stock_data['pe_ratio']
            pe_score = np.where(
                (pe >= 10) & (pe <= 20), 100,
                np.where(pe < 10, pe / 10 * 100, 2000 / (pe * pe))
            )
            scores += pe_score.clip(0, 100) * 0.25
        
        # PEG分数（小于1最佳）
        if 'peg_ratio' in stock_data.columns:
            peg = stock_data['peg_ratio']
            peg_score = np.where(peg <= 1, 100, 100 / peg)
            scores += peg_score.clip(0, 100) * 0.25
        
        # 利润增长分数
        if 'profit_growth' in stock_data.columns:
            growth = stock_data['profit_growth']
            growth_score = np.minimum(growth / 50 * 100, 100)  # 50%增长为满分
            scores += growth_score * 0.2
        
        return scores
