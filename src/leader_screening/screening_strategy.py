from abc import ABC, abstractmethod
from typing import List, Dict, Tuple, Optional
import pandas as pd
import numpy as np
from dataclasses import dataclass

@dataclass
class StockScore:
    """股票评分数据类"""
    stock_code: str
    stock_name: str
    total_score: float
    factor_scores: Dict[str, float]  # 因子->分数
    sector: str
    ranking: int
    confidence: float

class ScreeningStrategy(ABC):
    """筛选策略基类"""
    
    def __init__(self, config: Dict):
        """
        初始化筛选策略
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.weights = self._load_weights()
        
    def _load_weights(self) -> Dict[str, float]:
        """加载因子权重"""
        # 默认权重配置
        default_weights = {
            'price_momentum': 0.25,
            'volume_momentum': 0.15,
            'relative_strength': 0.20,
            'fundamental': 0.15,
            'liquidity': 0.10,
            'technical': 0.15
        }
        
        # 从配置中获取权重，如果没有则使用默认值
        weights = self.config.get('factor_weights', default_weights)
        
        # 归一化权重
        total = sum(weights.values())
        if total > 0:
            weights = {k: v/total for k, v in weights.items()}
        
        return weights
    
    @abstractmethod
    def calculate_scores(self, stock_data: pd.DataFrame, 
                        sector_data: pd.DataFrame) -> List[StockScore]:
        """
        计算股票分数
        
        Args:
            stock_data: 股票数据
            sector_data: 板块数据
            
        Returns:
            股票评分列表
        """
        pass
    
    def normalize_scores(self, scores: pd.Series) -> pd.Series:
        """
        标准化分数（0-100）
        
        Args:
            scores: 原始分数序列
            
        Returns:
            标准化后的分数序列
        """
        if scores.empty:
            return scores
        
        # 最小-最大归一化到0-100
        min_val = scores.min()
        max_val = scores.max()
        
        if max_val > min_val:
            normalized = 100 * (scores - min_val) / (max_val - min_val)
        else:
            normalized = pd.Series([50] * len(scores), index=scores.index)
        
        return normalized
    
    def filter_stocks(self, stock_scores: List[StockScore],
                     min_score: float = 60,
                     min_liquidity: float = 1e7) -> List[StockScore]:
        """
        过滤股票
        
        Args:
            stock_scores: 股票评分列表
            min_score: 最低总分
            min_liquidity: 最低流动性（成交额）
            
        Returns:
            过滤后的股票评分列表
        """
        filtered = []
        
        for score in stock_scores:
            # 检查总分
            if score.total_score < min_score:
                continue
            
            # 检查流动性（如果有的话）
            liquidity_score = score.factor_scores.get('liquidity', 0)
            if liquidity_score > 0:  # 如果提供了流动性分数
                # 假设流动性分数已经归一化到0-100
                if liquidity_score < min_liquidity / 1e8 * 100:  # 简单转换
                    continue
            
            filtered.append(score)
        
        return filtered
    
    def rank_stocks(self, stock_scores: List[StockScore]) -> List[StockScore]:
        """
        对股票进行排名
        
        Args:
            stock_scores: 股票评分列表
            
        Returns:
            排名后的股票评分列表
        """
        # 按总分降序排序
        sorted_scores = sorted(stock_scores, 
                             key=lambda x: x.total_score, 
                             reverse=True)
        
        # 分配排名
        for i, score in enumerate(sorted_scores):
            score.ranking = i + 1
        
        return sorted_scores
    
    def calculate_confidence(self, stock_score: StockScore) -> float:
        """
        计算置信度
        
        Args:
            stock_score: 股票评分
            
        Returns:
            置信度分数
        """
        # 基于因子分数的稳定性
        factor_scores = list(stock_score.factor_scores.values())
        
        if not factor_scores:
            return 0.5
        
        # 计算变异系数（越低越好）
        mean_score = np.mean(factor_scores)
        std_score = np.std(factor_scores)
        
        if mean_score > 0:
            cv = std_score / mean_score
            # 变异系数越小，置信度越高
            stability_score = max(0, 1 - cv)
        else:
            stability_score = 0.5
        
        # 基于总分
        total_score_norm = stock_score.total_score / 100
        
        # 综合置信度
        confidence = 0.6 * total_score_norm + 0.4 * stability_score
        
        return min(confidence, 1.0)
