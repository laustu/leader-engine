"""
强度排序器 - 对板块和个股进行强度排序
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class StrengthRanker:
    """强度排序器，基于多个维度对板块和个股进行排序"""
    
    def __init__(self, weights: Optional[Dict] = None):
        """
        初始化强度排序器
        
        Args:
            weights: 各维度权重配置
        """
        self.weights = weights or {
            'price_momentum': 0.35,
            'volume_momentum': 0.20,
            'relative_strength': 0.25,
            'trend_strength': 0.15,
            'consistency': 0.05
        }
    
    def rank_sectors(self,
                     sector_data: Dict[str, Dict],
                     benchmark_data: Optional[Dict] = None) -> pd.DataFrame:
        """
        对板块进行强度排序
        
        Args:
            sector_data: 板块数据字典，键为板块代码，值为动量指标字典
            benchmark_data: 基准数据
            
        Returns:
            DataFrame: 包含排序结果的DataFrame
        """
        ranking_results = []
        
        for sector_code, indicators in sector_data.items():
            # 计算各维度分数
            dimension_scores = self._calculate_dimension_scores(indicators)
            
            # 计算综合强度分数
            composite_score = self._calculate_composite_score(dimension_scores)
            
            # 计算相对强度（如果有基准）
            relative_strength = 0
            if benchmark_data:
                relative_strength = self._calculate_relative_strength(
                    indicators, benchmark_data
                )
                dimension_scores['relative_strength'] = relative_strength
            
            result = {
                'sector_code': sector_code,
                'composite_score': composite_score,
                'relative_strength': relative_strength,
                **dimension_scores
            }
            
            ranking_results.append(result)
        
        # 创建DataFrame
        df = pd.DataFrame(ranking_results)
        
        if not df.empty:
            # 按综合分数排序
            df = df.sort_values('composite_score', ascending=False)
            
            # 添加排名
            df['overall_rank'] = range(1, len(df) + 1)
            
            # 计算百分位
            df['percentile'] = (df['overall_rank'] / len(df) * 100).round(2)
        
        return df
    
    def _calculate_dimension_scores(self, indicators: Dict) -> Dict[str, float]:
        """计算各维度分数"""
        dimension_scores = {}
        
        # 价格动量维度
        price_momentum_score = self._calculate_price_momentum_score(indicators)
        dimension_scores['price_momentum_score'] = price_momentum_score
        
        # 成交量动量维度
        volume_momentum_score = self._calculate_volume_momentum_score(indicators)
        dimension_scores['volume_momentum_score'] = volume_momentum_score
        
        # 趋势强度维度
        trend_strength_score = self._calculate_trend_strength_score(indicators)
        dimension_scores['trend_strength_score'] = trend_strength_score
        
        # 一致性维度
        consistency_score = self._calculate_consistency_score(indicators)
        dimension_scores['consistency_score'] = consistency_score
        
        return dimension_scores
    
    def _calculate_price_momentum_score(self, indicators: Dict) -> float:
        """计算价格动量分数"""
        score = 0
        weight_sum = 0
        
        # 短期动量 (5天)
        if 'return_5d' in indicators:
            score += indicators['return_5d'] * 0.4
            weight_sum += 0.4
        
        # 中期动量 (20天)
        if 'return_20d' in indicators:
            score += indicators['return_20d'] * 0.4
            weight_sum += 0.4
        
        # 长期动量 (60天)
        if 'return_60d' in indicators:
            score += indicators['return_60d'] * 0.2
            weight_sum += 0.2
        
        # 动量持续性
        if 'positive_days_20d' in indicators:
            consistency = indicators['positive_days_20d']
            # 将一致性转换为加分项
            consistency_bonus = max(0, consistency - 0.5) * 0.5
            score += consistency_bonus
        
        if weight_sum > 0:
            score /= weight_sum
        
        return score
    
    def _calculate_volume_momentum_score(self, indicators: Dict) -> float:
        """计算成交量动量分数"""
        score = 0
        
        # 成交量变化
        if 'volume_change_5d' in indicators:
            volume_change = indicators['volume_change_5d']
            # 成交量增加为正，减少为负
            score += np.tanh(volume_change)  # 使用tanh限制范围
        
        # 量价配合
        if 'price_volume_alignment' in indicators:
            alignment = indicators['price_volume_alignment']
            score += alignment * 0.5  # 量价齐升加分
        
        # 成交量异常
        if 'volume_anomaly_5d' in indicators:
            anomaly = indicators['volume_anomaly_5d']
            # 适度的异常增加是积极的
            anomaly_score = min(max(anomaly, -2), 2) / 2
            score += anomaly_score * 0.3
        
        return score
    
    def _calculate_trend_strength_score(self, indicators: Dict) -> float:
        """计算趋势强度分数"""
        # 基于动量状态判断趋势强度
        if 'regime' in indicators:
            regime = indicators['regime']
            strength = indicators.get('strength', 0)
            
            regime_scores = {
                'strong_uptrend': 1.0,
                'uptrend': 0.8,
                'consolidation': 0.5,
                'downtrend': 0.3,
                'strong_downtrend': 0.1,
                'mixed': 0.6,
                'unknown': 0.5
            }
            
            base_score = regime_scores.get(regime, 0.5)
            
            # 根据强度调整
            if strength > 0:
                adjusted_score = base_score * (1 + strength)
            else:
                adjusted_score = base_score * (1 + strength * 0.5)
            
            return min(max(adjusted_score, 0), 1)
        
        return 0.5
    
    def _calculate_consistency_score(self, indicators: Dict) -> float:
        """计算一致性分数"""
        # 检查不同时间尺度动量的一致性
        consistency_indicators = []
        
        # 短期一致性
        if 'positive_days_5d' in indicators:
            pos_days_5 = indicators['positive_days_5d']
            consistency_indicators.append(pos_days_5)
        
        # 中期一致性
        if 'positive_days_20d' in indicators:
            pos_days_20 = indicators['positive_days_20d']
            consistency_indicators.append(pos_days_20)
        
        # 不同周期动量方向一致性
        if all(key in indicators for key in ['return_5d', 'return_20d']):
            dir_5d = 1 if indicators['return_5d'] > 0 else -1
            dir_20d = 1 if indicators['return_20d'] > 0 else -1
            direction_agreement = 1 if dir_5d == dir_20d else 0.5
            consistency_indicators.append(direction_agreement)
        
        if consistency_indicators:
            return np.mean(consistency_indicators)
        
        return 0.5
    
    def _calculate_composite_score(self, dimension_scores: Dict) -> float:
        """计算综合强度分数"""
        composite_score = 0
        
        for dimension, weight in self.weights.items():
            dimension_key = f"{dimension}_score"
            if dimension_key in dimension_scores:
                composite_score += dimension_scores[dimension_key] * weight
        
        return composite_score
    
    def _calculate_relative_strength(self,
                                   sector_indicators: Dict,
                                   benchmark_indicators: Dict) -> float:
        """计算相对强度"""
        # 计算板块相对于基准的表现
        relative_score = 0
        
        # 收益率相对强度
        if 'return_20d' in sector_indicators and 'return_20d' in benchmark_indicators:
            sector_return = sector_indicators['return_20d']
            bench_return = benchmark_indicators['return_20d']
            relative_score += (sector_return - bench_return) * 0.6
        
        # 动量相对强度
        if 'momentum_score' in sector_indicators and 'momentum_score' in benchmark_indicators:
            sector_momentum = sector_indicators['momentum_score']
            bench_momentum = benchmark_indicators['momentum_score']
            relative_score += (sector_momentum - bench_momentum) * 0.4
        
        return relative_score
    
    def rank_stocks_within_sector(self,
                                 sector_stocks: List[str],
                                 stock_indicators: Dict[str, Dict],
                                 top_n: int = 10) -> pd.DataFrame:
        """
        对板块内个股进行强度排序
        
        Args:
            sector_stocks: 板块内股票列表
            stock_indicators: 股票指标字典
            top_n: 返回前N名
            
        Returns:
            DataFrame: 个股排序结果
        """
        ranking_data = []
        
        for stock_code in sector_stocks:
            if stock_code not in stock_indicators:
                continue
            
            indicators = stock_indicators[stock_code]
            
            # 计算股票强度分数
            strength_score = self._calculate_stock_strength_score(indicators)
            
            # 计算相对板块强度
            relative_to_sector = self._calculate_relative_to_sector(
                indicators, stock_indicators
            )
            
            ranking_data.append({
                'stock_code': stock_code,
                'strength_score': strength_score,
                'relative_to_sector': relative_to_sector,
                'price_return_5d': indicators.get('return_5d', 0),
                'price_return_20d': indicators.get('return_20d', 0),
                'volume_change_5d': indicators.get('volume_change_5d', 0)
            })
        
        # 创建DataFrame并排序
        df = pd.DataFrame(ranking_data)
        
        if not df.empty:
            # 按强度分数排序
            df = df.sort_values('strength_score', ascending=False)
            
            # 添加排名
            df['sector_rank'] = range(1, len(df) + 1)
            
            # 只返回前N名
            if top_n > 0:
                df = df.head(top_n)
        
        return df
    
    def _calculate_stock_strength_score(self, indicators: Dict) -> float:
        """计算个股强度分数"""
        # 价格动量（40%）
        price_score = 0
        if 'return_5d' in indicators and 'return_20d' in indicators:
            short_term = indicators['return_5d']
            medium_term = indicators['return_20d']
            price_score = 0.6 * short_term + 0.4 * medium_term
        
        # 成交量配合（30%）
        volume_score = 0
        if 'price_volume_alignment' in indicators:
            alignment = indicators['price_volume_alignment']
            volume_score = alignment * 0.5  # -0.5到0.5
        
        if 'volume_change_5d' in indicators:
            volume_change = np.tanh(indicators['volume_change_5d'])
            volume_score += volume_change * 0.5
        
        # 趋势强度（30%）
        trend_score = 0
        if 'regime' in indicators:
            regime = indicators['regime']
            if 'uptrend' in regime:
                trend_score = 0.8
            elif 'downtrend' in regime:
                trend_score = 0.2
            else:
                trend_score = 0.5
        
        # 综合分数
        strength_score = (
            0.4 * price_score +
            0.3 * volume_score +
            0.3 * trend_score
        )
        
        return strength_score
    
    def _calculate_relative_to_sector(self,
                                    stock_indicators: Dict,
                                    all_stock_indicators: Dict) -> float:
        """计算相对于板块平均的表现"""
        # 收集板块内所有股票的关键指标
        sector_returns = []
        
        for indicators in all_stock_indicators.values():
            if 'return_20d' in indicators:
                sector_returns.append(indicators['return_20d'])
        
        if not sector_returns:
            return 0
        
        # 计算板块平均收益
        sector_avg_return = np.mean(sector_returns)
        
        # 计算个股相对收益
        stock_return = stock_indicators.get('return_20d', 0)
        relative_return = stock_return - sector_avg_return
        
        return relative_return
    
    def create_strength_heatmap(self,
                               sector_rankings: pd.DataFrame,
                               stock_rankings: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        创建强度热力图
        
        Args:
            sector_rankings: 板块排名数据
            stock_rankings: 各板块内个股排名数据
            
        Returns:
            DataFrame: 热力图数据
        """
        # 创建板块-股票强度矩阵
        heatmap_data = []
        
        for _, sector_row in sector_rankings.iterrows():
            sector_code = sector_row['sector_code']
            
            if sector_code in stock_rankings:
                stocks_df = stock_rankings[sector_code]
                
                for _, stock_row in stocks_df.iterrows():
                    heatmap_data.append({
                        'sector': sector_code,
                        'stock': stock_row['stock_code'],
                        'sector_strength': sector_row['composite_score'],
                        'stock_strength': stock_row['strength_score'],
                        'relative_strength': stock_row['relative_to_sector']
                    })
        
        heatmap_df = pd.DataFrame(heatmap_data)
        
        if not heatmap_df.empty:
            # 计算综合强度
            heatmap_df['composite_strength'] = (
                0.6 * heatmap_df['stock_strength'] +
                0.4 * heatmap_df['sector_strength']
            )
            
            # 归一化到0-100
            for col in ['composite_strength', 'stock_strength', 'sector_strength']:
                if col in heatmap_df.columns:
                    min_val = heatmap_df[col].min()
                    max_val = heatmap_df[col].max()
                    if max_val > min_val:
                        heatmap_df[f'{col}_normalized'] = (
                            (heatmap_df[col] - min_val) / (max_val - min_val) * 100
                        )
        
        return heatmap_df