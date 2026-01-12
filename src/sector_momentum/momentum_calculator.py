"""
动量计算器 - 计算板块动量指标
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


class MomentumCalculator:
    """动量计算器，计算各种动量指标"""
    
    def __init__(self, 
                 price_data: Optional[pd.DataFrame] = None,
                 volume_data: Optional[pd.DataFrame] = None):
        """
        初始化动量计算器
        
        Args:
            price_data: 价格数据，索引为日期，列为股票代码
            volume_data: 成交量数据，与price_data结构相同
        """
        self.price_data = price_data
        self.volume_data = volume_data
        
    def calculate_price_momentum(self, 
                                prices: pd.Series, 
                                periods: List[int] = [5, 10, 20, 60]) -> Dict:
        """
        计算价格动量
        
        Args:
            prices: 价格序列
            periods: 动量计算周期
            
        Returns:
            Dict: 不同周期的动量指标
        """
        momentum_indicators = {}
        
        for period in periods:
            if len(prices) >= period:
                # 计算收益率动量
                returns = prices.pct_change(period)
                momentum_indicators[f'return_{period}d'] = returns.iloc[-1]
                
                # 计算相对动量
                if period > 5:
                    short_momentum = prices.pct_change(5)
                    long_momentum = prices.pct_change(period)
                    momentum_indicators[f'rel_momentum_{period}d'] = (
                        short_momentum.iloc[-1] - long_momentum.iloc[-1]
                    )
                
                # 计算动量持续性
                positive_days = (prices.pct_change().tail(period) > 0).sum()
                momentum_indicators[f'positive_days_{period}d'] = positive_days / period
        
        return momentum_indicators
    
    def calculate_volume_momentum(self,
                                 volumes: pd.Series,
                                 prices: Optional[pd.Series] = None,
                                 periods: List[int] = [5, 10, 20]) -> Dict:
        """
        计算成交量动量
        
        Args:
            volumes: 成交量序列
            prices: 价格序列（用于计算量价关系）
            periods: 动量计算周期
            
        Returns:
            Dict: 成交量动量指标
        """
        volume_indicators = {}
        
        for period in periods:
            if len(volumes) >= period:
                # 成交量变化率
                volume_change = volumes.pct_change(period)
                volume_indicators[f'volume_change_{period}d'] = volume_change.iloc[-1]
                
                # 成交量均线突破
                ma_short = volumes.rolling(window=5).mean()
                ma_long = volumes.rolling(window=period).mean()
                volume_indicators[f'volume_ma_cross_{period}d'] = (
                    1 if ma_short.iloc[-1] > ma_long.iloc[-1] else 0
                )
                
                # 成交量异常（超过N日均值2倍）
                volume_mean = volumes.tail(period).mean()
                volume_std = volumes.tail(period).std()
                recent_volume = volumes.iloc[-1]
                
                volume_indicators[f'volume_anomaly_{period}d'] = (
                    (recent_volume - volume_mean) / volume_std 
                    if volume_std > 0 else 0
                )
        
        # 量价关系指标
        if prices is not None and len(prices) >= 20:
            # 量价齐升指标
            price_up = prices.pct_change(5).iloc[-1] > 0
            volume_up = volumes.pct_change(5).iloc[-1] > 0
            
            volume_indicators['price_volume_alignment'] = (
                1 if price_up and volume_up else 
                -1 if not price_up and volume_up else 0
            )
            
            # OBV能量潮（简化版）
            price_change = prices.diff()
            volume_direction = np.where(price_change > 0, volumes, -volumes)
            obv = pd.Series(volume_direction).cumsum()
            volume_indicators['obv_trend'] = (
                1 if obv.iloc[-1] > obv.iloc[-5] else -1
            )
        
        return volume_indicators
    
    def calculate_sector_momentum(self,
                                 sector_prices: Dict[str, pd.Series],
                                 benchmark: Optional[pd.Series] = None,
                                 window: int = 20) -> pd.DataFrame:
        """
        计算板块动量
        
        Args:
            sector_prices: 板块价格数据字典，键为板块名称，值为价格序列
            benchmark: 基准指数（如沪深300）价格序列
            window: 计算窗口
            
        Returns:
            DataFrame: 板块动量指标
        """
        momentum_results = []
        
        for sector_name, prices in sector_prices.items():
            if len(prices) < window:
                continue
                
            # 计算价格动量
            price_momentum = self.calculate_price_momentum(
                prices, periods=[5, 10, 20, 60]
            )
            
            # 计算相对强弱（RS）
            if benchmark is not None and len(benchmark) >= window:
                sector_returns = prices.pct_change(window).iloc[-1]
                bench_returns = benchmark.pct_change(window).iloc[-1]
                relative_strength = sector_returns - bench_returns
                price_momentum['relative_strength'] = relative_strength
            
            # 计算动量排名
            momentum_score = self._calculate_momentum_score(price_momentum)
            
            result = {
                'sector': sector_name,
                'momentum_score': momentum_score,
                **price_momentum
            }
            
            momentum_results.append(result)
        
        # 创建DataFrame并排序
        df = pd.DataFrame(momentum_results)
        if not df.empty:
            df = df.sort_values('momentum_score', ascending=False)
            df['momentum_rank'] = range(1, len(df) + 1)
        
        return df
    
    def _calculate_momentum_score(self, momentum_indicators: Dict) -> float:
        """
        计算综合动量分数
        
        Args:
            momentum_indicators: 动量指标字典
            
        Returns:
            float: 综合动量分数
        """
        # 定义指标权重
        weights = {
            'return_5d': 0.2,
            'return_10d': 0.25,
            'return_20d': 0.3,
            'return_60d': 0.15,
            'relative_strength': 0.1
        }
        
        score = 0
        total_weight = 0
        
        for indicator, weight in weights.items():
            if indicator in momentum_indicators:
                value = momentum_indicators[indicator]
                
                # 标准化处理
                if 'return' in indicator or 'relative' in indicator:
                    # 收益率类指标，直接使用
                    score += value * weight
                else:
                    # 其他指标归一化到[-1, 1]
                    normalized_value = np.tanh(value) if abs(value) > 1 else value
                    score += normalized_value * weight
                
                total_weight += weight
        
        # 考虑动量持续性
        if 'positive_days_20d' in momentum_indicators:
            consistency = momentum_indicators['positive_days_20d']
            # 将持续性从[0,1]映射到[0.5, 1.5]
            consistency_factor = 0.5 + consistency
            score *= consistency_factor
        
        return score
    
    def detect_momentum_regime(self,
                              prices: pd.Series,
                              window: int = 60) -> Dict:
        """
        检测动量状态
        
        Args:
            prices: 价格序列
            window: 检测窗口
            
        Returns:
            Dict: 动量状态信息
        """
        if len(prices) < window:
            return {'regime': 'unknown', 'strength': 0}
        
        # 计算不同周期动量
        short_term = prices.pct_change(5).iloc[-1]
        medium_term = prices.pct_change(20).iloc[-1]
        long_term = prices.pct_change(60).iloc[-1]
        
        # 判断动量状态
        if short_term > 0 and medium_term > 0 and long_term > 0:
            regime = 'strong_uptrend'
            strength = (short_term + medium_term + long_term) / 3
        elif short_term > 0 and medium_term > 0:
            regime = 'uptrend'
            strength = (short_term + medium_term) / 2
        elif short_term < 0 and medium_term < 0 and long_term < 0:
            regime = 'strong_downtrend'
            strength = (short_term + medium_term + long_term) / 3
        elif short_term < 0 and medium_term < 0:
            regime = 'downtrend'
            strength = (short_term + medium_term) / 2
        elif abs(short_term) < 0.01 and abs(medium_term) < 0.01:
            regime = 'consolidation'
            strength = 0
        else:
            regime = 'mixed'
            strength = short_term  # 以短期动量为准
        
        # 计算动量加速
        momentum_acceleration = short_term - medium_term
        
        return {
            'regime': regime,
            'strength': strength,
            'acceleration': momentum_acceleration,
            'short_term': short_term,
            'medium_term': medium_term,
            'long_term': long_term
        }
    
    def calculate_rolling_momentum(self,
                                  prices: pd.Series,
                                  window: int = 20,
                                  lookback: int = 120) -> pd.DataFrame:
        """
        计算滚动动量
        
        Args:
            prices: 价格序列
            window: 动量计算窗口
            lookback: 回溯期
            
        Returns:
            DataFrame: 滚动动量数据
        """
        if len(prices) < lookback:
            lookback = len(prices)
        
        rolling_momentum = []
        dates = prices.index[-lookback:]
        
        for i in range(len(prices) - lookback, len(prices)):
            end_idx = i + 1
            start_idx = max(0, end_idx - window)
            
            if start_idx < end_idx:
                window_prices = prices.iloc[start_idx:end_idx]
                momentum = window_prices.iloc[-1] / window_prices.iloc[0] - 1
                
                rolling_momentum.append(momentum)
        
        result_df = pd.DataFrame({
            'date': dates,
            'momentum': rolling_momentum
        })
        result_df.set_index('date', inplace=True)
        
        # 计算动量均线和标准差
        result_df['momentum_ma'] = result_df['momentum'].rolling(window=10).mean()
        result_df['momentum_std'] = result_df['momentum'].rolling(window=10).std()
        
        # 识别动量突破
        result_df['momentum_breakout'] = np.where(
            result_df['momentum'] > result_df['momentum_ma'] + result_df['momentum_std'],
            1, np.where(
                result_df['momentum'] < result_df['momentum_ma'] - result_df['momentum_std'],
                -1, 0
            )
        )
        
        return result_df