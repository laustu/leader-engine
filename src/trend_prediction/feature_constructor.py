"""
特征构建器 - 构建预测特征
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import talib
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


class FeatureConstructor:
    """特征构建器"""
    
    def __init__(self, config: Dict):
        """
        初始化特征构建器
        
        Args:
            config: 配置
        """
        self.config = config
        self.feature_config = config.get('features', {})
        
    def create_features(self,
                       stock_data: pd.DataFrame,
                       market_data: Optional[pd.DataFrame] = None,
                       sector_data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        创建特征
        
        Args:
            stock_data: 个股数据，需包含OHLCV
            market_data: 市场数据
            sector_data: 板块数据
            
        Returns:
            DataFrame: 特征数据
        """
        all_features = pd.DataFrame(index=stock_data.index)
        
        # 技术指标特征
        tech_features = self._create_technical_features(stock_data)
        all_features = pd.concat([all_features, tech_features], axis=1)
        
        # 量价关系特征
        price_volume_features = self._create_price_volume_features(stock_data)
        all_features = pd.concat([all_features, price_volume_features], axis=1)
        
        # 市场特征
        if market_data is not None:
            market_features = self._create_market_features(market_data, stock_data)
            all_features = pd.concat([all_features, market_features], axis=1)
        
        # 板块特征
        if sector_data is not None:
            sector_features = self._create_sector_features(sector_data, stock_data)
            all_features = pd.concat([all_features, sector_features], axis=1)
        
        # 统计特征
        stat_features = self._create_statistical_features(stock_data)
        all_features = pd.concat([all_features, stat_features], axis=1)
        
        # 时序特征
        time_features = self._create_time_features(stock_data.index)
        all_features = pd.concat([all_features, time_features], axis=1)
        
        # 清理特征
        all_features = self._clean_features(all_features)
        
        return all_features
    
    def _create_technical_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """创建技术指标特征"""
        features = pd.DataFrame(index=data.index)
        
        # 确保有足够的OHLCV数据
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        if not all(col in data.columns for col in required_cols):
            logger.warning("数据缺少OHLCV列，跳过技术指标")
            return features
        
        close = data['close'].values
        high = data['high'].values
        low = data['low'].values
        volume = data['volume'].values
        
        try:
            # 移动平均线
            features['ma_5'] = talib.SMA(close, timeperiod=5)
            features['ma_10'] = talib.SMA(close, timeperiod=10)
            features['ma_20'] = talib.SMA(close, timeperiod=20)
            features['ma_60'] = talib.SMA(close, timeperiod=60)
            
            # 移动平均线交叉
            features['ma_cross_5_20'] = features['ma_5'] / features['ma_20'] - 1
            
            # 布林带
            upper, middle, lower = talib.BBANDS(close, timeperiod=20)
            features['bb_upper'] = upper
            features['bb_middle'] = middle
            features['bb_lower'] = lower
            features['bb_width'] = (upper - lower) / middle
            features['bb_position'] = (close - lower) / (upper - lower)
            
            # MACD
            macd, signal, hist = talib.MACD(close)
            features['macd'] = macd
            features['macd_signal'] = signal
            features['macd_hist'] = hist
            
            # RSI
            features['rsi_6'] = talib.RSI(close, timeperiod=6)
            features['rsi_14'] = talib.RSI(close, timeperiod=14)
            
            # KD指标
            slowk, slowd = talib.STOCH(high, low, close)
            features['stoch_k'] = slowk
            features['stoch_d'] = slowd
            features['stoch_kd_diff'] = slowk - slowd
            
            # ATR
            features['atr_14'] = talib.ATR(high, low, close, timeperiod=14)
            
            # OBV
            features['obv'] = talib.OBV(close, volume)
            
            # CCI
            features['cci_14'] = talib.CCI(high, low, close, timeperiod=14)
            
        except Exception as e:
            logger.error(f"计算技术指标失败: {e}")
        
        return features
    
    def _create_price_volume_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """创建量价关系特征"""
        features = pd.DataFrame(index=data.index)
        
        if 'close' not in data.columns or 'volume' not in data.columns:
            return features
        
        close = data['close']
        volume = data['volume']
        
        # 价格变化
        features['return_1d'] = close.pct_change(1)
        features['return_5d'] = close.pct_change(5)
        features['return_10d'] = close.pct_change(10)
        features['return_20d'] = close.pct_change(20)
        
        # 成交量变化
        features['volume_change_1d'] = volume.pct_change(1)
        features['volume_change_5d'] = volume.pct_change(5)
        features['volume_ma_5'] = volume.rolling(5).mean()
        features['volume_ma_20'] = volume.rolling(20).mean()
        
        # 量价比
        features['price_volume_ratio'] = features['return_1d'] / (features['volume_change_1d'] + 1e-6)
        
        # 量价配合
        price_up = features['return_1d'] > 0
        volume_up = features['volume_change_1d'] > 0
        features['price_volume_alignment'] = np.where(
            price_up & volume_up, 1,
            np.where(~price_up & volume_up, -1, 0)
        )
        
        # 价格波动率
        features['volatility_5d'] = close.pct_change().rolling(5).std()
        features['volatility_20d'] = close.pct_change().rolling(20).std()
        
        # 价格高低位置
        if 'high' in data.columns and 'low' in data.columns:
            features['price_position'] = (close - data['low'].rolling(20).min()) / \
                                        (data['high'].rolling(20).max() - data['low'].rolling(20).min() + 1e-6)
        
        return features
    
    def _create_market_features(self, market_data: pd.DataFrame, stock_data: pd.DataFrame) -> pd.DataFrame:
        """创建市场特征"""
        features = pd.DataFrame(index=stock_data.index)
        
        if 'close' not in market_data.columns or 'close' not in stock_data.columns:
            return features
        
        # 对齐索引
        market_aligned = market_data.reindex(stock_data.index, method='ffill')
        
        # 市场收益率
        market_return = market_aligned['close'].pct_change()
        stock_return = stock_data['close'].pct_change()
        
        # 相对强度
        features['relative_strength_5d'] = stock_data['close'].pct_change(5) - market_aligned['close'].pct_change(5)
        features['relative_strength_20d'] = stock_data['close'].pct_change(20) - market_aligned['close'].pct_change(20)
        
        # Beta（简化计算）
        window = 60
        for i in range(len(stock_data) - window + 1):
            if i + window <= len(stock_data):
                stock_window = stock_return.iloc[i:i+window]
                market_window = market_return.iloc[i:i+window]
                
                if len(stock_window) > 10 and len(market_window) > 10:
                    covariance = np.cov(stock_window.dropna(), market_window.dropna())[0, 1]
                    market_variance = np.var(market_window.dropna())
                    
                    if market_variance > 0:
                        beta = covariance / market_variance
                        features.loc[stock_data.index[i+window-1], 'beta_60d'] = beta
        
        # 市场情绪
        features['market_trend_5d'] = market_aligned['close'].pct_change(5)
        features['market_trend_20d'] = market_aligned['close'].pct_change(20)
        
        return features
    
    def _create_sector_features(self, sector_data: pd.DataFrame, stock_data: pd.DataFrame) -> pd.DataFrame:
        """创建板块特征"""
        features = pd.DataFrame(index=stock_data.index)
        
        if 'close' not in sector_data.columns or 'close' not in stock_data.columns:
            return features
        
        # 对齐索引
        sector_aligned = sector_data.reindex(stock_data.index, method='ffill')
        
        # 板块相对强度
        features['sector_relative_5d'] = stock_data['close'].pct_change(5) - sector_aligned['close'].pct_change(5)
        features['sector_relative_20d'] = stock_data['close'].pct_change(20) - sector_aligned['close'].pct_change(20)
        
        # 板块动量
        features['sector_momentum_5d'] = sector_aligned['close'].pct_change(5)
        features['sector_momentum_20d'] = sector_aligned['close'].pct_change(20)
        
        # 板块内排名（简化）
        # 实际应用中需要计算股票在板块内的排名
        
        return features
    
    def _create_statistical_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """创建统计特征"""
        features = pd.DataFrame(index=data.index)
        
        if 'close' not in data.columns:
            return features
        
        close = data['close']
        returns = close.pct_change()
        
        # 滚动统计
        windows = [5, 10, 20]
        
        for window in windows:
            # 滚动收益率统计
            rolling_returns = returns.rolling(window)
            features[f'return_mean_{window}d'] = rolling_returns.mean()
            features[f'return_std_{window}d'] = rolling_returns.std()
            features[f'return_skew_{window}d'] = rolling_returns.skew()
            features[f'return_kurt_{window}d'] = rolling_returns.kurt()
            
            # 夏普比率（简化）
            features[f'sharpe_{window}d'] = features[f'return_mean_{window}d'] / (features[f'return_std_{window}d'] + 1e-6)
        
        # 最大回撤
        for window in [20, 60]:
            rolling_max = close.rolling(window).max()
            drawdown = (close - rolling_max) / rolling_max
            features[f'drawdown_{window}d'] = drawdown
            features[f'max_drawdown_{window}d'] = drawdown.rolling(window).min()
        
        # 价格分位数
        for window in [20, 60]:
            rolling_quantile = close.rolling(window).apply(lambda x: (x.iloc[-1] - x.min()) / (x.max() - x.min() + 1e-6))
            features[f'price_quantile_{window}d'] = rolling_quantile
        
        return features
    
    def _create_time_features(self, index: pd.DatetimeIndex) -> pd.DataFrame:
        """创建时间特征"""
        features = pd.DataFrame(index=index)
        
        # 日期特征
        features['day_of_week'] = index.dayofweek
        features['day_of_month'] = index.day
        features['month'] = index.month
        features['quarter'] = index.quarter
        features['year'] = index.year
        
        # 季节性
        features['is_month_start'] = index.is_month_start.astype(int)
        features['is_month_end'] = index.is_month_end.astype(int)
        features['is_quarter_start'] = index.is_quarter_start.astype(int)
        features['is_quarter_end'] = index.is_quarter_end.astype(int)
        features['is_year_start'] = index.is_year_start.astype(int)
        features['is_year_end'] = index.is_year_end.astype(int)
        
        # 时间序列特征
        features['days_since_start'] = (index - index[0]).days
        features['week_of_year'] = index.isocalendar().week
        
        # 节假日效应（简化）
        # 实际应用中需要真实的节假日数据
        
        return features
    
    def _clean_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """清理特征"""
        if features.empty:
            return features
        
        # 处理缺失值
        features = features.fillna(method='ffill').fillna(method='bfill').fillna(0)
        
        # 处理无穷值
        features = features.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        # 去除常数特征
        constant_cols = []
        for col in features.columns:
            if features[col].nunique() <= 1:
                constant_cols.append(col)
        
        if constant_cols:
            logger.debug(f"移除常数特征: {constant_cols}")
            features = features.drop(columns=constant_cols)
        
        # 去除高度相关特征
        correlation_threshold = self.feature_config.get('correlation_threshold', 0.95)
        if len(features.columns) > 1:
            corr_matrix = features.corr().abs()
            upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            
            to_drop = []
            for column in upper_tri.columns:
                if any(upper_tri[column] > correlation_threshold):
                    to_drop.append(column)
            
            if to_drop:
                logger.debug(f"移除高相关特征: {to_drop}")
                features = features.drop(columns=to_drop)
        
        return features
    
    def create_target_variable(self, 
                              data: pd.DataFrame, 
                              forecast_days: int = 5,
                              target_type: str = 'return') -> pd.Series:
        """
        创建目标变量
        
        Args:
            data: 价格数据
            forecast_days: 预测天数
            target_type: 目标类型 ('return', 'direction', 'volatility')
            
        Returns:
            Series: 目标变量
        """
        if 'close' not in data.columns:
            raise ValueError("数据需要包含close列")
        
        close = data['close']
        
        if target_type == 'return':
            # 未来N日收益率
            target = close.shift(-forecast_days) / close - 1
        
        elif target_type == 'direction':
            # 未来N日方向（1:上涨，0:下跌）
            future_return = close.shift(-forecast_days) / close - 1
            target = (future_return > 0).astype(int)
        
        elif target_type == 'volatility':
            # 未来N日波动率
            future_returns = close.pct_change().shift(-forecast_days).rolling(forecast_days).std()
            target = future_returns
        
        else:
            raise ValueError(f"不支持的目标类型: {target_type}")
        
        # 移除最后的NaN值
        target = target.iloc[:-forecast_days] if forecast_days > 0 else target
        
        return target
    
    def select_features(self, 
                       features: pd.DataFrame, 
                       target: pd.Series,
                       method: str = 'importance',
                       top_k: int = 50) -> pd.DataFrame:
        """
        特征选择
        
        Args:
            features: 特征数据
            target: 目标变量
            method: 选择方法 ('importance', 'correlation', 'variance')
            top_k: 选择前K个特征
            
        Returns:
            DataFrame: 选择的特征
        """
        if method == 'importance':
            # 使用树模型计算特征重要性
            from sklearn.ensemble import RandomForestRegressor
            
            # 移除缺失值
            valid_idx = ~target.isna()
            X = features[valid_idx]
            y = target[valid_idx]
            
            if len(X) > 100:
                rf = RandomForestRegressor(n_estimators=100, random_state=42)
                rf.fit(X, y)
                
                importance = pd.Series(rf.feature_importances_, index=X.columns)
                selected_features = importance.nlargest(top_k).index.tolist()
                
                return features[selected_features]
        
        elif method == 'correlation':
            # 基于与目标的相关性选择
            valid_idx = ~target.isna()
            X = features[valid_idx]
            y = target[valid_idx]
            
            correlations = X.apply(lambda col: col.corr(y))
            selected_features = correlations.abs().nlargest(top_k).index.tolist()
            
            return features[selected_features]
        
        elif method == 'variance':
            # 基于方差选择
            variances = features.var()
            selected_features = variances.nlargest(top_k).index.tolist()
            
            return features[selected_features]
        
        # 默认返回所有特征
        return features