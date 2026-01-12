import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
from datetime import datetime, timedelta
from .screening_strategy import ScreeningStrategy, StockScore

class MultiFactorScreener(ScreeningStrategy):
    """多因子筛选器"""
    
    def __init__(self, config: Dict):
        super().__init__(config)
        self.factor_definitions = self._init_factors()
    
    def _init_factors(self) -> Dict[str, Dict]:
        """初始化因子定义"""
        factors = {
            'price_momentum': {
                'name': '价格动量',
                'description': '短期和中期价格动量',
                'indicators': ['1d_return', '5d_return', '20d_return'],
                'positive_direction': True  # 越高越好
            },
            'volume_momentum': {
                'name': '成交量动量',
                'description': '成交量变化和相对成交量',
                'indicators': ['volume_ratio', 'volume_change'],
                'positive_direction': True
            },
            'relative_strength': {
                'name': '相对强度',
                'description': '相对于板块和市场的表现',
                'indicators': ['sector_relative', 'market_relative'],
                'positive_direction': True
            },
            'fundamental': {
                'name': '基本面',
                'description': '盈利能力和估值',
                'indicators': ['roe', 'pe_ratio', 'peg_ratio'],
                'positive_direction': True  # 注意：PE越低越好，这里会特殊处理
            },
            'liquidity': {
                'name': '流动性',
                'description': '成交额和换手率',
                'indicators': ['turnover_rate', 'avg_amount'],
                'positive_direction': True
            },
            'technical': {
                'name': '技术面',
                'description': '技术指标和形态',
                'indicators': ['rsi', 'macd_signal', 'breakout'],
                'positive_direction': True
            }
        }
        return factors
    
    def calculate_scores(self, stock_data: pd.DataFrame, 
                        sector_data: pd.DataFrame) -> List[StockScore]:
        """
        计算多因子分数
        
        Args:
            stock_data: 股票数据，包含各种因子
            sector_data: 板块数据，用于相对强度计算
            
        Returns:
            股票评分列表
        """
        if stock_data.empty:
            return []
        
        # 计算每个因子的原始分数
        factor_scores_df = self._calculate_factor_scores(stock_data, sector_data)
        
        # 计算总分
        total_scores = self._calculate_total_scores(factor_scores_df)
        
        # 创建StockScore对象
        stock_scores = []
        for idx, row in stock_data.iterrows():
            stock_code = row.get('code', str(idx))
            stock_name = row.get('name', '')
            sector = row.get('sector', '')
            
            # 获取因子分数
            factor_scores = {}
            for factor in self.factor_definitions:
                if factor in factor_scores_df.columns:
                    factor_scores[factor] = factor_scores_df.loc[idx, factor]
            
            # 获取总分
            total_score = total_scores.get(stock_code, 0)
            
            # 创建StockScore对象
            stock_score = StockScore(
                stock_code=stock_code,
                stock_name=stock_name,
                total_score=total_score,
                factor_scores=factor_scores,
                sector=sector,
                ranking=0,  # 将在ranking步骤设置
                confidence=0.5  # 将在confidence步骤计算
            )
            
            stock_scores.append(stock_score)
        
        return stock_scores
    
    def _calculate_factor_scores(self, stock_data: pd.DataFrame,
                               sector_data: pd.DataFrame) -> pd.DataFrame:
        """计算各因子分数"""
        factor_scores = pd.DataFrame(index=stock_data.index)
        
        # 价格动量因子
        if 'price_momentum' in self.weights:
            factor_scores['price_momentum'] = self._calculate_price_momentum(stock_data)
        
        # 成交量动量因子
        if 'volume_momentum' in self.weights:
            factor_scores['volume_momentum'] = self._calculate_volume_momentum(stock_data)
        
        # 相对强度因子
        if 'relative_strength' in self.weights:
            factor_scores['relative_strength'] = self._calculate_relative_strength(
                stock_data, sector_data
            )
        
        # 基本面因子
        if 'fundamental' in self.weights:
            factor_scores['fundamental'] = self._calculate_fundamental_score(stock_data)
        
        # 流动性因子
        if 'liquidity' in self.weights:
            factor_scores['liquidity'] = self._calculate_liquidity_score(stock_data)
        
        # 技术面因子
        if 'technical' in self.weights:
            factor_scores['technical'] = self._calculate_technical_score(stock_data)
        
        # 标准化各因子分数
        for column in factor_scores.columns:
            factor_scores[column] = self.normalize_scores(factor_scores[column])
        
        return factor_scores
    
    def _calculate_price_momentum(self, stock_data: pd.DataFrame) -> pd.Series:
        """计算价格动量分数"""
        scores = pd.Series(0.0, index=stock_data.index)
        
        # 1日收益率
        if 'return_1d' in stock_data.columns:
            scores += stock_data['return_1d'] * 0.3
        
        # 5日收益率
        if 'return_5d' in stock_data.columns:
            scores += stock_data['return_5d'] * 0.4
        
        # 20日收益率
        if 'return_20d' in stock_data.columns:
            scores += stock_data['return_20d'] * 0.3
        
        return scores
    
    def _calculate_volume_momentum(self, stock_data: pd.DataFrame) -> pd.Series:
        """计算成交量动量分数"""
        scores = pd.Series(0.0, index=stock_data.index)
        
        # 成交量比率（今日成交量/平均成交量）
        if 'volume_ratio' in stock_data.columns:
            # 成交量比率越高越好，但过高可能有异常
            volume_ratio = stock_data['volume_ratio'].clip(upper=5)  # 限制在5倍以内
            scores += volume_ratio * 0.6
        
        # 成交量变化
        if 'volume_change_pct' in stock_data.columns:
            scores += stock_data['volume_change_pct'] * 0.4
        
        return scores
    
    def _calculate_relative_strength(self, stock_data: pd.DataFrame,
                                   sector_data: pd.DataFrame) -> pd.Series:
        """计算相对强度分数"""
        scores = pd.Series(0.0, index=stock_data.index)
        
        # 相对于板块的表现
        if 'return_5d' in stock_data.columns and 'sector_return_5d' in stock_data.columns:
            sector_relative = stock_data['return_5d'] - stock_data['sector_return_5d']
            scores += sector_relative * 0.6
        
        # 相对于市场的表现
        if 'return_5d' in stock_data.columns and 'market_return_5d' in stock_data.columns:
            market_relative = stock_data['return_5d'] - stock_data['market_return_5d']
            scores += market_relative * 0.4
        
        return scores
    
    def _calculate_fundamental_score(self, stock_data: pd.DataFrame) -> pd.Series:
        """计算基本面分数"""
        scores = pd.Series(0.0, index=stock_data.index)
        
        # ROE（净资产收益率）
        if 'roe' in stock_data.columns:
            roe_score = stock_data['roe'].clip(lower=0, upper=50)  # 限制在0-50%
            scores += (roe_score / 50) * 0.4  # 归一化到0-0.4
        
        # PE比率（市盈率）
        if 'pe_ratio' in stock_data.columns:
            # PE越低越好（对于价值投资），但也不能太低（可能有问题）
            pe = stock_data['pe_ratio']
            # 将PE转换为分数：10-20倍PE得分最高
            pe_score = np.where(
                (pe >= 10) & (pe <= 20), 1.0,
                np.where(pe < 10, pe / 10, 20 / pe)
            )
            scores += pe_score.clip(0, 1) * 0.4
        
        # PEG比率（市盈率相对盈利增长比率）
        if 'peg_ratio' in stock_data.columns:
            # PEG < 1 通常被认为是低估
            peg = stock_data['peg_ratio']
            peg_score = np.where(peg <= 1, 1.0, 1 / peg)
            scores += peg_score.clip(0, 1) * 0.2
        
        return scores * 100  # 转换为0-100分
    
    def _calculate_liquidity_score(self, stock_data: pd.DataFrame) -> pd.Series:
        """计算流动性分数"""
        scores = pd.Series(0.0, index=stock_data.index)
        
        # 换手率
        if 'turnover_rate' in stock_data.columns:
            turnover = stock_data['turnover_rate']
            # 换手率在1%-10%之间比较理想
            turnover_score = np.where(
                (turnover >= 1) & (turnover <= 10), 1.0,
                np.where(turnover < 1, turnover, 10 / turnover)
            )
            scores += turnover_score.clip(0, 1) * 0.5
        
        # 平均成交额
        if 'avg_amount' in stock_data.columns:
            amount = stock_data['avg_amount']
            # 成交额越大越好，但需要归一化
            amount_score = np.log1p(amount) / np.log1p(amount.max() + 1)
            scores += amount_score * 0.5
        
        return scores * 100
    
    def _calculate_technical_score(self, stock_data: pd.DataFrame) -> pd.Series:
        """计算技术面分数"""
        scores = pd.Series(0.0, index=stock_data.index)
        
        # RSI（相对强弱指数）
        if 'rsi' in stock_data.columns:
            rsi = stock_data['rsi']
            # RSI在50-70之间比较理想
            rsi_score = np.where(
                (rsi >= 50) & (rsi <= 70), 1.0,
                np.where(rsi < 50, rsi / 50, (100 - rsi) / 30)
            )
            scores += rsi_score.clip(0, 1) * 0.4
        
        # MACD信号
        if 'macd_signal' in stock_data.columns:
            macd = stock_data['macd_signal']
            # MACD正值表示买入信号
            macd_score = np.where(macd > 0, 1.0, 0.5 + macd / 2)
            scores += macd_score.clip(0, 1) * 0.4
        
        # 突破信号
        if 'is_breakout' in stock_data.columns:
            breakout = stock_data['is_breakout']
            scores += breakout * 0.2
        
        return scores * 100
    
    def _calculate_total_scores(self, factor_scores_df: pd.DataFrame) -> Dict[str, float]:
        """计算总分"""
        total_scores = {}
        
        for idx, row in factor_scores_df.iterrows():
            total_score = 0
            
            for factor, weight in self.weights.items():
                if factor in row:
                    factor_score = row[factor]
                    total_score += factor_score * weight
            
            total_scores[idx] = total_score
        
        return total_scores
    
    def update_factor_weights(self, new_weights: Dict[str, float]):
        """更新因子权重"""
        # 归一化新权重
        total = sum(new_weights.values())
        if total > 0:
            self.weights = {k: v/total for k, v in new_weights.items()}
    
    def get_factor_importance(self, stock_scores: List[StockScore]) -> Dict[str, float]:
        """计算因子重要性"""
        if not stock_scores:
            return {}
        
        # 计算每个因子与总分的相关性
        factor_data = {}
        
        for factor in self.weights.keys():
            factor_scores = []
            total_scores = []
            
            for stock in stock_scores:
                if factor in stock.factor_scores:
                    factor_scores.append(stock.factor_scores[factor])
                    total_scores.append(stock.total_score)
            
            if factor_scores and total_scores:
                # 计算相关系数
                correlation = np.corrcoef(factor_scores, total_scores)[0, 1]
                factor_data[factor] = abs(correlation)  # 取绝对值
        
        # 归一化重要性分数
        if factor_data:
            total = sum(factor_data.values())
            if total > 0:
                factor_data = {k: v/total for k, v in factor_data.items()}
        
        return factor_data
