"""
板块识别器 - 识别和分类板块
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Set, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


@dataclass
class Sector:
    """板块数据类"""
    code: str
    name: str
    stocks: List[str]
    weight: float = 0.0
    momentum_score: float = 0.0


class SectorIdentifier:
    """板块识别器"""
    
    def __init__(self, sector_definitions: Optional[Dict] = None):
        """
        初始化板块识别器
        
        Args:
            sector_definitions: 板块定义字典
        """
        self.sector_definitions = sector_definitions or self._load_default_definitions()
        self.sectors: Dict[str, Sector] = {}
        
        # 初始化板块对象
        self._initialize_sectors()
    
    def _load_default_definitions(self) -> Dict:
        """加载默认板块定义"""
        return {
            'new_energy': {
                'name': '新能源',
                'keywords': ['新能源', '光伏', '风电', '锂电池', '储能', '氢能'],
                'stocks': ['300750', '002594', '300014']  # 示例股票
            },
            'technology': {
                'name': '科技',
                'keywords': ['半导体', '芯片', '5G', '人工智能', '软件', '云计算'],
                'stocks': ['603501', '002475', '000977']
            },
            'consumption': {
                'name': '消费',
                'keywords': ['白酒', '食品', '饮料', '家电', '零售', '旅游'],
                'stocks': ['600519', '000858', '000333']
            },
            'medicine': {
                'name': '医药',
                'keywords': ['医药', '医疗', '生物', '疫苗', '创新药'],
                'stocks': ['600276', '300347', '002821']
            },
            'finance': {
                'name': '金融',
                'keywords': ['银行', '保险', '证券', '信托', '金融科技'],
                'stocks': ['600036', '601318', '600030']
            },
            'real_estate': {
                'name': '房地产',
                'keywords': ['房地产', '物业', '建筑', '建材'],
                'stocks': ['000002', '001979', '000671']
            },
            'resources': {
                'name': '资源',
                'keywords': ['煤炭', '钢铁', '有色', '化工', '石油'],
                'stocks': ['601088', '000630', '600028']
            },
            'manufacturing': {
                'name': '高端制造',
                'keywords': ['制造', '机械', '设备', '工业', '自动化'],
                'stocks': ['601766', '000425', '600031']
            }
        }
    
    def _initialize_sectors(self):
        """初始化板块对象"""
        for sector_code, definition in self.sector_definitions.items():
            sector = Sector(
                code=sector_code,
                name=definition['name'],
                stocks=definition.get('stocks', []),
                weight=0.0,
                momentum_score=0.0
            )
            self.sectors[sector_code] = sector
    
    def identify_sector_for_stock(self, 
                                 stock_code: str, 
                                 stock_name: str,
                                 industry: Optional[str] = None) -> List[str]:
        """
        识别股票所属板块
        
        Args:
            stock_code: 股票代码
            stock_name: 股票名称
            industry: 所属行业
            
        Returns:
            List[str]: 所属板块代码列表
        """
        matched_sectors = []
        text_to_check = stock_name + (industry if industry else "")
        
        for sector_code, definition in self.sector_definitions.items():
            # 检查股票是否在预定义列表中
            if stock_code in definition.get('stocks', []):
                matched_sectors.append(sector_code)
                continue
            
            # 检查关键词匹配
            keywords = definition.get('keywords', [])
            for keyword in keywords:
                if keyword in text_to_check:
                    matched_sectors.append(sector_code)
                    break
        
        return list(set(matched_sectors))  # 去重
    
    def create_sector_portfolio(self, 
                               stock_data: pd.DataFrame,
                               include_benchmark: bool = True) -> Dict[str, pd.DataFrame]:
        """
        创建板块投资组合
        
        Args:
            stock_data: 股票数据DataFrame
            include_benchmark: 是否包含基准组合
            
        Returns:
            Dict[str, DataFrame]: 各板块成分股数据
        """
        sector_portfolios = {}
        
        for sector_code, sector in self.sectors.items():
            # 获取板块成分股
            sector_stocks = sector.stocks
            
            # 过滤出在stock_data中的股票
            available_stocks = [
                stock for stock in sector_stocks 
                if stock in stock_data.columns
            ]
            
            if available_stocks:
                sector_data = stock_data[available_stocks].copy()
                sector_portfolios[sector_code] = sector_data
        
        # 创建基准组合（等权重）
        if include_benchmark and sector_portfolios:
            all_stocks = []
            for sector_data in sector_portfolios.values():
                all_stocks.extend(sector_data.columns.tolist())
            
            all_stocks = list(set(all_stocks))
            if all_stocks:
                benchmark_data = stock_data[all_stocks].copy()
                sector_portfolios['benchmark'] = benchmark_data
        
        return sector_portfolios
    
    def calculate_sector_weights(self,
                                stock_data: pd.DataFrame,
                                method: str = 'market_cap') -> Dict[str, float]:
        """
        计算板块权重
        
        Args:
            stock_data: 股票数据
            method: 权重计算方法 ('market_cap', 'equal', 'momentum')
            
        Returns:
            Dict[str, float]: 板块权重
        """
        sector_weights = {}
        total_weight = 0
        
        for sector_code, sector in self.sectors.items():
            sector_stocks = [
                stock for stock in sector.stocks 
                if stock in stock_data.columns
            ]
            
            if not sector_stocks:
                continue
            
            if method == 'market_cap':
                # 基于市值计算权重（这里用价格近似）
                weights = []
                for stock in sector_stocks:
                    if stock in stock_data.columns:
                        recent_price = stock_data[stock].iloc[-1]
                        # 简化处理，实际应使用市值数据
                        weights.append(recent_price)
                
                sector_weight = sum(weights)
                
            elif method == 'equal':
                # 等权重
                sector_weight = len(sector_stocks)
                
            elif method == 'momentum':
                # 基于动量计算权重
                momentum_scores = []
                for stock in sector_stocks:
                    if stock in stock_data.columns:
                        returns = stock_data[stock].pct_change(20)
                        momentum = returns.iloc[-1] if not returns.empty else 0
                        momentum_scores.append(max(momentum, 0))
                
                sector_weight = sum(momentum_scores)
            
            else:
                raise ValueError(f"不支持的权重计算方法: {method}")
            
            sector_weights[sector_code] = sector_weight
            total_weight += sector_weight
        
        # 归一化权重
        if total_weight > 0:
            for sector_code in sector_weights:
                sector_weights[sector_code] /= total_weight
        
        return sector_weights
    
    def identify_leading_sectors(self,
                                sector_returns: Dict[str, float],
                                min_relative_strength: float = 0.02,
                                min_momentum: float = 0.05) -> List[Tuple[str, float]]:
        """
        识别领涨板块
        
        Args:
            sector_returns: 板块收益率字典
            min_relative_strength: 最小相对强度
            min_momentum: 最小动量
            
        Returns:
            List[Tuple[str, float]]: 领涨板块及得分
        """
        leading_sectors = []
        
        # 计算平均收益率作为基准
        all_returns = list(sector_returns.values())
        if not all_returns:
            return leading_sectors
        
        avg_return = np.mean(all_returns)
        
        for sector, return_rate in sector_returns.items():
            # 相对强度
            relative_strength = return_rate - avg_return
            
            # 动量得分
            momentum_score = return_rate
            
            # 判断是否为领涨板块
            if (relative_strength >= min_relative_strength and 
                momentum_score >= min_momentum):
                
                # 综合得分
                composite_score = (
                    0.6 * momentum_score + 
                    0.4 * relative_strength
                )
                
                leading_sectors.append((sector, composite_score))
        
        # 按得分排序
        leading_sectors.sort(key=lambda x: x[1], reverse=True)
        
        return leading_sectors
    
    def analyze_sector_correlation(self,
                                  sector_returns: Dict[str, pd.Series],
                                  window: int = 60) -> pd.DataFrame:
        """
        分析板块相关性
        
        Args:
            sector_returns: 板块收益率序列
            window: 计算窗口
            
        Returns:
            DataFrame: 相关性矩阵
        """
        # 转换为DataFrame
        returns_df = pd.DataFrame(sector_returns)
        
        if len(returns_df) < window:
            window = len(returns_df)
        
        # 计算滚动相关性
        recent_returns = returns_df.iloc[-window:]
        correlation_matrix = recent_returns.corr()
        
        return correlation_matrix
    
    def detect_sector_rotation_pattern(self,
                                      sector_returns: Dict[str, pd.Series],
                                      lookback_days: int = 30) -> Dict:
        """
        检测板块轮动模式
        
        Args:
            sector_returns: 板块收益率序列
            lookback_days: 回溯天数
            
        Returns:
            Dict: 轮动模式分析结果
        """
        rotation_pattern = {
            'leading_sectors': [],
            'lagging_sectors': [],
            'rotation_speed': 0.0,
            'rotation_direction': 'unknown'
        }
        
        # 计算短期和长期表现
        short_term_perf = {}
        long_term_perf = {}
        
        for sector, returns in sector_returns.items():
            if len(returns) >= lookback_days:
                short_term = returns.tail(5).mean()  # 最近5天
                long_term = returns.tail(lookback_days).mean()  # 最近N天
                
                short_term_perf[sector] = short_term
                long_term_perf[sector] = long_term
        
        if not short_term_perf:
            return rotation_pattern
        
        # 识别领涨和落后板块
        avg_short_term = np.mean(list(short_term_perf.values()))
        
        for sector, perf in short_term_perf.items():
            if perf > avg_short_term:
                rotation_pattern['leading_sectors'].append(sector)
            else:
                rotation_pattern['lagging_sectors'].append(sector)
        
        # 计算轮动速度（短期排名与长期排名的差异）
        short_term_rank = sorted(short_term_perf.items(), 
                                key=lambda x: x[1], reverse=True)
        long_term_rank = sorted(long_term_perf.items(),
                               key=lambda x: x[1], reverse=True)
        
        rank_changes = []
        for i, (sector_short, _) in enumerate(short_term_rank):
            long_term_idx = next((j for j, (sector_long, _) 
                                in enumerate(long_term_rank) 
                                if sector_long == sector_short), None)
            if long_term_idx is not None:
                rank_change = abs(i - long_term_idx)
                rank_changes.append(rank_change)
        
        if rank_changes:
            rotation_pattern['rotation_speed'] = np.mean(rank_changes)
        
        # 判断轮动方向
        if len(rotation_pattern['leading_sectors']) > 0:
            # 检查领涨板块是否发生变化
            historical_leaders = self._get_historical_leaders(sector_returns)
            if historical_leaders:
                current_leaders = set(rotation_pattern['leading_sectors'][:3])
                previous_leaders = set(historical_leaders)
                
                if current_leaders != previous_leaders:
                    rotation_pattern['rotation_direction'] = 'changing'
                else:
                    rotation_pattern['rotation_direction'] = 'consolidating'
        
        return rotation_pattern
    
    def _get_historical_leaders(self,
                               sector_returns: Dict[str, pd.Series],
                               days_ago: int = 10) -> List[str]:
        """获取历史领涨板块"""
        historical_leaders = []
        
        for sector, returns in sector_returns.items():
            if len(returns) >= days_ago:
                # 计算days_ago前的表现
                past_perf = returns.iloc[-days_ago:-days_ago+5].mean()
                historical_leaders.append((sector, past_perf))
        
        # 按表现排序，取前三名
        historical_leaders.sort(key=lambda x: x[1], reverse=True)
        leaders = [sector for sector, _ in historical_leaders[:3]]
        
        return leaders
