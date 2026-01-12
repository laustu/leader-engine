import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass
import json

@dataclass
class LeaderStock:
    """龙头股数据类"""
    stock_code: str
    stock_name: str
    sector: str
    total_score: float
    ranking: int
    confidence: float
    screening_method: str
    features: Dict[str, float]
    analysis_date: datetime

class ScoringSystem:
    """龙头股打分系统"""
    
    def __init__(self, config: Dict):
        """
        初始化打分系统
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.screeners = self._init_screeners()
        self.weights = self.config.get('screener_weights', {'multi_factor': 0.7, 'ml': 0.3})
        
    def _init_screeners(self) -> Dict:
        """初始化筛选器"""
        from .multi_factor_screener import MultiFactorScreener
        from .ml_screener import MLScreener
        
        screeners = {
            'multi_factor': MultiFactorScreener(self.config),
            'ml': MLScreener(self.config)
        }
        
        return screeners
    
    def screen_leaders(self, stock_data: pd.DataFrame, 
                      sector_data: pd.DataFrame,
                      top_n: int = 20) -> List[LeaderStock]:
        """
        筛选龙头股
        
        Args:
            stock_data: 股票数据
            sector_data: 板块数据
            top_n: 返回前N名
            
        Returns:
            龙头股列表
        """
        all_scores = []
        
        # 使用每个筛选器计算分数
        for screener_name, screener in self.screeners.items():
            if screener_name in self.weights and self.weights[screener_name] > 0:
                scores = screener.calculate_scores(stock_data, sector_data)
                all_scores.append((screener_name, scores))
        
        # 融合各筛选器的结果
        if not all_scores:
            return []
        
        if len(all_scores) == 1:
            # 只有一个筛选器
            screener_name, scores = all_scores[0]
            final_scores = self._convert_to_leader_stocks(scores, screener_name)
        else:
            # 多个筛选器融合
            final_scores = self._fuse_scores(all_scores)
        
        # 排序和筛选
        final_scores.sort(key=lambda x: x.total_score, reverse=True)
        
        # 取前N名
        leaders = final_scores[:top_n]
        
        # 更新排名
        for i, leader in enumerate(leaders):
            leader.ranking = i + 1
        
        return leaders
    
    def _convert_to_leader_stocks(self, scores, screener_name: str) -> List[LeaderStock]:
        """转换分数为龙头股对象"""
        leaders = []
        
        for score in scores:
            leader = LeaderStock(
                stock_code=score.stock_code,
                stock_name=score.stock_name,
                sector=score.sector,
                total_score=score.total_score,
                ranking=score.ranking,
                confidence=score.confidence,
                screening_method=screener_name,
                features=score.factor_scores,
                analysis_date=datetime.now()
            )
            leaders.append(leader)
        
        return leaders
    
    def _fuse_scores(self, all_scores: List[Tuple[str, List]]) -> List[LeaderStock]:
        """融合多个筛选器的分数"""
        # 收集所有股票的分数
        stock_scores = {}  # stock_code -> {screener: score, ...}
        
        for screener_name, scores in all_scores:
            weight = self.weights.get(screener_name, 0)
            
            for score in scores:
                stock_code = score.stock_code
                
                if stock_code not in stock_scores:
                    stock_scores[stock_code] = {
                        'stock_name': score.stock_name,
                        'sector': score.sector,
                        'scores': {},
                        'features': score.factor_scores,
                        'confidences': {}
                    }
                
                # 记录分数和置信度
                stock_scores[stock_code]['scores'][screener_name] = score.total_score
                stock_scores[stock_code]['confidences'][screener_name] = score.confidence
        
        # 计算加权平均分数
        leaders = []
        
        for stock_code, data in stock_scores.items():
            # 计算加权平均分
            weighted_score = 0
            total_weight = 0
            
            for screener_name, score in data['scores'].items():
                weight = self.weights.get(screener_name, 0)
                weighted_score += score * weight
                total_weight += weight
            
            if total_weight > 0:
                final_score = weighted_score / total_weight
            else:
                final_score = np.mean(list(data['scores'].values())) if data['scores'] else 0
            
            # 计算平均置信度
            avg_confidence = np.mean(list(data['confidences'].values())) if data['confidences'] else 0.5
            
            # 创建LeaderStock对象
            leader = LeaderStock(
                stock_code=stock_code,
                stock_name=data['stock_name'],
                sector=data['sector'],
                total_score=final_score,
                ranking=0,
                confidence=avg_confidence,
                screening_method='ensemble',
                features=data['features'],
                analysis_date=datetime.now()
            )
            
            leaders.append(leader)
        
        return leaders
    
    def analyze_sectors(self, leaders: List[LeaderStock]) -> Dict[str, Dict]:
        """分析板块分布"""
        sector_analysis = {}
        
        for leader in leaders:
            sector = leader.sector
            
            if sector not in sector_analysis:
                sector_analysis[sector] = {
                    'count': 0,
                    'avg_score': 0,
                    'top_stocks': [],
                    'total_score': 0
                }
            
            sector_data = sector_analysis[sector]
            sector_data['count'] += 1
            sector_data['total_score'] += leader.total_score
            sector_data['top_stocks'].append({
                'code': leader.stock_code,
                'name': leader.stock_name,
                'score': leader.total_score,
                'ranking': leader.ranking
            })
        
        # 计算平均分
        for sector, data in sector_analysis.items():
            if data['count'] > 0:
                data['avg_score'] = data['total_score'] / data['count']
            
            # 按分数排序股票
            data['top_stocks'].sort(key=lambda x: x['score'], reverse=True)
            data['top_stocks'] = data['top_stocks'][:5]  # 保留前5名
        
        return sector_analysis
    
    def generate_report(self, leaders: List[LeaderStock], 
                       sector_analysis: Dict[str, Dict]) -> Dict:
        """生成报告"""
        report = {
            'timestamp': datetime.now().isoformat(),
            'total_analyzed': len(leaders),
            'top_leaders': [],
            'sector_distribution': [],
            'summary': {}
        }
        
        # 添加龙头股信息
        for leader in leaders[:10]:  # 前10名
            report['top_leaders'].append({
                'ranking': leader.ranking,
                'code': leader.stock_code,
                'name': leader.stock_name,
                'sector': leader.sector,
                'score': round(leader.total_score, 2),
                'confidence': round(leader.confidence, 3),
                'method': leader.screening_method
            })
        
        # 添加板块分布
        for sector, data in sector_analysis.items():
            report['sector_distribution'].append({
                'sector': sector,
                'count': data['count'],
                'avg_score': round(data['avg_score'], 2),
                'top_stock': data['top_stocks'][0]['name'] if data['top_stocks'] else None
            })
        
        # 添加总结
        if leaders:
            report['summary'] = {
                'avg_score': round(np.mean([l.total_score for l in leaders]), 2),
                'max_score': round(max(l.total_score for l in leaders), 2),
                'min_score': round(min(l.total_score for l in leaders), 2),
                'avg_confidence': round(np.mean([l.confidence for l in leaders]), 3),
                'top_sector': max(sector_analysis.items(), 
                                 key=lambda x: x[1]['count'])[0] if sector_analysis else None
            }
        
        return report
    
    def save_results(self, leaders: List[LeaderStock], 
                    filepath: str, format: str = 'json'):
        """保存结果"""
        data = []
        
        for leader in leaders:
            leader_dict = {
                'stock_code': leader.stock_code,
                'stock_name': leader.stock_name,
                'sector': leader.sector,
                'total_score': leader.total_score,
                'ranking': leader.ranking,
                'confidence': leader.confidence,
                'screening_method': leader.screening_method,
                'analysis_date': leader.analysis_date.isoformat(),
                'features': leader.features
            }
            data.append(leader_dict)
        
        if format == 'json':
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        elif format == 'csv':
            df = pd.DataFrame(data)
            df.to_csv(filepath, index=False, encoding='utf-8-sig')
        else:
            raise ValueError(f"不支持的格式: {format}")
    
    def update_weights(self, performance_data: Dict[str, float]):
        """基于性能更新权重"""
        # 根据各筛选器的历史性能调整权重
        if not performance_data:
            return
        
        total_performance = sum(performance_data.values())
        
        if total_performance > 0:
            new_weights = {}
            for screener, perf in performance_data.items():
                if screener in self.weights:
                    new_weights[screener] = perf / total_performance
            
            # 平滑更新
            alpha = 0.3  # 学习率
            for screener in self.weights:
                if screener in new_weights:
                    self.weights[screener] = (1 - alpha) * self.weights[screener] + alpha * new_weights[screener]
            
            # 确保权重和为1
            total = sum(self.weights.values())
            if total > 0:
                self.weights = {k: v/total for k, v in self.weights.items()}
                