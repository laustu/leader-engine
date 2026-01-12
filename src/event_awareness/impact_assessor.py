import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Set
import pandas as pd
from dataclasses import dataclass

@dataclass
class ImpactAssessment:
    """影响评估结果"""
    event_id: str
    affected_sectors: List[str]  # 受影响板块
    affected_stocks: List[str]   # 受影响股票
    impact_scores: Dict[str, float]  # 板块->影响分数
    duration_days: int  # 影响持续天数
    peak_impact_day: int  # 最大影响发生日
    confidence: float  # 评估置信度

class ImpactAssessor:
    """影响评估器"""
    
    def __init__(self, config: Dict):
        """
        初始化影响评估器
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.sector_mapping = self._load_sector_mapping()
        self.event_impact_history = self._load_impact_history()
        self._init_impact_rules()
    
    def _load_sector_mapping(self) -> Dict[str, List[str]]:
        """加载板块映射"""
        # 股票代码到板块的映射
        # 这里可以从数据库或文件加载
        # 简化版：使用静态映射
        
        mapping = {
            # 科技板块
            "technology": ["002415", "000063", "600570", "300033", "000977"],
            # 消费板块
            "consumer": ["000858", "600519", "000333", "002304", "600887"],
            # 医药板块
            "healthcare": ["600276", "000538", "300003", "600196", "002422"],
            # 金融板块
            "financial": ["601318", "600036", "000001", "601328", "601988"],
            # 新能源板块
            "new_energy": ["002594", "300750", "601012", "002466", "300014"],
            # 制造板块
            "manufacturing": ["000651", "600690", "000725", "600104", "000338"],
            # 房地产板块
            "real_estate": ["000002", "600048", "001979", "600383", "000656"],
        }
        
        return mapping
    
    def _load_impact_history(self) -> pd.DataFrame:
        """加载历史影响数据"""
        # 这里可以从数据库加载历史事件影响数据
        # 简化版：返回空DataFrame
        return pd.DataFrame()
    
    def _init_impact_rules(self):
        """初始化影响规则"""
        # 事件类型对板块的影响系数
        self.event_sector_impact = {
            # 政策事件
            "policy": {
                "technology": 0.8,
                "new_energy": 0.7,
                "manufacturing": 0.6,
                "financial": 0.3,
                "healthcare": 0.5
            },
            # 财报事件
            "financial_report": {
                "financial": 0.7,
                "technology": 0.6,
                "consumer": 0.5,
                "healthcare": 0.6,
                "manufacturing": 0.5
            },
            # 并购重组
            "merger_acquisition": {
                "financial": 0.6,
                "real_estate": 0.5,
                "manufacturing": 0.4,
                "technology": 0.3
            },
            # 产品新闻
            "product_news": {
                "technology": 0.9,
                "healthcare": 0.7,
                "consumer": 0.5,
                "new_energy": 0.6
            },
            # 行业新闻
            "industry_news": {
                "new_energy": 0.8,
                "technology": 0.7,
                "healthcare": 0.6,
                "manufacturing": 0.5
            },
            # 宏观经济
            "macro_economic": {
                "financial": 0.9,
                "real_estate": 0.7,
                "consumer": 0.6,
                "manufacturing": 0.5
            }
        }
        
        # 情感对影响系数的调整
        self.sentiment_adjustment = {
            "strong_positive": 1.5,
            "positive": 1.2,
            "neutral": 1.0,
            "negative": 0.8,
            "strong_negative": 0.5
        }
    
    def assess_impact(self, event, sentiment_score: float) -> ImpactAssessment:
        """
        评估事件影响
        
        Args:
            event: 事件对象
            sentiment_score: 情感分数
            
        Returns:
            影响评估结果
        """
        # 获取事件情感标签
        sentiment_label = self._get_sentiment_label(sentiment_score)
        
        # 识别受影响板块
        affected_sectors = self._identify_affected_sectors(
            event.event_type, 
            event.entities
        )
        
        # 计算板块影响分数
        impact_scores = self._calculate_sector_impact(
            event.event_type,
            affected_sectors,
            sentiment_label,
            event.confidence
        )
        
        # 识别受影响股票
        affected_stocks = self._identify_affected_stocks(
            affected_sectors,
            event.entities
        )
        
        # 估计影响持续时间和峰值
        duration, peak_day = self._estimate_impact_duration(
            event.event_type,
            sentiment_label,
            impact_scores
        )
        
        # 计算整体置信度
        confidence = self._calculate_assessment_confidence(
            event.confidence,
            len(affected_sectors),
            sentiment_label
        )
        
        return ImpactAssessment(
            event_id=event.event_id,
            affected_sectors=affected_sectors,
            affected_stocks=affected_stocks[:20],  # 限制数量
            impact_scores=impact_scores,
            duration_days=duration,
            peak_impact_day=peak_day,
            confidence=confidence
        )
    
    def _get_sentiment_label(self, sentiment_score: float) -> str:
        """根据情感分数获取标签"""
        if sentiment_score > 0.3:
            return "strong_positive"
        elif sentiment_score > 0.1:
            return "positive"
        elif sentiment_score > -0.1:
            return "neutral"
        elif sentiment_score > -0.3:
            return "negative"
        else:
            return "strong_negative"
    
    def _identify_affected_sectors(self, event_type: str, 
                                 entities: List[str]) -> List[str]:
        """识别受影响板块"""
        # 基于事件类型的默认影响
        if event_type in self.event_sector_impact:
            default_sectors = list(self.event_sector_impact[event_type].keys())
        else:
            default_sectors = []
        
        # 基于实体的额外影响
        entity_based_sectors = self._identify_sectors_from_entities(entities)
        
        # 合并并去重
        all_sectors = list(set(default_sectors + entity_based_sectors))
        
        return all_sectors
    
    def _identify_sectors_from_entities(self, entities: List[str]) -> List[str]:
        """从实体识别板块"""
        sectors = []
        
        # 简化版：基于关键词匹配
        sector_keywords = {
            "technology": ["科技", "软件", "硬件", "互联网", "AI", "人工智能"],
            "consumer": ["消费", "白酒", "食品", "饮料", "零售"],
            "healthcare": ["医药", "医疗", "生物", "健康", "疫苗"],
            "financial": ["银行", "证券", "保险", "金融"],
            "new_energy": ["新能源", "光伏", "风电", "锂电池", "储能"],
            "manufacturing": ["制造", "工业", "机械", "汽车", "家电"],
            "real_estate": ["房地产", "地产", "物业", "建筑"]
        }
        
        for entity in entities:
            for sector, keywords in sector_keywords.items():
                if any(keyword in entity for keyword in keywords):
                    if sector not in sectors:
                        sectors.append(sector)
        
        return sectors
    
    def _calculate_sector_impact(self, event_type: str, 
                               sectors: List[str], 
                               sentiment_label: str,
                               event_confidence: float) -> Dict[str, float]:
        """计算板块影响分数"""
        impact_scores = {}
        
        # 情感调整系数
        sentiment_adj = self.sentiment_adjustment.get(sentiment_label, 1.0)
        
        for sector in sectors:
            # 获取基础影响系数
            if (event_type in self.event_sector_impact and 
                sector in self.event_sector_impact[event_type]):
                base_impact = self.event_sector_impact[event_type][sector]
            else:
                base_impact = 0.5  # 默认值
            
            # 应用情感调整
            adjusted_impact = base_impact * sentiment_adj
            
            # 应用事件置信度调整
            final_impact = adjusted_impact * event_confidence
            
            # 限制在[0, 1]区间
            final_impact = max(0.0, min(1.0, final_impact))
            
            impact_scores[sector] = round(final_impact, 3)
        
        return impact_scores
    
    def _identify_affected_stocks(self, sectors: List[str], 
                                entities: List[str]) -> List[str]:
        """识别受影响股票"""
        stocks = set()
        
        # 从板块映射添加股票
        for sector in sectors:
            if sector in self.sector_mapping:
                stocks.update(self.sector_mapping[sector])
        
        # 从实体中提取股票代码
        for entity in entities:
            # 假设实体中可能包含股票代码
            if len(entity) == 6 and entity.isdigit():
                stocks.add(entity)
        
        return list(stocks)
    
    def _estimate_impact_duration(self, event_type: str, 
                                sentiment_label: str,
                                impact_scores: Dict[str, float]) -> Tuple[int, int]:
        """估计影响持续时间和峰值"""
        # 基于事件类型和影响的默认持续时间
        base_durations = {
            "policy": 5,
            "financial_report": 3,
            "merger_acquisition": 7,
            "product_news": 2,
            "industry_news": 4,
            "macro_economic": 6,
            "management_change": 2,
            "regulatory": 3,
            "other": 1
        }
        
        # 基础持续时间
        duration = base_durations.get(event_type, 1)
        
        # 基于情感调整
        sentiment_adj = {
            "strong_positive": 1.5,
            "positive": 1.2,
            "neutral": 1.0,
            "negative": 1.3,
            "strong_negative": 1.5
        }
        
        duration = int(duration * sentiment_adj.get(sentiment_label, 1.0))
        
        # 基于影响强度调整
        avg_impact = np.mean(list(impact_scores.values())) if impact_scores else 0
        duration = int(duration * (0.5 + avg_impact))
        
        # 峰值通常在第一天
        peak_day = 1
        
        # 确保合理的范围
        duration = max(1, min(duration, 20))
        
        return duration, peak_day
    
    def _calculate_assessment_confidence(self, event_confidence: float,
                                       num_sectors: int,
                                       sentiment_label: str) -> float:
        """计算评估置信度"""
        confidence = event_confidence * 0.6
        
        # 基于受影响板块数量
        sector_confidence = min(num_sectors / 5.0, 1.0) * 0.2
        confidence += sector_confidence
        
        # 基于情感明确性
        sentiment_confidence = {
            "strong_positive": 0.2,
            "positive": 0.1,
            "neutral": 0.0,
            "negative": 0.1,
            "strong_negative": 0.2
        }
        confidence += sentiment_confidence.get(sentiment_label, 0.0)
        
        return min(confidence, 1.0)
    
    def update_impact_history(self, event_id: str, 
                            actual_impact: Dict[str, float]):
        """更新历史影响数据"""
        # 这里可以将实际影响数据保存到数据库
        pass
    
    def get_historical_impact_pattern(self, event_type: str, 
                                    sector: str) -> Dict:
        """获取历史影响模式"""
        # 这里可以从历史数据中分析影响模式
        # 简化版：返回空字典
        return {}
    
    def generate_impact_matrix(self, events: List, 
                             sectors: List[str]) -> pd.DataFrame:
        """生成影响矩阵"""
        matrix_data = []
        
        for event in events:
            # 获取影响评估
            assessment = self.assess_impact(event, event.sentiment_score)
            
            row = {'event_id': event.event_id, 'event_type': event.event_type}
            
            # 为每个板块添加影响分数
            for sector in sectors:
                row[sector] = assessment.impact_scores.get(sector, 0.0)
            
            matrix_data.append(row)
        
        df = pd.DataFrame(matrix_data)
        
        # 设置event_id为索引
        if not df.empty:
            df.set_index('event_id', inplace=True)
        
        return df
