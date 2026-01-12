import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional
import json
import re
from dataclasses import dataclass
from enum import Enum

@dataclass
class MarketEvent:
    """市场事件数据类"""
    event_id: str
    event_type: str
    content: str
    source: str
    publish_time: datetime
    entities: List[str]
    sentiment_score: float
    confidence: float
    impact_sectors: List[str]
    impact_score: float
    is_verified: bool = False
    
class EventType(Enum):
    """事件类型枚举"""
    POLICY = "policy"  # 政策
    FINANCIAL_REPORT = "financial_report"  # 财报
    MERGER_ACQUISITION = "merger_acquisition"  # 并购重组
    PRODUCT_NEWS = "product_news"  # 产品新闻
    MANAGEMENT_CHANGE = "management_change"  # 管理层变动
    INDUSTRY_NEWS = "industry_news"  # 行业新闻
    MACRO_ECONOMIC = "macro_economic"  # 宏观经济
    REGULATORY = "regulatory"  # 监管
    OTHER = "other"

class EventDetector:
    """事件检测器"""
    
    def __init__(self, config: Dict):
        """
        初始化事件检测器
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.keywords = self._load_keywords()
        self.patterns = self._compile_patterns()
        
    def _load_keywords(self) -> Dict[str, List[str]]:
        """加载事件关键词"""
        # 这里可以从配置文件或数据库加载
        keywords = {
            EventType.POLICY.value: [
                "政策", "规划", "指导意见", "实施方案", "扶持", "补贴",
                "十四五", "碳中和", "碳达峰", "新基建", "数字经济"
            ],
            EventType.FINANCIAL_REPORT.value: [
                "财报", "业绩预告", "年报", "季报", "净利润", "营收",
                "业绩大增", "业绩暴增", "业绩预增", "扭亏为盈"
            ],
            EventType.MERGER_ACQUISITION.value: [
                "并购", "收购", "重组", "资产注入", "借壳上市",
                "重大资产重组", "股权转让", "定增"
            ],
            EventType.PRODUCT_NEWS.value: [
                "新品发布", "技术创新", "专利", "研发成功", "临床试验",
                "获批", "认证", "订单", "中标"
            ],
            EventType.MANAGEMENT_CHANGE.value: [
                "董事长", "总经理", "董秘", "高管", "辞职", "变更",
                "换届", "减持", "增持", "回购"
            ],
            EventType.INDUSTRY_NEWS.value: [
                "行业", "产业链", "上下游", "产能", "涨价", "降价",
                "供需", "缺口", "景气度"
            ],
            EventType.MACRO_ECONOMIC.value: [
                "GDP", "CPI", "PPI", "PMI", "货币政策", "财政政策",
                "利率", "存款准备金", "汇率"
            ],
            EventType.REGULATORY.value: [
                "监管", "问询函", "警示函", "立案调查", "处罚",
                "ST", "*ST", "退市风险"
            ]
        }
        return keywords
    
    def _compile_patterns(self) -> Dict:
        """编译正则表达式模式"""
        patterns = {
            'company': re.compile(r'([\u4e00-\u9fa5]{2,8}?(?:股份|集团|有限|科技|证券|银行|保险))'),
            'stock_code': re.compile(r'(\d{6})\.(?:SH|SZ|BJ)'),
            'percentage': re.compile(r'(\d+\.?\d*%)'),
            'date': re.compile(r'(\d{4}年\d{1,2}月\d{1,2}日|\d{4}-\d{1,2}-\d{1,2})'),
            'money': re.compile(r'([￥$]?\d+(?:\.\d+)?[万亿]?元)'),
        }
        return patterns
    
    def detect_events(self, news_data: List[Dict]) -> List[MarketEvent]:
        """
        从新闻数据中检测事件
        
        Args:
            news_data: 新闻数据列表，每个元素包含title, content, source, publish_time等
            
        Returns:
            检测到的事件列表
        """
        events = []
        
        for news in news_data:
            # 合并标题和内容进行检测
            text = news.get('title', '') + ' ' + news.get('content', '')
            
            # 提取实体
            entities = self._extract_entities(text)
            
            # 分类事件类型
            event_type = self._classify_event_type(text)
            
            # 计算事件重要性
            importance = self._calculate_importance(news, event_type, entities)
            
            # 生成事件ID
            event_id = self._generate_event_id(news, event_type)
            
            # 创建事件对象
            event = MarketEvent(
                event_id=event_id,
                event_type=event_type,
                content=text[:500],  # 截取前500字符
                source=news.get('source', 'unknown'),
                publish_time=news.get('publish_time', datetime.now()),
                entities=entities,
                sentiment_score=0.0,  # 将由情感分析模块填充
                confidence=importance,
                impact_sectors=[],
                impact_score=0.0
            )
            
            events.append(event)
        
        return events
    
    def _extract_entities(self, text: str) -> List[str]:
        """提取文本中的实体"""
        entities = []
        
        # 提取公司名
        companies = self.patterns['company'].findall(text)
        entities.extend(companies)
        
        # 提取股票代码
        stock_codes = self.patterns['stock_code'].findall(text)
        entities.extend(stock_codes)
        
        # 去重
        return list(set(entities))
    
    def _classify_event_type(self, text: str) -> str:
        """分类事件类型"""
        text_lower = text.lower()
        
        max_score = 0
        detected_type = EventType.OTHER.value
        
        for event_type, keywords in self.keywords.items():
            score = 0
            for keyword in keywords:
                if keyword in text_lower:
                    score += 1
                    # 如果包含多个关键词，加分
                    if text_lower.count(keyword) > 1:
                        score += 0.5
            
            if score > max_score:
                max_score = score
                detected_type = event_type
        
        return detected_type
    
    def _calculate_importance(self, news: Dict, event_type: str, entities: List[str]) -> float:
        """计算事件重要性"""
        importance = 0.0
        
        # 1. 来源权重
        source_weights = {
            '政府网站': 1.0,
            '证监会': 1.0,
            '交易所': 0.9,
            '官方公告': 0.9,
            '主流媒体': 0.8,
            '财经媒体': 0.7,
            '自媒体': 0.5,
            'unknown': 0.3
        }
        source = news.get('source', 'unknown')
        importance += source_weights.get(source, 0.5) * 0.3
        
        # 2. 事件类型权重
        type_weights = {
            EventType.POLICY.value: 0.9,
            EventType.REGULATORY.value: 0.8,
            EventType.MACRO_ECONOMIC.value: 0.8,
            EventType.FINANCIAL_REPORT.value: 0.7,
            EventType.MERGER_ACQUISITION.value: 0.7,
            EventType.PRODUCT_NEWS.value: 0.6,
            EventType.INDUSTRY_NEWS.value: 0.6,
            EventType.MANAGEMENT_CHANGE.value: 0.5,
            EventType.OTHER.value: 0.3
        }
        importance += type_weights.get(event_type, 0.5) * 0.3
        
        # 3. 实体数量权重
        entity_weight = min(len(entities) / 10.0, 1.0)  # 最多10个实体
        importance += entity_weight * 0.2
        
        # 4. 文本长度权重（表示信息丰富度）
        content = news.get('content', '')
        length_weight = min(len(content) / 2000.0, 1.0)  # 2000字为上限
        importance += length_weight * 0.2
        
        return min(importance, 1.0)
    
    def _generate_event_id(self, news: Dict, event_type: str) -> str:
        """生成唯一事件ID"""
        timestamp = news.get('publish_time', datetime.now()).strftime('%Y%m%d%H%M%S')
        source_hash = hash(news.get('source', 'unknown')) % 10000
        content_hash = hash(news.get('title', '')[:50]) % 10000
        
        return f"{event_type}_{timestamp}_{abs(source_hash)}_{abs(content_hash)}"
    
    def filter_events(self, events: List[MarketEvent], 
                     min_confidence: float = 0.5) -> List[MarketEvent]:
        """过滤低置信度事件"""
        return [e for e in events if e.confidence >= min_confidence]
    
    def group_similar_events(self, events: List[MarketEvent], 
                           time_window_hours: int = 24) -> List[List[MarketEvent]]:
        """将相似事件分组"""
        if not events:
            return []
        
        # 按时间排序
        sorted_events = sorted(events, key=lambda x: x.publish_time)
        
        groups = []
        current_group = [sorted_events[0]]
        
        for i in range(1, len(sorted_events)):
            prev_event = sorted_events[i-1]
            current_event = sorted_events[i]
            
            # 检查时间间隔
            time_diff = (current_event.publish_time - prev_event.publish_time).total_seconds() / 3600
            
            # 检查事件相似性
            is_similar = self._are_events_similar(prev_event, current_event)
            
            if time_diff <= time_window_hours and is_similar:
                current_group.append(current_event)
            else:
                groups.append(current_group)
                current_group = [current_event]
        
        if current_group:
            groups.append(current_group)
        
        return groups
    
    def _are_events_similar(self, event1: MarketEvent, event2: MarketEvent) -> bool:
        """判断两个事件是否相似"""
        # 检查事件类型
        if event1.event_type != event2.event_type:
            return False
        
        # 检查实体重叠
        common_entities = set(event1.entities) & set(event2.entities)
        if len(common_entities) >= 1:
            return True
        
        # 检查内容相似性（简单版本）
        content1 = event1.content[:100]
        content2 = event2.content[:100]
        similarity = self._calculate_text_similarity(content1, content2)
        
        return similarity > 0.6
    
    def _calculate_text_similarity(self, text1: str, text2: str) -> float:
        """计算文本相似度（简单版）"""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1 & words2
        union = words1 | words2
        
        return len(intersection) / len(union)
