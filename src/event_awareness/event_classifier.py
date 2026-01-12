import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass
from enum import Enum
import pickle

class EventCategory(Enum):
    """事件分类枚举"""
    # 按影响范围分类
    MACRO = "macro"  # 宏观
    INDUSTRY = "industry"  # 行业
    COMPANY = "company"  # 公司
    
    # 按影响性质分类
    POSITIVE = "positive"  # 正面
    NEGATIVE = "negative"  # 负面
    NEUTRAL = "neutral"  # 中性
    
    # 按时效性分类
    URGENT = "urgent"  # 紧急
    IMPORTANT = "important"  # 重要
    GENERAL = "general"  # 一般

@dataclass
class EventClassification:
    """事件分类结果"""
    primary_category: str
    secondary_categories: List[str]
    confidence: float
    tags: List[str]

class EventClassifier:
    """事件分类器"""
    
    def __init__(self, config: Dict):
        """
        初始化事件分类器
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.classifier_model = None
        self._init_classifier()
        self._init_rules()
    
    def _init_classifier(self):
        """初始化分类模型"""
        model_path = self.config.get('classifier_model_path')
        if model_path:
            try:
                with open(model_path, 'rb') as f:
                    self.classifier_model = pickle.load(f)
                print(f"已加载分类模型: {model_path}")
            except Exception as e:
                print(f"加载分类模型失败: {e}, 使用规则分类")
        else:
            print("使用基于规则的事件分类")
    
    def _init_rules(self):
        """初始化分类规则"""
        # 分类关键词
        self.category_keywords = {
            EventCategory.MACRO.value: [
                "GDP", "CPI", "PPI", "PMI", "货币政策", "财政政策",
                "利率", "存款准备金率", "汇率", "通胀", "通缩",
                "经济数据", "宏观经济", "央行", "财政部"
            ],
            EventCategory.INDUSTRY.value: [
                "行业", "产业", "产业链", "上下游", "产能",
                "供需", "景气度", "周期", "政策扶持", "行业标准",
                "监管政策", "技术突破", "市场格局"
            ],
            EventCategory.COMPANY.value: [
                "公司", "企业", "上市公司", "财报", "业绩",
                "公告", "董事会", "股东大会", "高管", "股东",
                "股权", "重组", "并购", "定增", "回购"
            ]
        }
        
        # 影响性质关键词
        self.sentiment_keywords = {
            EventCategory.POSITIVE.value: [
                "增长", "提升", "改善", "利好", "机会",
                "突破", "创新", "领先", "优势", "超预期"
            ],
            EventCategory.NEGATIVE.value: [
                "下降", "下滑", "恶化", "利空", "风险",
                "挑战", "困难", "问题", "亏损", "不及预期"
            ],
            EventCategory.NEUTRAL.value: [
                "公告", "通知", "说明", "报告", "数据",
                "统计", "分析", "研究", "观点", "评论"
            ]
        }
        
        # 时效性关键词
        self.urgency_keywords = {
            EventCategory.URGENT.value: [
                "紧急", "立即", "马上", "即刻", "突发",
                "重大", "重要", "警报", "警告", "风险提示"
            ],
            EventCategory.IMPORTANT.value: [
                "重要", "关键", "核心", "主要", "重大",
                "战略", "规划", "计划", "方案", "指导意见"
            ],
            EventCategory.GENERAL.value: [
                "一般", "普通", "常规", "日常", "月度",
                "季度", "年度", "定期", "例行", "通常"
            ]
        }
    
    def classify(self, event_text: str, event_type: str = None) -> EventClassification:
        """
        分类事件
        
        Args:
            event_text: 事件文本
            event_type: 事件类型（可选）
            
        Returns:
            事件分类结果
        """
        if self.classifier_model is not None:
            return self._classify_with_model(event_text)
        else:
            return self._classify_with_rules(event_text, event_type)
    
    def _classify_with_model(self, event_text: str) -> EventClassification:
        """使用模型分类"""
        # 这里可以实现基于机器学习模型的分类
        # 简化版：调用规则分类
        return self._classify_with_rules(event_text)
    
    def _classify_with_rules(self, event_text: str, event_type: str = None) -> EventClassification:
        """使用规则分类"""
        text_lower = event_text.lower()
        
        # 1. 确定主要分类
        primary_category = self._determine_primary_category(text_lower)
        
        # 2. 确定次要分类
        secondary_categories = self._determine_secondary_categories(text_lower)
        
        # 3. 确定情感分类
        sentiment_category = self._determine_sentiment_category(text_lower)
        
        # 4. 确定时效性分类
        urgency_category = self._determine_urgency_category(text_lower)
        
        # 合并分类
        all_categories = [primary_category, sentiment_category, urgency_category]
        all_categories = [c for c in all_categories if c is not None]
        
        # 生成标签
        tags = self._generate_tags(text_lower, event_type)
        
        # 计算置信度
        confidence = self._calculate_classification_confidence(
            text_lower, primary_category, all_categories
        )
        
        return EventClassification(
            primary_category=primary_category,
            secondary_categories=all_categories[1:],  # 主要分类之外的作为次要
            confidence=confidence,
            tags=tags
        )
    
    def _determine_primary_category(self, text: str) -> str:
        """确定主要分类"""
        scores = {}
        
        for category, keywords in self.category_keywords.items():
            score = 0
            for keyword in keywords:
                if keyword in text:
                    score += 1
                    # 多次出现加分
                    score += text.count(keyword) * 0.5
            
            scores[category] = score
        
        # 返回得分最高的分类
        if scores:
            return max(scores.items(), key=lambda x: x[1])[0]
        else:
            return EventCategory.COMPANY.value
    
    def _determine_secondary_categories(self, text: str) -> List[str]:
        """确定次要分类"""
        categories = []
        
        # 检查是否包含多个分类的关键词
        for category, keywords in self.category_keywords.items():
            for keyword in keywords:
                if keyword in text:
                    if category not in categories:
                        categories.append(category)
                    break  # 每个分类只需找到一个关键词
        
        return categories
    
    def _determine_sentiment_category(self, text: str) -> str:
        """确定情感分类"""
        positive_score = sum(text.count(kw) for kw in self.sentiment_keywords[EventCategory.POSITIVE.value])
        negative_score = sum(text.count(kw) for kw in self.sentiment_keywords[EventCategory.NEGATIVE.value])
        
        if positive_score > negative_score and positive_score > 0:
            return EventCategory.POSITIVE.value
        elif negative_score > positive_score and negative_score > 0:
            return EventCategory.NEGATIVE.value
        else:
            return EventCategory.NEUTRAL.value
    
    def _determine_urgency_category(self, text: str) -> str:
        """确定时效性分类"""
        scores = {}
        
        for category, keywords in self.urgency_keywords.items():
            score = sum(text.count(kw) for kw in keywords)
            scores[category] = score
        
        # 如果有紧急关键词，优先返回紧急
        if scores.get(EventCategory.URGENT.value, 0) > 0:
            return EventCategory.URGENT.value
        
        # 否则返回得分最高的
        if scores:
            max_category = max(scores.items(), key=lambda x: x[1])[0]
            if scores[max_category] > 0:
                return max_category
        
        return EventCategory.GENERAL.value
    
    def _generate_tags(self, text: str, event_type: str = None) -> List[str]:
        """生成事件标签"""
        tags = []
        
        # 添加事件类型标签
        if event_type:
            tags.append(f"type:{event_type}")
        
        # 提取关键实体作为标签
        # 这里可以调用NLP处理器的实体提取功能
        # 简化版：基于关键词
        
        # 行业相关标签
        industries = [
            "科技", "金融", "消费", "医药", "新能源",
            "制造", "房地产", "交通", "农业", "能源"
        ]
        
        for industry in industries:
            if industry in text:
                tags.append(f"industry:{industry}")
        
        # 概念相关标签
        concepts = [
            "人工智能", "大数据", "云计算", "物联网",
            "5G", "芯片", "半导体", "光伏", "风电",
            "新能源汽车", "锂电池", "氢能源"
        ]
        
        for concept in concepts:
            if concept in text:
                tags.append(f"concept:{concept}")
        
        return list(set(tags))
    
    def _calculate_classification_confidence(self, text: str, 
                                          primary_category: str, 
                                          all_categories: List[str]) -> float:
        """计算分类置信度"""
        confidence = 0.5  # 基础置信度
        
        # 基于关键词匹配数量
        if primary_category in self.category_keywords:
            keywords = self.category_keywords[primary_category]
            matches = sum(1 for kw in keywords if kw in text)
            confidence += min(matches / 10.0, 0.3)  # 最多加0.3
        
        # 基于分类数量
        if len(all_categories) >= 2:
            confidence += 0.1
        
        # 基于文本长度
        confidence += min(len(text) / 2000.0, 0.1)
        
        return min(confidence, 1.0)
    
    def classify_batch(self, events_text: List[str]) -> List[EventClassification]:
        """批量分类"""
        return [self.classify(text) for text in events_text]
    
    def update_classification_rules(self, new_keywords: Dict[str, List[str]]):
        """更新分类规则"""
        for category, keywords in new_keywords.items():
            if category in self.category_keywords:
                self.category_keywords[category].extend(keywords)
                # 去重
                self.category_keywords[category] = list(set(self.category_keywords[category]))
    
    def save_classifier(self, filepath: str):
        """保存分类器"""
        if self.classifier_model is not None:
            with open(filepath, 'wb') as f:
                pickle.dump(self.classifier_model, f)
    
    def load_classifier(self, filepath: str):
        """加载分类器"""
        try:
            with open(filepath, 'rb') as f:
                self.classifier_model = pickle.load(f)
        except Exception as e:
            print(f"加载分类器失败: {e}")
