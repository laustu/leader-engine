import numpy as np
from typing import List, Dict, Tuple
import jieba
import jieba.analyse
from collections import Counter
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class SentimentAnalyzer:
    """情感分析器"""
    
    def __init__(self, config: Dict):
        """
        初始化情感分析器
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.sentiment_model = None
        self.tokenizer = None
        self._init_sentiment_model()
        self._init_sentiment_dict()
        
    def _init_sentiment_model(self):
        """初始化情感分析模型"""
        model_path = self.config.get('sentiment_model_path', '')
        
        if model_path and model_path != 'default':
            try:
                # 加载预训练的金融情感分析模型
                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
                self.sentiment_model = AutoModelForSequenceClassification.from_pretrained(model_path)
                print(f"已加载情感分析模型: {model_path}")
            except Exception as e:
                print(f"加载情感分析模型失败: {e}, 使用规则方法")
                self.sentiment_model = None
        else:
            print("使用基于规则的情感分析方法")
    
    def _init_sentiment_dict(self):
        """初始化情感词典"""
        # 正面情感词
        self.positive_words = set([
            "增长", "上涨", "盈利", "利好", "突破", "创新", "领先",
            "优势", "强劲", "复苏", "改善", "超预期", "看好", "推荐",
            "买入", "增持", "牛市", "大涨", "飙升", "暴涨", "涨停",
            "优秀", "卓越", "成功", "胜利", "成就", "突破", "里程碑"
        ])
        
        # 负面情感词
        self.negative_words = set([
            "下跌", "亏损", "利空", "风险", "警告", "担忧", "问题",
            "困难", "挑战", "下跌", "暴跌", "跌停", "衰退", "恶化",
            "下调", "减持", "卖出", "熊市", "崩盘", "危机", "破产",
            "失败", "损失", "失误", "违规", "处罚", "调查", "诉讼"
        ])
        
        # 程度副词
        self.intensity_words = {
            "极其": 2.0, "非常": 1.8, "很": 1.5, "较": 1.2, "稍微": 0.8,
            "略微": 0.8, "有点": 0.8, "十分": 1.8, "特别": 1.8, "格外": 1.8,
            "严重": 2.0, "重大": 1.8, "轻微": 0.5, "一般": 1.0
        }
        
        # 否定词
        self.negation_words = set([
            "不", "没", "无", "非", "未", "否", "勿", "莫", "休", "别"
        ])
    
    def analyze_sentiment(self, text: str, use_model: bool = True) -> Dict:
        """
        分析文本情感
        
        Args:
            text: 待分析文本
            use_model: 是否使用深度学习模型
            
        Returns:
            情感分析结果字典
        """
        if use_model and self.sentiment_model is not None:
            return self._analyze_with_model(text)
        else:
            return self._analyze_with_rules(text)
    
    def _analyze_with_model(self, text: str) -> Dict:
        """使用深度学习模型分析情感"""
        try:
            # 预处理文本
            processed_text = self._preprocess_text(text)
            
            # 分词和编码
            inputs = self.tokenizer(processed_text, 
                                   return_tensors="pt", 
                                   truncation=True, 
                                   max_length=512)
            
            # 模型预测
            with torch.no_grad():
                outputs = self.sentiment_model(**inputs)
                predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
            
            # 获取预测结果
            scores = predictions[0].numpy()
            
            # 假设模型输出为: [负面, 中性, 正面]
            if len(scores) >= 3:
                sentiment_label = np.argmax(scores)
                confidence = float(scores[sentiment_label])
                
                # 将模型输出映射到[-1, 1]区间
                if sentiment_label == 0:  # 负面
                    sentiment_score = -confidence
                elif sentiment_label == 2:  # 正面
                    sentiment_score = confidence
                else:  # 中性
                    sentiment_score = 0.0
            else:
                # 如果不确定，回退到规则方法
                return self._analyze_with_rules(text)
            
            return {
                'sentiment_score': sentiment_score,
                'confidence': confidence,
                'method': 'model'
            }
            
        except Exception as e:
            print(f"模型情感分析失败: {e}, 回退到规则方法")
            return self._analyze_with_rules(text)
    
    def _analyze_with_rules(self, text: str) -> Dict:
        """使用规则方法分析情感"""
        # 分词
        words = list(jieba.cut(text))
        
        sentiment_score = 0.0
        word_count = 0
        intensity = 1.0
        negation = False
        
        for i, word in enumerate(words):
            # 检查是否是程度副词
            if word in self.intensity_words:
                intensity = self.intensity_words[word]
                continue
            
            # 检查是否是否定词
            if word in self.negation_words:
                negation = True
                continue
            
            # 检查情感词
            word_sentiment = 0
            if word in self.positive_words:
                word_sentiment = 1
            elif word in self.negative_words:
                word_sentiment = -1
            
            if word_sentiment != 0:
                # 应用否定词反转
                if negation:
                    word_sentiment = -word_sentiment
                    negation = False
                
                # 应用程度副词
                word_sentiment *= intensity
                intensity = 1.0  # 重置强度
                
                sentiment_score += word_sentiment
                word_count += 1
        
        # 计算平均情感分数
        if word_count > 0:
            sentiment_score = sentiment_score / word_count
        else:
            sentiment_score = 0.0
        
        # 限制在[-1, 1]区间
        sentiment_score = max(min(sentiment_score, 1.0), -1.0)
        
        # 计算置信度（基于情感词数量）
        confidence = min(word_count / 10.0, 1.0)
        
        return {
            'sentiment_score': float(sentiment_score),
            'confidence': confidence,
            'method': 'rules'
        }
    
    def _preprocess_text(self, text: str) -> str:
        """预处理文本"""
        # 移除HTML标签
        import re
        text = re.sub(r'<[^>]+>', '', text)
        
        # 移除特殊字符和多余空格
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\w\s\u4e00-\u9fa5,.!?;:]', '', text)
        
        # 截断过长文本
        if len(text) > 1000:
            text = text[:1000] + "..."
        
        return text.strip()
    
    def analyze_batch(self, texts: List[str], use_model: bool = True) -> List[Dict]:
        """批量分析情感"""
        results = []
        for text in texts:
            result = self.analyze_sentiment(text, use_model)
            results.append(result)
        return results
    
    def get_sentiment_label(self, sentiment_score: float) -> str:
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
    
    def extract_keywords(self, text: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """提取关键词"""
        try:
            # 使用TF-IDF提取关键词
            keywords = jieba.analyse.extract_tags(
                text, 
                topK=top_k, 
                withWeight=True,
                allowPOS=('n', 'vn', 'v', 'nr', 'ns', 'nt', 'nz')
            )
            return keywords
        except Exception as e:
            print(f"关键词提取失败: {e}")
            return []
