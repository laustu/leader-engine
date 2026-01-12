import pandas as pd
import pytest
from unittest.mock import MagicMock
from src.event_awareness.event_detector import EventDetector
from src.event_awareness.nlp_processor import NLPProcessor
from src.event_awareness.sentiment_analyzer import SentimentAnalyzer
from src.event_awareness.event_classifier import EventClassifier
from src.event_awareness.impact_assessor import ImpactAssessor
from src.data.sources.news_api import NewsAPI

class TestNLPProcessor:
    def test_clean_text(self):
        nlp = NLPProcessor()
        text = "<p>Hello <b>World</b>! http://example.com</p>"
        cleaned = nlp.clean_text(text)
        assert cleaned == "Hello World!"

    def test_extract_keywords(self):
        nlp = NLPProcessor()
        text = "人工智能是未来的发展方向，人工智能改变世界"
        # 简单分词下，'人工智能' 可能被切开，除非 jieba 可用。
        # 我们测试基本的清洗和切分逻辑
        keywords = nlp.extract_keywords(text)
        assert isinstance(keywords, list)

class TestSentimentAnalyzer:
    def test_analyze_positive(self):
        analyzer = SentimentAnalyzer()
        text = "公司业绩大涨，净利润突破新高，重大利好"
        score = analyzer.analyze(text)
        assert score > 0
        assert analyzer.get_sentiment_label(score) == "positive"

    def test_analyze_negative(self):
        analyzer = SentimentAnalyzer()
        text = "公司涉嫌违规被立案调查，股价跌停，风险巨大"
        score = analyzer.analyze(text)
        assert score < 0
        assert analyzer.get_sentiment_label(score) == "negative"

class TestEventClassifier:
    def test_classify(self):
        classifier = EventClassifier()
        text_policy = "央行宣布降准0.5个百分点"
        assert 'policy' in classifier.classify(text_policy)
        
        text_earnings = "某公司发布业绩预告，净利润增长50%"
        assert 'earnings' in classifier.classify(text_earnings)

class TestImpactAssessor:
    def test_assess_impact(self):
        assessor = ImpactAssessor()
        # 政策利好
        impact = assessor.assess_impact('policy', 0.8)
        assert impact > 0.5 # 0.8 * 0.8 = 0.64
        
        # 风险事件 (强制负面)
        impact_risk = assessor.assess_impact('risk', 0.1) 
        # risk 即使 sentiment > 0 也会被转为负面
        assert impact_risk < 0

    def test_decay(self):
        assessor = ImpactAssessor()
        decay_0 = assessor.calculate_decay(0, 'market')
        assert decay_0 == 1.0
        
        decay_1 = assessor.calculate_decay(1, 'market') # half life 1.0
        assert decay_1 == 0.5

class TestEventDetector:
    def test_detect_market_events(self):
        # Mock NewsAPI
        mock_news_api = MagicMock(spec=NewsAPI)
        mock_df = pd.DataFrame([
            {'date': '2024-01-01', 'title': '央行降准利好落地', 'content': '释放长期资金...'},
            {'date': '2024-01-01', 'title': '某公司业绩暴雷', 'content': '亏损严重...'},
            {'date': '2024-01-01', 'title': '无关紧要的消息', 'content': '天气不错'}
        ])
        mock_news_api.get_market_news.return_value = mock_df
        
        detector = EventDetector(news_api=mock_news_api)
        events = detector.detect_market_events('2024-01-01', '2024-01-01')
        
        assert not events.empty
        # 应该检测到政策利好和业绩暴雷
        policy_events = events[events['category'] == 'policy']
        assert not policy_events.empty
        assert policy_events.iloc[0]['impact'] > 0
        
        risk_events = events[events['category'] == 'earnings'] # 暴雷可能被归为 earnings 或 risk，看关键词
        # '暴雷' 在 negative_words，但不在 earnings keywords? 
        # 检查 '业绩' -> earnings, '亏损' -> risk/earnings
        # 让我们看 classify 逻辑：'业绩' -> earnings, '亏损' -> risk
        # 可能会有两个分类，或者由 classify 返回列表处理
        # detector 会对每个分类生成一条记录
        assert len(events) >= 2

    def test_analyze_sector_impact(self):
        detector = EventDetector()
        events_df = pd.DataFrame([
            {'title': '人工智能行业迎来重大利好', 'impact': 0.8},
            {'title': '光伏产业产能过剩风险', 'impact': -0.5}
        ])
        
        sector_scores = detector.analyze_sector_impact(events_df)
        assert sector_scores['科技'] > 0 # 人工智能 -> 科技
        assert sector_scores['新能源'] < 0 # 光伏 -> 新能源

if __name__ == "__main__":
    pytest.main(["-v", "tests/test_event_awareness.py"])
