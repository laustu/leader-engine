import re
from typing import List, Dict, Tuple, Set
import jieba
import jieba.posseg as pseg
from collections import defaultdict

class NLPProcessor:
    """NLP处理器"""
    
    def __init__(self, config: Dict):
        """
        初始化NLP处理器
        
        Args:
            config: 配置字典
        """
        self.config = config
        self._init_jieba()
        self._init_patterns()
        
    def _init_jieba(self):
        """初始化jieba分词"""
        # 加载自定义词典
        custom_dict_path = self.config.get('custom_dict_path')
        if custom_dict_path:
            jieba.load_userdict(custom_dict_path)
        
        # 添加金融领域词汇
        financial_terms = [
            '科创板', '创业板', '北交所', '沪深300', '上证指数',
            '涨停板', '跌停板', '主力资金', '北向资金', '南下资金',
            '市盈率', '市净率', 'ROE', 'EPS', '毛利率', '净利率',
            '资产负债表', '现金流量表', '利润表'
        ]
        
        for term in financial_terms:
            jieba.add_word(term)
    
    def _init_patterns(self):
        """初始化正则表达式模式"""
        self.patterns = {
            # 提取数字相关模式
            'percentage_change': re.compile(r'([+-]?\d+\.?\d*%)'),
            'price_change': re.compile(r'([+-]?\d+\.?\d*元)'),
            'volume': re.compile(r'(\d+(?:\.\d+)?[万亿]?股)'),
            
            # 提取时间模式
            'time': re.compile(r'(\d{1,2}月\d{1,2}日|\d{4}年\d{1,2}月)'),
            
            # 提取金额模式
            'amount': re.compile(r'([￥$]?\d+(?:\.\d+)?[万亿]?元)'),
            
            # 提取代码模式
            'stock_code': re.compile(r'(\d{6})\.(?:SH|SZ|BJ)'),
        }
    
    def segment(self, text: str) -> List[str]:
        """分词"""
        return list(jieba.cut(text))
    
    def pos_tagging(self, text: str) -> List[Tuple[str, str]]:
        """词性标注"""
        words = pseg.cut(text)
        return [(word, flag) for word, flag in words]
    
    def extract_named_entities(self, text: str) -> Dict[str, List[str]]:
        """提取命名实体"""
        entities = {
            'organizations': [],  # 组织机构
            'persons': [],        # 人物
            'locations': [],      # 地点
            'dates': [],          # 日期
            'money': [],          # 金额
            'percentages': [],    # 百分比
            'stock_codes': []     # 股票代码
        }
        
        # 词性标注
        tagged_words = self.pos_tagging(text)
        
        for word, tag in tagged_words:
            # 组织机构名
            if tag in ['nt', 'nz'] and len(word) >= 2:
                if any(x in word for x in ['公司', '集团', '银行', '证券', '基金', '保险']):
                    entities['organizations'].append(word)
            
            # 人名
            elif tag == 'nr' and len(word) >= 2:
                entities['persons'].append(word)
            
            # 地名
            elif tag == 'ns' and len(word) >= 2:
                entities['locations'].append(word)
        
        # 使用正则表达式提取其他实体
        entities['dates'].extend(self.patterns['time'].findall(text))
        entities['money'].extend(self.patterns['amount'].findall(text))
        entities['percentages'].extend(self.patterns['percentage_change'].findall(text))
        entities['stock_codes'].extend(self.patterns['stock_code'].findall(text))
        
        # 去重
        for key in entities:
            entities[key] = list(set(entities[key]))
        
        return entities
    
    def extract_relations(self, text: str) -> List[Dict]:
        """提取关系"""
        relations = []
        sentences = self.split_sentences(text)
        
        for sentence in sentences:
            relation = self._extract_relation_from_sentence(sentence)
            if relation:
                relations.append(relation)
        
        return relations
    
    def _extract_relation_from_sentence(self, sentence: str) -> Dict:
        """从单个句子中提取关系"""
        # 定义关系模式
        relation_patterns = [
            # 业绩相关
            (r'(\S+公司)(?:预计|实现|完成)(?:净利润|营收|收入)([+-]?\d+\.?\d*%?)', '业绩'),
            (r'(\S+公司)(?:发布|推出)(新品|新产品|新技术)', '产品发布'),
            (r'(\S+公司)(?:获得|中标)(订单|项目|合同)', '订单获取'),
            (r'(\S+公司)(?:与|和)(\S+公司)(?:合作|签署协议)', '合作'),
            (r'(\S+公司)(?:收购|并购|重组)(\S+公司)', '并购重组'),
            (r'(\S+)(?:担任|成为|出任)(\S+公司)(董事长|总经理|CEO)', '人事变动'),
        ]
        
        for pattern, relation_type in relation_patterns:
            match = re.search(pattern, sentence)
            if match:
                groups = match.groups()
                return {
                    'type': relation_type,
                    'entities': list(groups),
                    'sentence': sentence
                }
        
        return None
    
    def split_sentences(self, text: str) -> List[str]:
        """分句"""
        # 中文分句规则
        delimiters = ['。', '！', '!', '？', '?', '；', ';', '……', '\n']
        
        sentences = []
        start = 0
        
        for i, char in enumerate(text):
            if char in delimiters:
                sentence = text[start:i+1].strip()
                if sentence:
                    sentences.append(sentence)
                start = i + 1
        
        # 处理最后一句
        if start < len(text):
            sentence = text[start:].strip()
            if sentence:
                sentences.append(sentence)
        
        return sentences
    
    def calculate_text_similarity(self, text1: str, text2: str) -> float:
        """计算文本相似度（基于词袋模型）"""
        # 分词
        words1 = set(self.segment(text1))
        words2 = set(self.segment(text2))
        
        if not words1 or not words2:
            return 0.0
        
        # 计算Jaccard相似度
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        
        return intersection / union if union > 0 else 0.0
    
    def extract_key_phrases(self, text: str, top_k: int = 5) -> List[str]:
        """提取关键短语"""
        # 使用TextRank算法提取关键短语
        try:
            import jieba.analyse
            
            # 提取关键词
            keywords = jieba.analyse.textrank(
                text, 
                topK=top_k * 2,  # 提取两倍数量，用于组合短语
                withWeight=False,
                allowPOS=('n', 'vn', 'v', 'nr', 'ns', 'nt', 'nz')
            )
            
            # 组合相邻关键词形成短语
            phrases = []
            words = self.segment(text)
            
            for i in range(len(words) - 1):
                if words[i] in keywords and words[i+1] in keywords:
                    phrase = words[i] + words[i+1]
                    if phrase not in phrases:
                        phrases.append(phrase)
            
            # 如果短语不够，添加单个关键词
            if len(phrases) < top_k:
                for keyword in keywords:
                    if keyword not in [p for p in phrases if len(p) == len(keyword)]:
                        phrases.append(keyword)
                    if len(phrases) >= top_k:
                        break
            
            return phrases[:top_k]
            
        except Exception as e:
            print(f"关键短语提取失败: {e}")
            return []
    
    def normalize_text(self, text: str) -> str:
        """文本标准化"""
        # 统一全角半角
        text = self._convert_full_to_half(text)
        
        # 统一数字格式
        text = self._normalize_numbers(text)
        
        # 移除多余空格
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def _convert_full_to_half(self, text: str) -> str:
        """全角转半角"""
        result = []
        for char in text:
            code = ord(char)
            if code == 0x3000:  # 全角空格
                result.append(' ')
            elif 0xFF01 <= code <= 0xFF5E:  # 全角字符
                result.append(chr(code - 0xFEE0))
            else:
                result.append(char)
        return ''.join(result)
    
    def _normalize_numbers(self, text: str) -> str:
        """标准化数字格式"""
        # 将中文数字转换为阿拉伯数字（简化版）
        chinese_numbers = {
            '一': '1', '二': '2', '三': '3', '四': '4', '五': '5',
            '六': '6', '七': '7', '八': '8', '九': '9', '十': '10',
            '百': '100', '千': '1000', '万': '10000', '亿': '100000000'
        }
        
        for cn, num in chinese_numbers.items():
            text = text.replace(cn, str(num))
        
        return text
