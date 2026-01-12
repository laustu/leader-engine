import pandas as pd
import numpy as np
from src.utils.logger import log

class AdvancedTechnicalAnalyzer:
    """
    高级技术分析模块
    包含 VCP 形态识别、相对强度 (RS) 排名、趋势模板判断等深度逻辑
    """
    
    @staticmethod
    def detect_vcp_pattern(df: pd.DataFrame, lookback: int = 60) -> dict:
        """
        检测 VCP (Volatility Contraction Pattern) 形态
        原理: 价格波动的波峰与波谷之差逐渐缩小 (T1 > T2 > T3)
        """
        if len(df) < lookback:
            return {'is_vcp': False, 'contraction_count': 0}
            
        # 提取最近 N 天数据
        data = df[-lookback:].copy()
        
        # 简化版算法：
        # 1. 寻找局部高点和低点
        # 2. 计算相邻高低点的幅度
        # 3. 检查幅度是否递减
        
        # 这里使用标准差的滚动变化来近似波动率收缩
        # 如果波动率呈下降趋势，且成交量也呈下降趋势，视为疑似 VCP
        
        volatility = data['close'].pct_change().rolling(window=5).std()
        
        # 将数据分为三段
        n = len(volatility)
        p1 = volatility.iloc[:n//3].mean()
        p2 = volatility.iloc[n//3:2*n//3].mean()
        p3 = volatility.iloc[2*n//3:].mean()
        
        # 理想 VCP: 波动率逐渐降低
        is_contracting = (p1 > p2) and (p2 > p3)
        
        # 检查成交量收缩 (VCP 关键特征：收敛时缩量)
        vol_trend = data['vol'].iloc[:n//2].mean() > data['vol'].iloc[n//2:].mean()
        
        return {
            'is_vcp': is_contracting and vol_trend,
            'volatility_trend': [p1, p2, p3],
            'volume_contracting': vol_trend
        }

    @staticmethod
    def calculate_rs_rating(df: pd.DataFrame, benchmark_df: pd.DataFrame = None) -> float:
        """
        计算相对强度评级 (RS Rating) - 仿 IBD
        公式: 0.4 * 3月涨幅 + 0.2 * 6月涨幅 + 0.2 * 9月涨幅 + 0.2 * 12月涨幅
        注意：真实的 RS Rating 是排位分 (1-99)，这里计算原始 RS 值
        """
        try:
            if len(df) < 250:
                # 数据不足，用现有数据近似
                ret = (df['close'].iloc[-1] / df['close'].iloc[0]) - 1
                return ret * 100
                
            c = df['close']
            
            # 近3个月 (60交易日)
            rs_3m = c.iloc[-1] / c.iloc[-60] - 1
            # 近6个月 (120交易日)
            rs_6m = c.iloc[-1] / c.iloc[-120] - 1
            # 近9个月 (180交易日)
            rs_9m = c.iloc[-1] / c.iloc[-180] - 1
            # 近12个月 (250交易日)
            rs_12m = c.iloc[-1] / c.iloc[-250] - 1
            
            # 加权 RS
            raw_rs = 0.4 * rs_3m + 0.2 * rs_6m + 0.2 * rs_9m + 0.2 * rs_12m
            return raw_rs * 100 # 转为百分比量级
            
        except Exception as e:
            return 0.0

    @staticmethod
    def check_trend_template(df: pd.DataFrame) -> dict:
        """
        Mark Minervini 趋势模板检查 (Stage 2 判定)
        1. 股价 > MA150 & MA200
        2. MA150 > MA200
        3. MA200 上升趋势 (至少1个月)
        4. MA50 > MA150 & MA200
        5. 股价 > MA50
        6. 股价比 52周低点高至少 30%
        7. 股价在 52周高点的 25% 以内
        8. RS Rating > 70 (此处暂不通过参数传入，需外部判断)
        """
        if len(df) < 200:
            return {'passed': False, 'reason': 'Data insufficient'}
            
        try:
            c = df['close']
            curr_price = c.iloc[-1]
            
            ma50 = c.rolling(50).mean().iloc[-1]
            ma150 = c.rolling(150).mean().iloc[-1]
            ma200 = c.rolling(200).mean().iloc[-1]
            ma200_prev = c.rolling(200).mean().iloc[-20] # 20天前的MA200
            
            low_52w = c.rolling(250).min().iloc[-1]
            high_52w = c.rolling(250).max().iloc[-1]
            
            # 逐条检查
            c1 = curr_price > ma150 and curr_price > ma200
            c2 = ma150 > ma200
            c3 = ma200 > ma200_prev
            c4 = ma50 > ma150 and ma50 > ma200
            c5 = curr_price > ma50
            c6 = curr_price >= 1.3 * low_52w
            c7 = curr_price >= 0.75 * high_52w
            
            passed = c1 and c2 and c3 and c4 and c5 and c6 and c7
            
            return {
                'passed': passed,
                'details': {
                    'price_above_long_ma': c1,
                    'long_ma_alignment': c2,
                    'ma200_rising': c3,
                    'short_ma_alignment': c4,
                    'price_above_ma50': c5,
                    'above_52w_low': c6,
                    'near_52w_high': c7
                }
            }
        except Exception as e:
            log.error(f"Trend template check error: {e}")
            return {'passed': False, 'reason': str(e)}
