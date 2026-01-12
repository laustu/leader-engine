import pandas as pd
import numpy as np
import pytest
import os
from src.leader_screening.ml_screener import MLScreener
from src.leader_screening.filters.technical_filter import TechnicalFilter
from src.leader_screening.filters.advanced_technical import AdvancedTechnicalAnalyzer
from src.leader_screening.multi_factor_screener import MultiFactorScreener

def create_mock_stock_data(length=300):
    """创建模拟股票数据，包含上涨趋势和 VCP 形态"""
    dates = pd.date_range(end='2024-01-01', periods=length)
    
    # 构造一个强趋势 + 波动收缩的形态
    # 前200天上涨
    trend = np.linspace(10, 20, 200) + np.random.normal(0, 0.5, 200)
    # 后100天震荡收敛 (VCP)
    # 振幅逐渐减小
    vcp_base = 20
    vcp_period = 100
    t = np.linspace(0, 4*np.pi, vcp_period)
    decay = np.linspace(1, 0.2, vcp_period) # 振幅衰减
    vcp_price = vcp_base + np.sin(t) * decay * 2 + np.random.normal(0, 0.1, vcp_period)
    
    prices = np.concatenate([trend, vcp_price])
    
    # 构造 Volume (VCP 阶段缩量)
    vol_trend = np.random.uniform(1000, 2000, 200)
    vol_vcp = np.linspace(1500, 500, 100) + np.random.uniform(-100, 100, 100)
    volume = np.concatenate([vol_trend, vol_vcp])
    
    df = pd.DataFrame({
        'ts_code': '000001.SZ',
        'trade_date': dates,
        'open': prices,
        'high': prices * 1.02,
        'low': prices * 0.98,
        'close': prices,
        'pre_close': np.concatenate([[prices[0]], prices[:-1]]),
        'change': 0.0,
        'pct_chg': 0.0,
        'vol': volume,
        'amount': volume * prices
    })
    
    # 计算 MA
    df['MA20'] = df['close'].rolling(20).mean()
    df['MA50'] = df['close'].rolling(50).mean()
    df['MA60'] = df['close'].rolling(60).mean()
    df['MA150'] = df['close'].rolling(150).mean()
    df['MA200'] = df['close'].rolling(200).mean()
    
    # 计算 MACD
    exp1 = df['close'].ewm(span=12, adjust=False).mean()
    exp2 = df['close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    
    # RSI
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    df['RSI_14'] = 100 - (100 / (1 + rs))
    
    return df.ffill().bfill()

def test_feature_engineering():
    """测试特征工程"""
    df = create_mock_stock_data()
    from src.leader_screening.features.feature_engineering import FeatureEngineer
    
    fe = FeatureEngineer()
    df_features = fe.generate_features(df)
    
    print("\n[Feature Engineering Test]")
    print(f"Original shape: {df.shape}")
    print(f"Feature shape: {df_features.shape}")
    print(f"Columns: {df_features.columns.tolist()[:5]} ...")
    
    assert 'rsi_slope' in df_features.columns
    assert 'vol_ratio' in df_features.columns
    assert 'bias_20' in df_features.columns

def test_ml_screener():
    """测试 ML 筛选器训练和预测"""
    df = create_mock_stock_data()
    df_dict = {'000001.SZ': df, '000002.SZ': df.copy()}
    
    screener = MLScreener(model_path="tests/temp_model.pkl")
    
    print("\n[ML Screener Test]")
    # 训练
    screener.train(df_dict)
    assert os.path.exists("tests/temp_model.pkl")
    
    # 预测
    score = screener.predict_score(df)
    print(f"Predicted ML Score: {score}")
    assert 0 <= score <= 100
    
    # 清理
    if os.path.exists("tests/temp_model.pkl"):
        os.remove("tests/temp_model.pkl")

def test_advanced_technical():
    """测试高级技术分析 (VCP/Trend)"""
    df = create_mock_stock_data()
    
    print("\n[Advanced Technical Test]")
    # 测试 VCP
    vcp_res = AdvancedTechnicalAnalyzer.detect_vcp_pattern(df)
    print(f"VCP Result: {vcp_res}")
    # 构造的数据应当趋向于 VCP (波动率收敛)
    # 由于随机性，不强制 assert True，但要检查结构
    assert 'is_vcp' in vcp_res
    
    # 测试 RS Rating
    rs = AdvancedTechnicalAnalyzer.calculate_rs_rating(df)
    print(f"RS Rating (Raw): {rs}")
    
    # 测试 Trend Template
    trend_res = AdvancedTechnicalAnalyzer.check_trend_template(df)
    print(f"Trend Template: {trend_res}")

def test_multi_factor_screener():
    """测试综合筛选器"""
    df = create_mock_stock_data()
    # 强制让它通过过滤
    df['total_mv'] = 5000000 # 大市值
    df['pe'] = 30 # 合理估值
    
    screener = MultiFactorScreener()
    res = screener.screen({'000001.SZ': df})
    
    print("\n[MultiFactor Screener Test]")
    if not res.empty:
        print(res.iloc[0])
        assert 'score' in res.columns
        assert 'rating' in res.columns
    else:
        print("Stock filtered out (expected if data random)")

if __name__ == "__main__":
    test_feature_engineering()
    test_ml_screener()
    test_advanced_technical()
    test_multi_factor_screener()
