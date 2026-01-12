import pytest
import pandas as pd
import numpy as np
from src.data.features.technical_features import TechnicalFeatures
from src.data.features.market_features import MarketFeatures

class TestTechnicalFeatures:
    @pytest.fixture
    def sample_stock_data(self):
        dates = pd.date_range(start='2023-01-01', periods=100)
        df = pd.DataFrame({
            'trade_date': dates.strftime('%Y%m%d'),
            'close': np.random.randn(100).cumsum() + 100,
            'open': np.random.randn(100).cumsum() + 100,
            'high': np.random.randn(100).cumsum() + 105,
            'low': np.random.randn(100).cumsum() + 95,
            'vol': np.random.randint(1000, 10000, 100)
        })
        return df

    def test_add_ma(self, sample_stock_data):
        df = TechnicalFeatures.add_all_features(sample_stock_data)
        assert 'MA5' in df.columns
        assert 'MA20' in df.columns
        
    def test_add_macd(self, sample_stock_data):
        df = TechnicalFeatures.add_all_features(sample_stock_data)
        assert 'MACD' in df.columns
        assert 'MACD_signal' in df.columns
        assert 'MACD_hist' in df.columns

    def test_add_rsi(self, sample_stock_data):
        df = TechnicalFeatures.add_all_features(sample_stock_data)
        assert 'RSI_14' in df.columns

class TestMarketFeatures:
    def test_add_index_features(self):
        stock_df = pd.DataFrame({
            'trade_date': ['20230101', '20230102'],
            'close': [10.0, 11.0],
            'pct_chg': [0.0, 10.0]
        })
        index_df = pd.DataFrame({
            'trade_date': ['20230101', '20230102'],
            'close': [3000.0, 3030.0],
            'pct_chg': [0.0, 1.0]
        })
        
        merged = MarketFeatures.add_index_features(stock_df, index_df)
        assert 'rs_daily' in merged.columns
        # rs = 10.0 - 1.0 = 9.0
        assert merged.iloc[1]['rs_daily'] == 9.0
        assert 'price_rel_index' in merged.columns
