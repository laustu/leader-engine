import pandas as pd
import pytest
from unittest.mock import MagicMock
from src.leader_screening.screening_strategy import ScreeningStrategy
from src.leader_screening.filters.liquidity_filter import LiquidityFilter
from src.leader_screening.multi_factor_screener import MultiFactorScreener

class TestLiquidityFilter:
    def test_filter(self):
        filter = LiquidityFilter({
            'min_daily_amount': 1000,
            'min_turnover': 1.0,
            'max_turnover': 20.0
        })
        
        # Case 1: High volume, normal turnover -> Pass
        df_pass = pd.DataFrame({
            'amount': [2000] * 10,
            'total_mv': [500000] * 10,
            'turnover_rate': [5.0] * 10
        })
        assert filter.filter(df_pass) == True
        
        # Case 2: Low volume -> Fail
        df_fail_vol = pd.DataFrame({
            'amount': [500] * 10,
            'total_mv': [500000] * 10,
            'turnover_rate': [5.0] * 10
        })
        assert filter.filter(df_fail_vol) == False
        
        # Case 3: Low turnover -> Fail
        df_fail_turn = pd.DataFrame({
            'amount': [2000] * 10,
            'total_mv': [500000] * 10,
            'turnover_rate': [0.5] * 10
        })
        assert filter.filter(df_fail_turn) == False

    def test_get_score(self):
        filter = LiquidityFilter()
        
        # Healthy turnover (3-8%) -> High score
        df_healthy = pd.DataFrame({
            'amount': [200000] * 5, # High amount
            'turnover_rate': [5.0] * 5
        })
        score = filter.get_score(df_healthy)
        assert score > 80
        
        # Zombie stock -> Low score
        df_zombie = pd.DataFrame({
            'amount': [1000] * 5,
            'turnover_rate': [0.5] * 5
        })
        score_zombie = filter.get_score(df_zombie)
        assert score_zombie < 50

class TestScreeningStrategy:
    def test_strategy_interface(self):
        # Verify MultiFactorScreener implements ScreeningStrategy
        screener = MultiFactorScreener()
        assert isinstance(screener, ScreeningStrategy)
        assert screener.get_name() == "MultiFactorScreener"
        
    def test_full_screening_flow(self):
        screener = MultiFactorScreener()
        
        # Mock Data with Uptrend
        import numpy as np
        prices = np.linspace(10, 20, 100) # Clear uptrend
        
        df = pd.DataFrame({
            'close': prices,
            'vol': [1000] * 100,
            'amount': [15000] * 100, # > 5000 threshold
            'total_mv': [3000000] * 100, # > 20亿
            'turnover_rate': [5.0] * 100,
            'pe': [20] * 100,
            'pb': [3] * 100,
            'q_revenue_growth': [30] * 100,
            'q_net_profit_growth': [30] * 100
        })
        # Add required MA columns for TechnicalFilter if it doesn't calculate them internally
        # Assuming TechnicalFilter might calculate them or we should provide them.
        # Let's check TechnicalFilter implementation. 
        # But usually filters calculate them if missing or use feature engineering.
        # If TechnicalFilter uses 'MA20' column, we should add it.
        
        df['MA20'] = df['close'].rolling(20).mean()
        df['MA60'] = df['close'].rolling(60).mean()
        df = df.fillna(method='bfill') # Fill initial NaNs
        
        results = screener.screen({'000001.SZ': df})
        
        assert not results.empty
        assert 'score' in results.columns
        assert 'liq_score' in results.columns
        assert results.iloc[0]['score'] > 0

if __name__ == "__main__":
    pytest.main(["-v", "tests/test_leader_screening.py"])
