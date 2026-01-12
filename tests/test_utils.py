import pytest
from src.utils.time_utils import TimeUtils
from src.utils.data_utils import DataUtils
import pandas as pd
import os

class TestTimeUtils:
    def test_get_current_date_str(self):
        date_str = TimeUtils.get_current_date_str()
        assert len(date_str) == 8
        assert date_str.isdigit()

    def test_shift_date(self):
        base_date = "20230101"
        # Test positive shift
        shifted = TimeUtils.shift_date(base_date, 1)
        assert shifted == "20230102"
        # Test negative shift
        shifted = TimeUtils.shift_date(base_date, -1)
        assert shifted == "20221231"

class TestDataUtils:
    def test_normalize_data_zscore(self):
        df = pd.DataFrame({'A': [1, 2, 3, 4, 5]})
        norm_df = DataUtils.normalize_data(df, ['A'], method='z-score')
        assert abs(norm_df['A'].mean()) < 1e-6
        assert abs(norm_df['A'].std() - 1.0) < 1e-6

    def test_normalize_data_minmax(self):
        df = pd.DataFrame({'A': [1, 2, 3, 4, 5]})
        norm_df = DataUtils.normalize_data(df, ['A'], method='min-max')
        assert norm_df['A'].min() == 0.0
        assert norm_df['A'].max() == 1.0
