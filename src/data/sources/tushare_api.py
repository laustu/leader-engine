import tushare as ts
import pandas as pd
from typing import Optional
from src.utils.logger import log

class TushareAPI:
    def __init__(self, token: str):
        self.token = token
        if self.token and self.token != "YOUR_TUSHARE_TOKEN_HERE":
            try:
                ts.set_token(self.token)
                self.pro = ts.pro_api()
                self.has_token = True
            except Exception as e:
                log.error(f"Failed to initialize Tushare: {e}")
                self.has_token = False
        else:
            log.warning("Tushare token not provided. Using mock data mode.")
            self.has_token = False

    def get_daily_data(self, ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        """获取日线数据"""
        if self.has_token:
            try:
                df = self.pro.daily(ts_code=ts_code, start_date=start_date, end_date=end_date)
                # 统一列名格式
                return df
            except Exception as e:
                log.error(f"Error fetching daily data for {ts_code}: {e}")
                return pd.DataFrame()
        else:
            return self._generate_mock_daily_data(ts_code, start_date, end_date)

    def get_index_daily(self, ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        """获取指数日线"""
        if self.has_token:
            try:
                df = self.pro.index_daily(ts_code=ts_code, start_date=start_date, end_date=end_date)
                return df
            except Exception as e:
                log.error(f"Error fetching index data for {ts_code}: {e}")
                return pd.DataFrame()
        else:
            return self._generate_mock_daily_data(ts_code, start_date, end_date, is_index=True)

    def get_news(self, start_date: str, end_date: str, src: str = 'sina') -> pd.DataFrame:
        """获取新闻数据"""
        if self.has_token:
            try:
                # 注意：tushare 新闻接口权限要求较高，可能需要积分
                df = self.pro.news(src=src, start_date=start_date, end_date=end_date)
                return df
            except Exception as e:
                log.error(f"Error fetching news: {e}")
                return pd.DataFrame()
        else:
            return self._generate_mock_news_data(start_date, end_date)

    def get_daily_basic(self, ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        """获取每日基本面指标 (PE, PB, 市值等)"""
        if self.has_token:
            try:
                df = self.pro.daily_basic(ts_code=ts_code, start_date=start_date, end_date=end_date)
                return df
            except Exception as e:
                log.error(f"Error fetching daily basic for {ts_code}: {e}")
                return pd.DataFrame()
        else:
            return self._generate_mock_daily_basic(ts_code, start_date, end_date)

    def _generate_mock_news_data(self, start_date: str, end_date: str) -> pd.DataFrame:
        """生成模拟新闻数据"""
        log.info(f"Generating mock news from {start_date} to {end_date}")
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        data = []
        for d in dates:
            data.append({
                'datetime': d.strftime('%Y-%m-%d %H:%M:%S'),
                'title': f"Mock News Title {d}",
                'content': "This is a mock news content related to AI and technology.",
                'channels': 'Mock Channel',
                'score': 0.5
            })
        return pd.DataFrame(data)

    def _generate_mock_daily_basic(self, ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        """生成模拟每日基本面数据"""
        log.info(f"Generating mock daily basic for {ts_code}")
        dates = pd.date_range(start=start_date, end=end_date, freq='B')
        n = len(dates)
        import numpy as np
        data = {
            'ts_code': [ts_code] * n,
            'trade_date': dates.strftime('%Y%m%d'),
            'pe': np.random.uniform(10, 50, n),
            'pb': np.random.uniform(1, 5, n),
            'total_mv': np.random.uniform(1e9, 1e11, n), # 10亿到1000亿
            'turnover_rate': np.random.uniform(0.5, 5, n)
        }
        return pd.DataFrame(data)

    def _generate_mock_daily_data(self, ts_code: str, start_date: str, end_date: str, is_index=False) -> pd.DataFrame:
        """生成模拟数据用于测试"""
        log.info(f"Generating mock data for {ts_code}")
        dates = pd.date_range(start=start_date, end=end_date, freq='B')
        n = len(dates)
        import numpy as np
        
        data = {
            'ts_code': [ts_code] * n,
            'trade_date': dates.strftime('%Y%m%d'),
            'open': np.random.uniform(10, 20, n),
            'high': np.random.uniform(20, 25, n),
            'low': np.random.uniform(5, 10, n),
            'close': np.random.uniform(10, 20, n),
            'pre_close': np.random.uniform(10, 20, n),
            'change': np.random.uniform(-1, 1, n),
            'pct_chg': np.random.uniform(-5, 5, n),
            'vol': np.random.uniform(1000, 10000, n),
            'amount': np.random.uniform(10000, 100000, n)
        }
        return pd.DataFrame(data)
