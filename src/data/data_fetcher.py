from typing import List, Optional
import pandas as pd
from .sources.tushare_api import TushareAPI
from src.utils.logger import log
from src.utils.data_utils import DataUtils

class DataFetcher:
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = DataUtils.load_yaml_config(config_path)
        self.source_type = self.config['data']['source']
        
        if self.source_type == 'tushare':
            self.api = TushareAPI(self.config['data'].get('tushare_token', ''))
        else:
            raise NotImplementedError(f"Data source {self.source_type} not implemented")

    def fetch_stock_daily(self, ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        """获取个股日线数据"""
        log.info(f"Fetching daily data for {ts_code} from {start_date} to {end_date}")
        df = self.api.get_daily_data(ts_code, start_date, end_date)
        if df.empty:
            log.warning(f"No data found for {ts_code}")
        return df

    def fetch_index_daily(self, ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        """获取指数日线数据"""
        log.info(f"Fetching index data for {ts_code} from {start_date} to {end_date}")
        df = self.api.get_index_daily(ts_code, start_date, end_date)
        return df

    def fetch_batch_stocks(self, ts_codes: List[str], start_date: str, end_date: str) -> pd.DataFrame:
        """批量获取股票数据"""
        dfs = []
        for code in ts_codes:
            df = self.fetch_stock_daily(code, start_date, end_date)
            if not df.empty:
                dfs.append(df)
        
        if dfs:
            return pd.concat(dfs, ignore_index=True)
        return pd.DataFrame()
