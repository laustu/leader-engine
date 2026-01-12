import pandas as pd
import baostock as bs
from src.utils.logger import log

class BaostockAPI:
    def __init__(self):
        self.connected = False
        self._login()

    def _login(self):
        try:
            lg = bs.login()
            if lg.error_code == '0':
                self.connected = True
                log.info(f"Baostock login success: {lg.error_msg}")
            else:
                log.error(f"Baostock login failed: {lg.error_msg}")
        except Exception as e:
            log.error(f"Baostock login exception: {e}")

    def _logout(self):
        if self.connected:
            bs.logout()
            self.connected = False

    def __del__(self):
        self._logout()

    def get_daily_data(self, code: str, start_date: str, end_date: str) -> pd.DataFrame:
        """
        获取日线数据
        code: 股票代码，sh.600000
        start_date: YYYY-MM-DD
        end_date: YYYY-MM-DD
        """
        if not self.connected:
            self._login()
            if not self.connected:
                return pd.DataFrame()

        # 转换代码格式 tushare (000001.SZ) -> baostock (sz.000001)
        bs_code = self._convert_code(code)
        
        try:
            rs = bs.query_history_k_data_plus(bs_code,
                "date,code,open,high,low,close,preclose,volume,amount,adjustflag,turn,pctChg",
                start_date=start_date, end_date=end_date,
                frequency="d", adjustflag="3")
            
            data_list = []
            while (rs.error_code == '0') & rs.next():
                data_list.append(rs.get_row_data())
            
            if not data_list:
                return pd.DataFrame()
                
            df = pd.DataFrame(data_list, columns=rs.fields)
            
            # 格式化列名以匹配项目标准
            df = df.rename(columns={
                'date': 'trade_date',
                'volume': 'vol'
            })
            
            # 类型转换
            numeric_cols = ['open', 'high', 'low', 'close', 'preclose', 'vol', 'amount', 'turn', 'pctChg']
            for col in numeric_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col])
            
            return df
            
        except Exception as e:
            log.error(f"Baostock query error: {e}")
            return pd.DataFrame()

    def _convert_code(self, code: str) -> str:
        """转换股票代码格式 000001.SZ -> sz.000001"""
        if '.' not in code:
            return code
        
        symbol, exchange = code.split('.')
        return f"{exchange.lower()}.{symbol}"
