import pandas as pd
from src.utils.logger import log

class JQDataAPI:
    def __init__(self, username: str, password: str):
        self.username = username
        self.password = password
        self.auth_success = False
        self._auth()

    def _auth(self):
        try:
            import jqdatasdk as jq
            jq.auth(self.username, self.password)
            self.auth_success = True
            log.info("JQData auth success")
        except ImportError:
            log.error("jqdatasdk not installed")
        except Exception as e:
            log.error(f"JQData auth failed: {e}")

    def get_daily_data(self, code: str, start_date: str, end_date: str) -> pd.DataFrame:
        if not self.auth_success:
            return pd.DataFrame()
            
        try:
            import jqdatasdk as jq
            # 转换代码格式 000001.SZ -> 000001.XSHE
            jq_code = self._convert_code(code)
            
            df = jq.get_price(jq_code, start_date=start_date, end_date=end_date, 
                            frequency='daily', fields=['open', 'close', 'high', 'low', 'volume', 'money'])
            
            if df.empty:
                return df
                
            df = df.reset_index().rename(columns={
                'index': 'trade_date',
                'volume': 'vol',
                'money': 'amount'
            })
            return df
        except Exception as e:
            log.error(f"JQData query error: {e}")
            return pd.DataFrame()

    def _convert_code(self, code: str) -> str:
        """转换代码格式 000001.SZ -> 000001.XSHE, 600000.SH -> 600000.XSHG"""
        if '.' not in code:
            return code
        
        symbol, exchange = code.split('.')
        if exchange == 'SZ':
            return f"{symbol}.XSHE"
        elif exchange == 'SH':
            return f"{symbol}.XSHG"
        return code
