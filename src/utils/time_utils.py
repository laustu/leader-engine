import pandas as pd
from datetime import datetime, timedelta
from typing import List, Union

class TimeUtils:
    @staticmethod
    def get_current_date_str(fmt="%Y%m%d") -> str:
        return datetime.now().strftime(fmt)

    @staticmethod
    def get_trading_days(start_date: str, end_date: str) -> List[str]:
        """
        获取交易日列表（需要对接交易日历数据，这里暂时返回所有工作日）
        """
        # TODO: 对接真实的交易日历 (如 tushare.trade_cal)
        start = datetime.strptime(start_date, "%Y%m%d")
        end = datetime.strptime(end_date, "%Y%m%d")
        days = []
        current = start
        while current <= end:
            if current.weekday() < 5: # 0-4 are weekdays
                days.append(current.strftime("%Y%m%d"))
            current += timedelta(days=1)
        return days

    @staticmethod
    def shift_date(date_str: str, days: int, fmt="%Y%m%d") -> str:
        dt = datetime.strptime(date_str, fmt)
        new_dt = dt + timedelta(days=days)
        return new_dt.strftime(fmt)

    @staticmethod
    def is_trading_time() -> bool:
        """检查当前是否在交易时间"""
        now = datetime.now()
        # 简单判断: 周一到周五 9:30-11:30, 13:00-15:00
        if now.weekday() >= 5:
            return False
        
        current_time = now.time()
        morning_start = datetime.strptime("09:30:00", "%H:%M:%S").time()
        morning_end = datetime.strptime("11:30:00", "%H:%M:%S").time()
        afternoon_start = datetime.strptime("13:00:00", "%H:%M:%S").time()
        afternoon_end = datetime.strptime("15:00:00", "%H:%M:%S").time()

        is_morning = morning_start <= current_time <= morning_end
        is_afternoon = afternoon_start <= current_time <= afternoon_end
        
        return is_morning or is_afternoon
