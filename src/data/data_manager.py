import os
import pandas as pd
from typing import Optional
from src.utils.logger import log
from src.utils.data_utils import DataUtils

class DataManager:
    """
    数据管理器
    负责数据的保存、加载和缓存管理
    """
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self.raw_dir = os.path.join(data_dir, "raw")
        self.processed_dir = os.path.join(data_dir, "processed")
        self.feature_dir = os.path.join(data_dir, "features")
        
        self._ensure_dirs()

    def _ensure_dirs(self):
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        os.makedirs(self.feature_dir, exist_ok=True)

    def save_raw_data(self, df: pd.DataFrame, name: str, sub_dir: str = ""):
        """保存原始数据"""
        path = os.path.join(self.raw_dir, sub_dir, f"{name}.parquet")
        DataUtils.save_df(df, path, format="parquet")

    def load_raw_data(self, name: str, sub_dir: str = "") -> pd.DataFrame:
        """加载原始数据"""
        path = os.path.join(self.raw_dir, sub_dir, f"{name}.parquet")
        return DataUtils.load_df(path, format="parquet")

    def save_processed_data(self, df: pd.DataFrame, name: str):
        """保存处理后的数据"""
        path = os.path.join(self.processed_dir, f"{name}.parquet")
        DataUtils.save_df(df, path, format="parquet")

    def load_processed_data(self, name: str) -> pd.DataFrame:
        """加载处理后的数据"""
        path = os.path.join(self.processed_dir, f"{name}.parquet")
        return DataUtils.load_df(path, format="parquet")

    def check_data_exists(self, name: str, type: str = "processed") -> bool:
        """检查数据是否存在"""
        if type == "raw":
            path = os.path.join(self.raw_dir, f"{name}.parquet")
        elif type == "processed":
            path = os.path.join(self.processed_dir, f"{name}.parquet")
        else:
            return False
        return os.path.exists(path)
