import pandas as pd
import numpy as np
from typing import Union, List, Dict
import os
import yaml
from .logger import log

class DataUtils:
    @staticmethod
    def load_yaml_config(config_path: str) -> Dict:
        """加载YAML配置文件"""
        if not os.path.exists(config_path):
            log.error(f"Config file not found: {config_path}")
            raise FileNotFoundError(f"Config file not found: {config_path}")
            
        with open(config_path, 'r', encoding='utf-8') as f:
            try:
                config = yaml.safe_load(f)
                return config
            except yaml.YAMLError as e:
                log.error(f"Error parsing YAML file: {e}")
                raise

    @staticmethod
    def save_df(df: pd.DataFrame, file_path: str, format: str = "parquet"):
        """保存DataFrame"""
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        if format == "csv":
            df.to_csv(file_path, index=False)
        elif format == "parquet":
            df.to_parquet(file_path, index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")
        log.info(f"Saved data to {file_path}")

    @staticmethod
    def load_df(file_path: str, format: str = "parquet") -> pd.DataFrame:
        """加载DataFrame"""
        if not os.path.exists(file_path):
            log.warning(f"File not found: {file_path}")
            return pd.DataFrame()
            
        if format == "csv":
            return pd.read_csv(file_path)
        elif format == "parquet":
            return pd.read_parquet(file_path)
        else:
            raise ValueError(f"Unsupported format: {format}")

    @staticmethod
    def normalize_data(df: pd.DataFrame, columns: List[str], method: str = "z-score") -> pd.DataFrame:
        """数据标准化"""
        df_norm = df.copy()
        if method == "z-score":
            for col in columns:
                mean = df[col].mean()
                std = df[col].std()
                if std != 0:
                    df_norm[col] = (df[col] - mean) / std
                else:
                    df_norm[col] = 0
        elif method == "min-max":
            for col in columns:
                min_val = df[col].min()
                max_val = df[col].max()
                if max_val != min_val:
                    df_norm[col] = (df[col] - min_val) / (max_val - min_val)
                else:
                    df_norm[col] = 0
        return df_norm
