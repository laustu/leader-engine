"""
走势预测模块
预测龙头股未来3-5日走势
"""

from .predictor import BasePredictor, PredictorFactory
from .feature_constructor import FeatureConstructor
from .forecast_analyzer import ForecastAnalyzer

# 模型导入
from .models.base_model import BaseModel
from .models.lstm_model import LSTMModel
from .models.xgboost_model import XGBoostModel
from .models.transformer_model import TransformerModel
from .models.ensemble_model import EnsembleModel
from .models.model_factory import ModelFactory

# 训练器导入
from .trainers.base_trainer import BaseTrainer
from .trainers.rolling_trainer import RollingTrainer

# 预测器导入
from .forecasters.daily_forecaster import DailyForecaster
from .forecasters.intraday_forecaster import IntradayForecaster

__all__ = [
    'BasePredictor', 'PredictorFactory', 'FeatureConstructor', 'ForecastAnalyzer',
    'BaseModel', 'LSTMModel', 'XGBoostModel', 'TransformerModel', 'EnsembleModel', 'ModelFactory',
    'BaseTrainer', 'RollingTrainer',
    'DailyForecaster', 'IntradayForecaster'
]