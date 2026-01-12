"""
预测器基类 - 定义预测器接口
"""
import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime, timedelta
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ForecastResult:
    """预测结果数据类"""
    stock_code: str
    forecast_date: datetime
    predictions: List[float]  # 未来N日预测值
    probabilities: List[float]  # 预测置信度
    confidence: float  # 总体置信度
    direction: str  # 方向: 'up', 'down', 'neutral'
    features: Dict[str, float]  # 使用的特征
    model_info: Dict[str, Any]  # 模型信息


class BasePredictor(ABC):
    """预测器基类"""
    
    def __init__(self, config: Dict):
        """
        初始化预测器
        
        Args:
            config: 预测器配置
        """
        self.config = config
        self.model = None
        self.feature_constructor = None
        self.is_trained = False
        
    @abstractmethod
    def train(self, 
              X_train: pd.DataFrame,
              y_train: pd.Series,
              X_val: Optional[pd.DataFrame] = None,
              y_val: Optional[pd.Series] = None) -> Dict:
        """
        训练模型
        
        Returns:
            Dict: 训练结果
        """
        pass
    
    @abstractmethod
    def predict(self, 
                X: pd.DataFrame,
                return_proba: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        预测
        
        Args:
            X: 特征数据
            return_proba: 是否返回概率
            
        Returns:
            Tuple: (预测值, 概率)
        """
        pass
    
    @abstractmethod
    def save(self, path: str):
        """保存模型"""
        pass
    
    @abstractmethod
    def load(self, path: str):
        """加载模型"""
        pass
    
    def prepare_features(self, 
                        stock_data: pd.DataFrame,
                        market_data: Optional[pd.DataFrame] = None,
                        sector_data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        准备特征
        
        Args:
            stock_data: 个股数据
            market_data: 市场数据
            sector_data: 板块数据
            
        Returns:
            DataFrame: 特征数据
        """
        if self.feature_constructor is None:
            from .feature_constructor import FeatureConstructor
            self.feature_constructor = FeatureConstructor(self.config)
        
        features = self.feature_constructor.create_features(
            stock_data, market_data, sector_data
        )
        
        return features
    
    def forecast_multi_days(self,
                           stock_code: str,
                           stock_data: pd.DataFrame,
                           forecast_days: int = 5,
                           market_data: Optional[pd.DataFrame] = None,
                           sector_data: Optional[pd.DataFrame] = None) -> ForecastResult:
        """
        多日预测
        
        Args:
            stock_code: 股票代码
            stock_data: 历史数据
            forecast_days: 预测天数
            market_data: 市场数据
            sector_data: 板块数据
            
        Returns:
            ForecastResult: 预测结果
        """
        if not self.is_trained:
            raise ValueError("模型未训练，请先训练模型")
        
        # 准备特征
        features = self.prepare_features(stock_data, market_data, sector_data)
        
        if features.empty:
            logger.warning(f"股票 {stock_code} 特征为空")
            return None
        
        # 获取最近的特征
        recent_features = features.iloc[-1:].copy()
        
        # 预测
        predictions = []
        probabilities = []
        
        # 单步预测（简化，实际应为多步预测）
        for i in range(forecast_days):
            # 预测下一天
            pred, proba = self.predict(recent_features, return_proba=True)
            
            predictions.append(float(pred[0]))
            
            if proba is not None:
                probabilities.append(float(proba[0][1] if proba.shape[1] > 1 else proba[0]))
            else:
                probabilities.append(0.5)
            
            # 更新特征（实际应用中需要递归更新）
            # 这里简化处理
        
        # 计算总体方向
        avg_prediction = np.mean(predictions)
        if avg_prediction > 0.02:
            direction = 'up'
        elif avg_prediction < -0.02:
            direction = 'down'
        else:
            direction = 'neutral'
        
        # 计算总体置信度
        avg_confidence = np.mean(probabilities)
        
        # 特征重要性（如果有）
        feature_importance = self._get_feature_importance() if hasattr(self, '_get_feature_importance') else {}
        
        result = ForecastResult(
            stock_code=stock_code,
            forecast_date=datetime.now(),
            predictions=predictions,
            probabilities=probabilities,
            confidence=avg_confidence,
            direction=direction,
            features=feature_importance,
            model_info={
                'model_type': self.__class__.__name__,
                'forecast_days': forecast_days
            }
        )
        
        return result
    
    def evaluate(self,
                 X_test: pd.DataFrame,
                 y_test: pd.Series,
                 metrics: List[str] = ['mae', 'mse', 'r2']) -> Dict:
        """
        评估模型
        
        Args:
            X_test: 测试特征
            y_test: 测试标签
            metrics: 评估指标
            
        Returns:
            Dict: 评估结果
        """
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        
        predictions, _ = self.predict(X_test)
        
        results = {}
        
        if 'mae' in metrics:
            results['mae'] = mean_absolute_error(y_test, predictions)
        if 'mse' in metrics:
            results['mse'] = mean_squared_error(y_test, predictions)
        if 'rmse' in metrics:
            results['rmse'] = np.sqrt(mean_squared_error(y_test, predictions))
        if 'r2' in metrics:
            results['r2'] = r2_score(y_test, predictions)
        
        # 方向准确率
        if len(predictions) > 0:
            y_dir = np.where(y_test > 0, 1, 0)
            pred_dir = np.where(predictions > 0, 1, 0)
            accuracy = np.mean(y_dir == pred_dir)
            results['direction_accuracy'] = accuracy
        
        return results


class PredictorFactory:
    """预测器工厂"""
    
    @staticmethod
    def create_predictor(predictor_type: str, config: Dict) -> BasePredictor:
        """
        创建预测器
        
        Args:
            predictor_type: 预测器类型
            config: 配置
            
        Returns:
            BasePredictor: 预测器实例
        """
        predictor_map = {
            'lstm': LSTMModel,
            'xgboost': XGBoostModel,
            'transformer': TransformerModel,
            'ensemble': EnsembleModel
        }
        
        if predictor_type not in predictor_map:
            raise ValueError(f"不支持的预测器类型: {predictor_type}")
        
        predictor_class = predictor_map[predictor_type]
        return predictor_class(config)
    
    @staticmethod
    def create_ensemble_predictor(config: Dict) -> EnsembleModel:
        """创建集成预测器"""
        return EnsembleModel(config)
