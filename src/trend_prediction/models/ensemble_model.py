"""
集成模型 - 多种模型的集成预测
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import logging
from sklearn.ensemble import VotingRegressor, VotingClassifier
from sklearn.preprocessing import StandardScaler

from .base_model import BaseModel
from .lstm_model import LSTMModel
from .xgboost_model import XGBoostModel

logger = logging.getLogger(__name__)


class EnsembleModel(BaseModel):
    """集成预测模型"""
    
    def __init__(self, config: Dict):
        super().__init__(config)
        
        # 集成配置
        self.ensemble_config = config.get('ensemble', {
            'models': ['xgboost', 'lstm'],
            'weights': [0.6, 0.4],
            'voting': 'soft'  # 'hard' or 'soft'
        })
        
        self.models = {}
        self.scalers = {}
        self.model_weights = {}
        
        # 初始化模型
        self._initialize_models()
    
    def _initialize_models(self):
        """初始化各个模型"""
        models_config = self.ensemble_config['models']
        weights = self.ensemble_config['weights']
        
        for i, model_type in enumerate(models_config):
            model_weight = weights[i] if i < len(weights) else 1.0
            
            if model_type == 'xgboost':
                model = XGBoostModel(self.config)
                self.models['xgboost'] = model
                self.model_weights['xgboost'] = model_weight
            
            elif model_type == 'lstm':
                model = LSTMModel(self.config)
                self.models['lstm'] = model
                self.model_weights['lstm'] = model_weight
            
            elif model_type == 'transformer':
                # 这里可以添加Transformer模型
                pass
            
            else:
                logger.warning(f"不支持的模型类型: {model_type}")
        
        # 初始化sklearn集成模型
        self._initialize_sklearn_ensemble()
    
    def _initialize_sklearn_ensemble(self):
        """初始化sklearn集成模型"""
        # 这里可以添加基于sklearn的集成模型
        pass
    
    def train(self, 
              X_train: pd.DataFrame,
              y_train: pd.Series,
              X_val: Optional[pd.DataFrame] = None,
              y_val: Optional[pd.Series] = None) -> Dict:
        """训练集成模型"""
        # 确定任务类型
        self._determine_task_type(y_train)
        
        training_results = {}
        
        # 训练每个基础模型
        for model_name, model in self.models.items():
            logger.info(f"训练模型: {model_name}")
            
            try:
                # 划分训练数据（可以不同模型用不同特征）
                model_features = self._get_model_features(model_name, X_train)
                
                # 训练模型
                model_result = model.train(
                    model_features, y_train, 
                    X_val, y_val
                )
                
                training_results[model_name] = model_result
                logger.info(f"模型 {model_name} 训练完成")
                
            except Exception as e:
                logger.error(f"模型 {model_name} 训练失败: {e}")
                continue
        
        self.is_trained = True
        
        # 计算模型权重（基于验证集性能）
        if X_val is not None and y_val is not None:
            self._calculate_model_weights(X_val, y_val)
        
        return training_results
    
    def _get_model_features(self, model_name: str, X: pd.DataFrame) -> pd.DataFrame:
        """获取模型特定特征"""
        # 这里可以根据模型类型选择不同特征
        if model_name == 'lstm':
            # LSTM需要时序特征
            return X
        
        elif model_name == 'xgboost':
            # XGBoost可以使用所有特征
            return X
        
        else:
            return X
    
    def _calculate_model_weights(self, X_val: pd.DataFrame, y_val: pd.Series):
        """基于验证集性能计算模型权重"""
        model_performances = {}
        
        for model_name, model in self.models.items():
            if not model.is_trained:
                continue
            
            try:
                # 获取模型特征
                model_features = self._get_model_features(model_name, X_val)
                
                # 预测
                predictions, _ = model.predict(model_features)
                
                # 计算性能指标
                if self.task_type == 'regression':
                    from sklearn.metrics import mean_squared_error
                    mse = mean_squared_error(y_val, predictions)
                    performance = 1.0 / (1.0 + mse)  # MSE越小，性能越好
                
                elif self.task_type == 'classification':
                    from sklearn.metrics import accuracy_score
                    accuracy = accuracy_score(y_val, predictions)
                    performance = accuracy
                
                model_performances[model_name] = performance
            
            except Exception as e:
                logger.error(f"评估模型 {model_name} 性能失败: {e}")
                model_performances[model_name] = 0
        
        # 归一化权重
        total_performance = sum(model_performances.values())
        if total_performance > 0:
            for model_name, performance in model_performances.items():
                self.model_weights[model_name] = performance / total_performance
        
        logger.info(f"模型权重: {self.model_weights}")
    
    def predict(self, 
                X: pd.DataFrame,
                return_proba: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """集成预测"""
        if not self.is_trained:
            raise ValueError("模型未训练")
        
        all_predictions = []
        all_probabilities = []
        
        # 获取各个模型的预测
        for model_name, model in self.models.items():
            if not model.is_trained:
                continue
            
            try:
                # 获取模型特征
                model_features = self._get_model_features(model_name, X)
                
                # 预测
                predictions, probabilities = model.predict(model_features, return_proba)
                
                all_predictions.append(predictions)
                
                if probabilities is not None:
                    all_probabilities.append(probabilities)
            
            except Exception as e:
                logger.error(f"模型 {model_name} 预测失败: {e}")
                continue
        
        if not all_predictions:
            raise ValueError("所有模型预测失败")
        
        # 集成预测结果
        if self.task_type == 'regression':
            # 加权平均
            final_predictions = np.zeros_like(all_predictions[0])
            total_weight = 0
            
            for i, predictions in enumerate(all_predictions):
                model_name = list(self.models.keys())[i]
                weight = self.model_weights.get(model_name, 1.0 / len(all_predictions))
                
                final_predictions += predictions * weight
                total_weight += weight
            
            if total_weight > 0:
                final_predictions /= total_weight
            
            final_probabilities = None
        
        elif self.task_type == 'classification':
            if self.ensemble_config['voting'] == 'hard':
                # 硬投票
                predictions_array = np.array(all_predictions)
                final_predictions = np.apply_along_axis(
                    lambda x: np.argmax(np.bincount(x)),
                    axis=0,
                    arr=predictions_array.astype(int)
                )
            
            elif self.ensemble_config['voting'] == 'soft' and all_probabilities:
                # 软投票
                prob_array = np.array(all_probabilities)
                
                # 加权平均概率
                weighted_probs = np.zeros_like(prob_array[0])
                total_weight = 0
                
                for i, probs in enumerate(prob_array):
                    model_name = list(self.models.keys())[i]
                    weight = self.model_weights.get(model_name, 1.0 / len(prob_array))
                    
                    weighted_probs += probs * weight
                    total_weight += weight
                
                if total_weight > 0:
                    weighted_probs /= total_weight
                
                final_predictions = np.argmax(weighted_probs, axis=1)
                final_probabilities = weighted_probs if return_proba else None
            
            else:
                # 默认使用硬投票
                predictions_array = np.array(all_predictions)
                final_predictions = np.apply_along_axis(
                    lambda x: np.argmax(np.bincount(x)),
                    axis=0,
                    arr=predictions_array.astype(int)
                )
                final_probabilities = None
        
        return final_predictions, final_probabilities
    
    def predict_with_uncertainty(self,
                                X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        带不确定性的预测
        
        Args:
            X: 特征数据
            
        Returns:
            Tuple: (预测均值, 预测不确定性)
        """
        if not self.is_trained:
            raise ValueError("模型未训练")
        
        model_predictions = []
        
        for model_name, model in self.models.items():
            if not model.is_trained:
                continue
            
            try:
                model_features = self._get_model_features(model_name, X)
                predictions, _ = model.predict(model_features)
                model_predictions.append(predictions)
            
            except Exception as e:
                logger.error(f"模型 {model_name} 预测失败: {e}")
                continue
        
        if not model_predictions:
            raise ValueError("所有模型预测失败")
        
        # 计算均值和标准差
        predictions_array = np.array(model_predictions)
        mean_predictions = np.mean(predictions_array, axis=0)
        std_predictions = np.std(predictions_array, axis=0)
        
        # 计算不确定性得分
        uncertainty = std_predictions / (np.abs(mean_predictions) + 1e-6)
        
        return mean_predictions, uncertainty
    
    def save(self, path: str):
        """保存模型"""
        import pickle
        
        model_data = {
            'ensemble_config': self.ensemble_config,
            'model_weights': self.model_weights,
            'task_type': self.task_type,
            'num_classes': self.num_classes
        }
        
        # 保存各个模型
        for model_name, model in self.models.items():
            if model.is_trained:
                model_path = f"{path}_{model_name}.pkl"
                model.save(model_path)
                model_data[f'{model_name}_path'] = model_path
        
        # 保存集成配置
        with open(f"{path}_ensemble.pkl", 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"集成模型保存到: {path}")
    
    def load(self, path: str):
        """加载模型"""
        import pickle
        
        # 加载集成配置
        with open(f"{path}_ensemble.pkl", 'rb') as f:
            model_data = pickle.load(f)
        
        self.ensemble_config = model_data['ensemble_config']
        self.model_weights = model_data['model_weights']
        self.task_type = model_data['task_type']
        self.num_classes = model_data.get('num_classes', 2)
        
        # 加载各个模型
        for model_name in self.models.keys():
            model_path = model_data.get(f'{model_name}_path')
            if model_path:
                try:
                    self.models[model_name].load(model_path)
                    logger.info(f"加载模型: {model_name}")
                except Exception as e:
                    logger.error(f"加载模型 {model_name} 失败: {e}")
        
        self.is_trained = True
        logger.info(f"集成模型从 {path} 加载")
    
    def get_model_performance(self) -> pd.DataFrame:
        """获取模型性能"""
        performance_data = []
        
        for model_name, weight in self.model_weights.items():
            performance_data.append({
                'model': model_name,
                'weight': weight,
                'is_trained': self.models[model_name].is_trained if model_name in self.models else False
            })
        
        return pd.DataFrame(performance_data)
        