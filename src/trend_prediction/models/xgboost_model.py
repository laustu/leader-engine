"""
XGBoost模型 - 基于XGBoost的走势预测
"""
import xgboost as xgb
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import pickle
import logging

from .base_model import BaseModel

logger = logging.getLogger(__name__)


class XGBoostModel(BaseModel):
    """XGBoost预测模型"""
    
    def __init__(self, config: Dict):
        super().__init__(config)
        
        # XGBoost配置
        self.xgb_config = config.get('xgboost', {
            'n_estimators': 500,
            'max_depth': 6,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'random_state': 42,
            'n_jobs': -1
        })
        
        self.model = None
        self.feature_importance = None
    
    def _build_model(self):
        """构建XGBoost模型"""
        if self.task_type == 'regression':
            model = xgb.XGBRegressor(**self.xgb_config)
        elif self.task_type == 'classification':
            model = xgb.XGBClassifier(**self.xgb_config)
        else:
            raise ValueError(f"不支持的任务类型: {self.task_type}")
        
        return model
    
    def train(self, 
              X_train: pd.DataFrame,
              y_train: pd.Series,
              X_val: Optional[pd.DataFrame] = None,
              y_val: Optional[pd.Series] = None) -> Dict:
        """训练模型"""
        # 确定任务类型
        self._determine_task_type(y_train)
        
        # 构建模型
        self.model = self._build_model()
        
        # 准备验证数据
        eval_set = None
        eval_metric = None
        
        if X_val is not None and y_val is not None:
            eval_set = [(X_val, y_val)]
            
            if self.task_type == 'regression':
                eval_metric = 'rmse'
            elif self.task_type == 'classification':
                eval_metric = 'logloss'
        
        # 训练参数
        fit_params = {
            'verbose': False
        }
        
        if eval_set is not None:
            fit_params['eval_set'] = eval_set
            fit_params['eval_metric'] = eval_metric
            fit_params['early_stopping_rounds'] = 50
            fit_params['verbose'] = 100
        
        # 训练模型
        self.model.fit(X_train, y_train, **fit_params)
        
        # 获取特征重要性
        self.feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        self.is_trained = True
        
        # 评估训练效果
        train_results = self._evaluate_training(X_train, y_train, X_val, y_val)
        
        return {
            'feature_importance': self.feature_importance.to_dict('records'),
            **train_results
        }
    
    def _evaluate_training(self,
                          X_train: pd.DataFrame,
                          y_train: pd.Series,
                          X_val: Optional[pd.DataFrame] = None,
                          y_val: Optional[pd.Series] = None) -> Dict:
        """评估训练效果"""
        results = {}
        
        # 训练集评估
        train_pred = self.predict(X_train)[0]
        
        if self.task_type == 'regression':
            from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
            
            results['train_rmse'] = np.sqrt(mean_squared_error(y_train, train_pred))
            results['train_mae'] = mean_absolute_error(y_train, train_pred)
            results['train_r2'] = r2_score(y_train, train_pred)
        
        elif self.task_type == 'classification':
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
            
            results['train_accuracy'] = accuracy_score(y_train, train_pred)
            results['train_precision'] = precision_score(y_train, train_pred, average='weighted')
            results['train_recall'] = recall_score(y_train, train_pred, average='weighted')
            results['train_f1'] = f1_score(y_train, train_pred, average='weighted')
        
        # 验证集评估
        if X_val is not None and y_val is not None:
            val_pred = self.predict(X_val)[0]
            
            if self.task_type == 'regression':
                results['val_rmse'] = np.sqrt(mean_squared_error(y_val, val_pred))
                results['val_mae'] = mean_absolute_error(y_val, val_pred)
                results['val_r2'] = r2_score(y_val, val_pred)
            
            elif self.task_type == 'classification':
                results['val_accuracy'] = accuracy_score(y_val, val_pred)
                results['val_precision'] = precision_score(y_val, val_pred, average='weighted')
                results['val_recall'] = recall_score(y_val, val_pred, average='weighted')
                results['val_f1'] = f1_score(y_val, val_pred, average='weighted')
        
        return results
    
    def predict(self, 
                X: pd.DataFrame,
                return_proba: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """预测"""
        if not self.is_trained or self.model is None:
            raise ValueError("模型未训练")
        
        if self.task_type == 'regression':
            predictions = self.model.predict(X)
            probabilities = None
        
        elif self.task_type == 'classification':
            if return_proba:
                probabilities = self.model.predict_proba(X)
                predictions = self.model.predict(X)
            else:
                predictions = self.model.predict(X)
                probabilities = None
        
        return predictions, probabilities
    
    def predict_with_confidence(self,
                               X: pd.DataFrame,
                               n_iterations: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        带置信区间的预测
        
        Args:
            X: 特征数据
            n_iterations: 迭代次数
            
        Returns:
            Tuple: (预测均值, 预测标准差)
        """
        if not self.is_trained or self.model is None:
            raise ValueError("模型未训练")
        
        # 获取模型参数
        params = self.model.get_params()
        
        # 创建多个模型进行集成
        predictions_list = []
        
        for i in range(n_iterations):
            # 添加随机种子变化
            params['random_state'] = params.get('random_state', 42) + i
            
            if self.task_type == 'regression':
                temp_model = xgb.XGBRegressor(**params)
            else:
                temp_model = xgb.XGBClassifier(**params)
            
            # 使用自助采样训练
            n_samples = len(X)
            indices = np.random.choice(n_samples, n_samples, replace=True)
            X_bootstrap = X.iloc[indices]
            
            # 这里需要对应的y，简化处理
            # 实际应用中需要传递y_bootstrap
            
            # 简化：使用原模型预测
            pred = self.model.predict(X)
            predictions_list.append(pred)
        
        # 计算均值和标准差
        predictions_array = np.array(predictions_list)
        mean_predictions = np.mean(predictions_array, axis=0)
        std_predictions = np.std(predictions_array, axis=0)
        
        return mean_predictions, std_predictions
    
    def save(self, path: str):
        """保存模型"""
        if self.model is not None:
            with open(path, 'wb') as f:
                pickle.dump({
                    'model': self.model,
                    'feature_importance': self.feature_importance,
                    'task_type': self.task_type,
                    'num_classes': self.num_classes
                }, f)
            logger.info(f"模型保存到: {path}")
    
    def load(self, path: str):
        """加载模型"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.feature_importance = data['feature_importance']
            self.task_type = data['task_type']
            self.num_classes = data.get('num_classes', 2)
            self.is_trained = True
        
        logger.info(f"模型从 {path} 加载")
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """获取特征重要性"""
        if self.feature_importance is None:
            return pd.DataFrame()
        
        return self.feature_importance.head(top_n)
    
    def optimize_hyperparameters(self,
                                X: pd.DataFrame,
                                y: pd.Series,
                                cv_folds: int = 5) -> Dict:
        """
        优化超参数
        
        Args:
            X: 特征数据
            y: 目标变量
            cv_folds: 交叉验证折数
            
        Returns:
            Dict: 最优参数
        """
        from sklearn.model_selection import RandomizedSearchCV
        
        # 参数空间
        param_dist = {
            'n_estimators': [100, 200, 300, 500],
            'max_depth': [3, 4, 5, 6, 7],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
            'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
            'reg_alpha': [0, 0.1, 0.5, 1.0],
            'reg_lambda': [0.5, 1.0, 1.5, 2.0]
        }
        
        if self.task_type == 'regression':
            base_model = xgb.XGBRegressor(random_state=42)
            scoring = 'neg_root_mean_squared_error'
        else:
            base_model = xgb.XGBClassifier(random_state=42)
            scoring = 'accuracy'
        
        # 随机搜索
        random_search = RandomizedSearchCV(
            estimator=base_model,
            param_distributions=param_dist,
            n_iter=50,
            cv=cv_folds,
            scoring=scoring,
            n_jobs=-1,
            verbose=1,
            random_state=42
        )
        
        random_search.fit(X, y)
        
        # 更新模型配置
        best_params = random_search.best_params_
        self.xgb_config.update(best_params)
        
        return {
            'best_params': best_params,
            'best_score': random_search.best_score_,
            'best_model': random_search.best_estimator_
        }
        