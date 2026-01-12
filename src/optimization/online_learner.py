import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Callable
import warnings
from datetime import datetime, timedelta
from collections import deque
import pickle

from .optimizer import Optimizer, OptimizationResult

class OnlineLearner:
    """在线学习器"""
    
    def __init__(self, config: Dict):
        """
        初始化在线学习器
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.model = None
        self.feature_scaler = None
        self.label_scaler = None
        self.learning_history = []
        self.concept_drift_detector = ConceptDriftDetector(config)
        self.forgetting_mechanism = ForgettingMechanism(config)
        self.performance_buffer = deque(maxlen=config.get('performance_buffer_size', 100))
        
    def initialize_model(self, model_type: str = 'linear', **model_params):
        """初始化模型"""
        if model_type == 'linear':
            from sklearn.linear_model import SGDRegressor, SGDClassifier
            if self.config.get('problem_type', 'regression') == 'regression':
                self.model = SGDRegressor(**model_params)
            else:
                self.model = SGDClassifier(**model_params)
        
        elif model_type == 'random_forest':
            from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
            if self.config.get('problem_type', 'regression') == 'regression':
                self.model = RandomForestRegressor(**model_params)
            else:
                self.model = RandomForestClassifier(**model_params)
        
        elif model_type == 'neural_network':
            # 使用简单的MLP
            from sklearn.neural_network import MLPRegressor, MLPClassifier
            if self.config.get('problem_type', 'regression') == 'regression':
                self.model = MLPRegressor(**model_params)
            else:
                self.model = MLPClassifier(**model_params)
        
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")
    
    def learn_online(self,
                     X: np.ndarray,
                     y: np.ndarray,
                     sample_weight: Optional[np.ndarray] = None,
                     update_frequency: str = 'immediate',
                     **kwargs) -> Dict:
        """
        在线学习
        
        Args:
            X: 特征数据
            y: 目标变量
            sample_weight: 样本权重
            update_frequency: 更新频率 ('immediate', 'batch', 'adaptive')
            
        Returns:
            学习结果
        """
        if self.model is None:
            raise ValueError("模型未初始化，请先调用initialize_model()")
        
        learning_result = {
            'timestamp': datetime.now(),
            'samples_processed': len(X),
            'performance_metrics': {},
            'model_updates': {},
            'concept_drift_detected': False,
            'forgetting_applied': False
        }
        
        # 检查概念漂移
        if len(self.learning_history) > 0:
            drift_detected = self.concept_drift_detector.check_drift(X, y)
            learning_result['concept_drift_detected'] = drift_detected
            
            if drift_detected:
                # 概念漂移处理
                self._handle_concept_drift()
                learning_result['model_updates']['drift_handling'] = 'applied'
        
        # 应用遗忘机制
        forgetting_applied = self.forgetting_mechanism.apply_forgetting(
            self.model, X, y, self.learning_history
        )
        learning_result['forgetting_applied'] = forgetting_applied
        
        # 根据更新频率进行学习
        if update_frequency == 'immediate':
            # 逐样本更新
            for i in range(len(X)):
                if sample_weight is not None:
                    weight = sample_weight[i]
                else:
                    weight = 1.0
                
                self._update_model_single(X[i:i+1], y[i:i+1], weight, **kwargs)
        
        elif update_frequency == 'batch':
            # 批量更新
            self._update_model_batch(X, y, sample_weight, **kwargs)
        
        elif update_frequency == 'adaptive':
            # 自适应更新
            self._update_model_adaptive(X, y, sample_weight, **kwargs)
        
        # 评估模型性能
        if len(X) > 0:
            performance = self._evaluate_model_performance(X, y)
            learning_result['performance_metrics'] = performance
            self.performance_buffer.append(performance)
        
        # 记录学习历史
        learning_result['model_state'] = self._capture_model_state()
        self.learning_history.append(learning_result)
        
        # 触发模型优化（如果需要）
        if self._should_optimize_model():
            optimization_result = self._optimize_model_hyperparameters(X, y)
            learning_result['model_optimization'] = optimization_result
        
        return learning_result
    
    def _update_model_single(self, 
                           x: np.ndarray, 
                           y: np.ndarray, 
                           weight: float = 1.0,
                           **kwargs):
        """更新模型（单样本）"""
        try:
            # 检查模型是否支持partial_fit
            if hasattr(self.model, 'partial_fit'):
                classes = None
                if hasattr(self.model, 'classes_'):
                    classes = self.model.classes_
                
                self.model.partial_fit(x, y, classes=classes, sample_weight=[weight])
            else:
                # 如果不支持partial_fit，使用完整数据重新训练
                # 这里简化处理，实际应用中需要更复杂的逻辑
                warnings.warn("模型不支持partial_fit，在线学习效率较低")
        
        except Exception as e:
            warnings.warn(f"模型更新失败: {e}")
    
    def _update_model_batch(self,
                          X: np.ndarray,
                          y: np.ndarray,
                          sample_weight: Optional[np.ndarray] = None,
                          **kwargs):
        """更新模型（批量）"""
        try:
            # 检查模型是否支持partial_fit
            if hasattr(self.model, 'partial_fit'):
                classes = None
                if hasattr(self.model, 'classes_'):
                    classes = self.model.classes_
                
                self.model.partial_fit(X, y, classes=classes, sample_weight=sample_weight)
            else:
                # 重新训练模型
                self.model.fit(X, y, sample_weight=sample_weight)
        
        except Exception as e:
            warnings.warn(f"批量更新失败: {e}")
    
    def _update_model_adaptive(self,
                             X: np.ndarray,
                             y: np.ndarray,
                             sample_weight: Optional[np.ndarray] = None,
                             **kwargs):
        """自适应更新模型"""
        # 根据数据特性决定更新策略
        n_samples = len(X)
        
        if n_samples < 10:
            # 样本少，逐样本更新
            self._update_model_single(X, y, 
                                    weight=sample_weight[0] if sample_weight is not None else 1.0)
        
        elif n_samples < 100:
            # 样本适中，批量更新
            self._update_model_batch(X, y, sample_weight)
        
        else:
            # 样本多，使用mini-batch
            batch_size = min(32, n_samples // 10)
            
            for i in range(0, n_samples, batch_size):
                end_idx = min(i + batch_size, n_samples)
                
                X_batch = X[i:end_idx]
                y_batch = y[i:end_idx]
                
                if sample_weight is not None:
                    weight_batch = sample_weight[i:end_idx]
                else:
                    weight_batch = None
                
                self._update_model_batch(X_batch, y_batch, weight_batch)
    
    def _evaluate_model_performance(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """评估模型性能"""
        if self.model is None:
            return {}
        
        try:
            y_pred = self.model.predict(X)
            
            if self.config.get('problem_type', 'regression') == 'regression':
                # 回归问题指标
                from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
                
                mse = mean_squared_error(y, y_pred)
                mae = mean_absolute_error(y, y_pred)
                r2 = r2_score(y, y_pred)
                
                performance = {
                    'mse': mse,
                    'rmse': np.sqrt(mse),
                    'mae': mae,
                    'r2': r2,
                    'prediction_error': np.mean(np.abs(y - y_pred))
                }
            
            else:
                # 分类问题指标
                from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
                
                accuracy = accuracy_score(y, y_pred)
                precision = precision_score(y, y_pred, average='weighted', zero_division=0)
                recall = recall_score(y, y_pred, average='weighted', zero_division=0)
                f1 = f1_score(y, y_pred, average='weighted', zero_division=0)
                
                performance = {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1
                }
            
            return performance
            
        except Exception as e:
            warnings.warn(f"性能评估失败: {e}")
            return {}
    
    def _capture_model_state(self) -> Dict:
        """捕获模型状态"""
        if self.model is None:
            return {}
        
        state = {
            'model_type': type(self.model).__name__,
            'timestamp': datetime.now(),
            'model_params': self.model.get_params() if hasattr(self.model, 'get_params') else {}
        }
        
        # 捕获模型权重（如果可用）
        if hasattr(self.model, 'coef_'):
            state['coef'] = self.model.coef_.tolist() if hasattr(self.model.coef_, 'tolist') else self.model.coef_
        
        if hasattr(self.model, 'intercept_'):
            state['intercept'] = self.model.intercept_.tolist() if hasattr(self.model.intercept_, 'tolist') else self.model.intercept_
        
        if hasattr(self.model, 'feature_importances_'):
            state['feature_importances'] = self.model.feature_importances_.tolist()
        
        return state
    
    def _should_optimize_model(self) -> bool:
        """判断是否需要优化模型"""
        if len(self.performance_buffer) < 10:
            return False
        
        # 检查性能是否下降
        recent_performance = list(self.performance_buffer)
        recent_scores = [p.get('accuracy', p.get('r2', 0)) for p in recent_performance]
        
        if len(recent_scores) >= 5:
            # 检查最近5次性能是否持续下降
            recent_trend = np.polyfit(range(5), recent_scores[-5:], 1)[0]
            
            if recent_trend < -0.01:  # 性能持续下降
                return True
        
        # 检查是否达到优化间隔
        optimization_interval = self.config.get('optimization_interval', 1000)
        if len(self.learning_history) % optimization_interval == 0:
            return True
        
        return False
    
    def _optimize_model_hyperparameters(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """优化模型超参数"""
        optimization_result = {
            'optimization_performed': False,
            'improvement': 0.0,
            'old_parameters': {},
            'new_parameters': {}
        }
        
        if self.model is None or len(X) < 100:
            return optimization_result
        
        try:
            # 记录旧参数
            old_params = self.model.get_params() if hasattr(self.model, 'get_params') else {}
            old_performance = self._evaluate_model_performance(X, y)
            old_score = old_performance.get('accuracy', old_performance.get('r2', 0))
            
            # 简单的超参数优化
            if isinstance(self.model, (SGDRegressor, SGDClassifier)):
                # 调整学习率
                new_params = old_params.copy()
                
                # 根据性能调整学习率
                if old_score < 0.7:
                    # 性能较差，增加学习率
                    new_params['learning_rate'] = 'adaptive'
                    new_params['eta0'] = min(0.1, new_params.get('eta0', 0.01) * 1.5)
                else:
                    # 性能较好，减小学习率
                    new_params['learning_rate'] = 'constant'
                    new_params['eta0'] = max(0.001, new_params.get('eta0', 0.01) * 0.8)
                
                # 更新模型
                self.model.set_params(**new_params)
                self.model.fit(X, y)  # 重新训练
            
            elif isinstance(self.model, (RandomForestRegressor, RandomForestClassifier)):
                # 调整树的数量
                new_params = old_params.copy()
                
                if len(X) < 1000:
                    # 数据量小，减少树的数量
                    new_params['n_estimators'] = max(10, new_params.get('n_estimators', 100) // 2)
                else:
                    # 数据量大，增加树的数量
                    new_params['n_estimators'] = min(200, new_params.get('n_estimators', 100) * 2)
                
                # 更新模型
                self.model.set_params(**new_params)
                self.model.fit(X, y)
            
            # 评估新性能
            new_performance = self._evaluate_model_performance(X, y)
            new_score = new_performance.get('accuracy', new_performance.get('r2', 0))
            
            optimization_result.update({
                'optimization_performed': True,
                'improvement': new_score - old_score,
                'old_parameters': old_params,
                'new_parameters': new_params if 'new_params' in locals() else old_params,
                'old_score': old_score,
                'new_score': new_score
            })
        
        except Exception as e:
            warnings.warn(f"超参数优化失败: {e}")
        
        return optimization_result
    
    def _handle_concept_drift(self):
        """处理概念漂移"""
        drift_handling_strategy = self.config.get('drift_handling_strategy', 'retrain')
        
        if drift_handling_strategy == 'retrain':
            # 重置模型并重新训练
            if hasattr(self.model, 'partial_fit'):
                # 对于支持在线学习的模型，可以重置权重
                self._reset_model_weights()
            else:
                # 对于传统模型，可能需要重新初始化
                model_type = type(self.model).__name__
                self.initialize_model(model_type.lower().replace('regressor', '').replace('classifier', ''))
        
        elif drift_handling_strategy == 'ensemble':
            # 创建新的模型并加入集成
            self._add_to_ensemble()
        
        elif drift_handling_strategy == 'adaptive':
            # 自适应调整学习率
            self._adapt_learning_rate()
    
    def _reset_model_weights(self):
        """重置模型权重"""
        if hasattr(self.model, 'coef_'):
            # 重置线性模型权重
            if isinstance(self.model.coef_, np.ndarray):
                self.model.coef_ = np.random.randn(*self.model.coef_.shape) * 0.01
        
        if hasattr(self.model, 'intercept_'):
            if isinstance(self.model.intercept_, np.ndarray):
                self.model.intercept_ = np.zeros_like(self.model.intercept_)
    
    def _add_to_ensemble(self):
        """添加到集成"""
        # 这里简化处理，实际应用中需要维护模型集成
        warnings.warn("集成学习策略未完全实现")
    
    def _adapt_learning_rate(self):
        """调整学习率"""
        if hasattr(self.model, 'learning_rate'):
            # 增加学习率以更快适应新概念
            current_lr = self.model.learning_rate
            if hasattr(current_lr, '__call__'):
                # 如果是可调用的学习率，重置为初始值
                pass
            else:
                # 增加学习率
                self.model.learning_rate = min(1.0, current_lr * 1.5)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测"""
        if self.model is None:
            raise ValueError("模型未初始化")
        
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """预测概率"""
        if self.model is None:
            raise ValueError("模型未初始化")
        
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        else:
            warnings.warn("模型不支持概率预测")
            # 返回伪概率
            predictions = self.predict(X)
            if len(predictions.shape) == 1:
                # 二分类问题
                proba = np.zeros((len(predictions), 2))
                proba[:, 0] = 1 - predictions
                proba[:, 1] = predictions
                return proba
            else:
                return predictions
    
    def get_learning_summary(self) -> Dict:
        """获取学习摘要"""
        if not self.learning_history:
            return {}
        
        summary = {
            'total_learning_episodes': len(self.learning_history),
            'first_learning_time': self.learning_history[0]['timestamp'],
            'last_learning_time': self.learning_history[-1]['timestamp'],
            'total_samples_processed': sum(h['samples_processed'] for h in self.learning_history),
            'concept_drift_detections': sum(1 for h in self.learning_history if h['concept_drift_detected']),
            'model_optimizations': sum(1 for h in self.learning_history if 'model_optimization' in h),
            'performance_trend': self._analyze_performance_trend()
        }
        
        # 添加最近的性能
        if self.performance_buffer:
            recent_performance = list(self.performance_buffer)[-1]
            summary['recent_performance'] = recent_performance
        
        return summary
    
    def _analyze_performance_trend(self) -> Dict:
        """分析性能趋势"""
        if len(self.performance_buffer) < 2:
            return {}
        
        performance_scores = []
        for perf in self.performance_buffer:
            score = perf.get('accuracy', perf.get('r2', 0))
            performance_scores.append(score)
        
        # 计算趋势
        x = np.arange(len(performance_scores))
        slope, intercept = np.polyfit(x, performance_scores, 1)
        
        # 计算波动性
        volatility = np.std(performance_scores)
        
        return {
            'trend_slope': slope,
            'trend_direction': 'improving' if slope > 0.001 else 'declining' if slope < -0.001 else 'stable',
            'average_performance': np.mean(performance_scores),
            'performance_volatility': volatility,
            'min_performance': np.min(performance_scores),
            'max_performance': np.max(performance_scores)
        }
    
    def save_learner(self, filepath: str):
        """保存学习器"""
        learner_state = {
            'model': self.model,
            'config': self.config,
            'learning_history': self.learning_history,
            'performance_buffer': list(self.performance_buffer),
            'concept_drift_detector': self.concept_drift_detector,
            'forgetting_mechanism': self.forgetting_mechanism
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(learner_state, f)
    
    def load_learner(self, filepath: str):
        """加载学习器"""
        with open(filepath, 'rb') as f:
            learner_state = pickle.load(f)
        
        self.model = learner_state.get('model')
        self.config = learner_state.get('config', {})
        self.learning_history = learner_state.get('learning_history', [])
        self.performance_buffer = deque(
            learner_state.get('performance_buffer', []),
            maxlen=self.config.get('performance_buffer_size', 100)
        )
        self.concept_drift_detector = learner_state.get('concept_drift_detector', ConceptDriftDetector(self.config))
        self.forgetting_mechanism = learner_state.get('forgetting_mechanism', ForgettingMechanism(self.config))
    
    def plot_learning_progress(self, save_path: Optional[str] = None):
        """绘制学习进度"""
        import matplotlib.pyplot as plt
        
        if not self.learning_history:
            print("没有学习历史数据")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # 1. 性能趋势图
        ax1 = axes[0, 0]
        performance_scores = []
        timestamps = []
        
        for history in self.learning_history:
            perf = history.get('performance_metrics', {})
            score = perf.get('accuracy', perf.get('r2', 0))
            performance_scores.append(score)
            timestamps.append(history['timestamp'])
        
        if performance_scores:
            ax1.plot(timestamps, performance_scores, 'b-', marker='o', markersize=3)
            ax1.set_xlabel('时间')
            ax1.set_ylabel('性能分数')
            ax1.set_title('在线学习性能趋势')
            ax1.grid(True, alpha=0.3)
            ax1.tick_params(axis='x', rotation=45)
        
        # 2. 概念漂移检测
        ax2 = axes[0, 1]
        drift_points = []
        drift_timestamps = []
        
        for i, history in enumerate(self.learning_history):
            if history.get('concept_drift_detected', False):
                drift_points.append(i)
                drift_timestamps.append(history['timestamp'])
        
        if drift_points:
            ax2.scatter(drift_timestamps, [1] * len(drift_points), color='red', s=100, marker='x')
            ax2.set_xlabel('时间')
            ax2.set_ylabel('概念漂移')
            ax2.set_title('概念漂移检测点')
            ax2.set_yticks([0, 1])
            ax2.set_yticklabels(['无漂移', '有漂移'])
            ax2.grid(True, alpha=0.3)
            ax2.tick_params(axis='x', rotation=45)
        
        # 3. 样本处理量
        ax3 = axes[1, 0]
        samples_processed = [h['samples_processed'] for h in self.learning_history]
        cumulative_samples = np.cumsum(samples_processed)
        
        ax3.plot(timestamps, cumulative_samples, 'g-')
        ax3.set_xlabel('时间')
        ax3.set_ylabel('累计处理样本数')
        ax3.set_title('样本处理进度')
        ax3.grid(True, alpha=0.3)
        ax3.tick_params(axis='x', rotation=45)
        
        # 4. 模型优化次数
        ax4 = axes[1, 1]
        optimization_counts = []
        cumulative_optimizations = []
        
        optimization_count = 0
        for history in self.learning_history:
            if 'model_optimization' in history:
                optimization_count += 1
            optimization_counts.append(optimization_count)
            cumulative_optimizations.append(optimization_count)
        
        ax4.plot(timestamps, cumulative_optimizations, 'purple-')
        ax4.set_xlabel('时间')
        ax4.set_ylabel('累计优化次数')
        ax4.set_title('模型优化历史')
        ax4.grid(True, alpha=0.3)
        ax4.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存至: {save_path}")
        
        plt.show()


class ConceptDriftDetector:
    """概念漂移检测器"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.window_size = config.get('drift_window_size', 100)
        self.drift_threshold = config.get('drift_threshold', 0.1)
        self.data_buffer = deque(maxlen=self.window_size)
        self.label_buffer = deque(maxlen=self.window_size)
        
    def check_drift(self, X: np.ndarray, y: np.ndarray) -> bool:
        """检查概念漂移"""
        if len(self.data_buffer) < self.window_size:
            # 缓冲区不足，积累数据
            for i in range(len(X)):
                self.data_buffer.append(X[i])
                self.label_buffer.append(y[i])
            return False
        
        # 提取旧数据和新数据
        old_data = np.array(list(self.data_buffer))
        old_labels = np.array(list(self.label_buffer))
        new_data = X
        new_labels = y
        
        # 更新缓冲区
        for i in range(len(X)):
            self.data_buffer.append(X[i])
            self.label_buffer.append(y[i])
        
        # 检查数据分布漂移
        data_drift = self._check_data_distribution_drift(old_data, new_data)
        
        # 检查标签分布漂移
        label_drift = self._check_label_distribution_drift(old_labels, new_labels)
        
        # 检查性能漂移（如果模型可用）
        performance_drift = False
        
        return data_drift or label_drift or performance_drift
    
    def _check_data_distribution_drift(self, old_data: np.ndarray, new_data: np.ndarray) -> bool:
        """检查数据分布漂移"""
        if old_data.shape[1] != new_data.shape[1]:
            return False
        
        # 使用KL散度或统计检验检查分布变化
        try:
            from scipy import stats
            
            drift_detected = False
            n_features = old_data.shape[1]
            
            for i in range(min(n_features, 10)):  # 检查前10个特征
                old_feature = old_data[:, i]
                new_feature = new_data[:, i]
                
                # 使用KS检验
                ks_stat, ks_pvalue = stats.ks_2samp(old_feature, new_feature)
                
                if ks_pvalue < self.drift_threshold:
                    drift_detected = True
                    break
            
            return drift_detected
            
        except Exception as e:
            warnings.warn(f"数据分布漂移检测失败: {e}")
            return False
    
    def _check_label_distribution_drift(self, old_labels: np.ndarray, new_labels: np.ndarray) -> bool:
        """检查标签分布漂移"""
        try:
            from scipy import stats
            
            # 对于分类问题，检查类别分布
            if len(np.unique(old_labels)) > 2 or len(np.unique(new_labels)) > 2:
                # 多分类问题，使用卡方检验
                old_counts = np.bincount(old_labels.astype(int))
                new_counts = np.bincount(new_labels.astype(int), minlength=len(old_counts))
                
                chi2, pvalue = stats.chisquare(new_counts, old_counts)
                
                return pvalue < self.drift_threshold
            else:
                # 二分类问题，检查比例变化
                old_positive = np.mean(old_labels)
                new_positive = np.mean(new_labels)
                
                proportion_change = abs(new_positive - old_positive)
                
                return proportion_change > self.drift_threshold
            
        except Exception as e:
            warnings.warn(f"标签分布漂移检测失败: {e}")
            return False


class ForgettingMechanism:
    """遗忘机制"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.forgetting_rate = config.get('forgetting_rate', 0.01)
        self.importance_threshold = config.get('importance_threshold', 0.1)
        self.age_decay = config.get('age_decay', 0.95)
        
    def apply_forgetting(self, 
                        model: Any,
                        new_data: np.ndarray,
                        new_labels: np.ndarray,
                        learning_history: List[Dict]) -> bool:
        """应用遗忘机制"""
        forgetting_applied = False
        
        # 1. 基于重要性的遗忘
        if self.config.get('importance_based_forgetting', False):
            forgetting_applied |= self._importance_based_forgetting(model)
        
        # 2. 基于时间的遗忘
        if self.config.get('time_based_forgetting', False):
            forgetting_applied |= self._time_based_forgetting(learning_history)
        
        # 3. 基于性能的遗忘
        if self.config.get('performance_based_forgetting', False):
            forgetting_applied |= self._performance_based_forgetting(model, new_data, new_labels)
        
        return forgetting_applied
    
    def _importance_based_forgetting(self, model: Any) -> bool:
        """基于重要性的遗忘"""
        if not hasattr(model, 'coef_'):
            return False
        
        try:
            # 对线性模型，遗忘不重要的权重
            if isinstance(model.coef_, np.ndarray):
                # 计算权重的重要性（绝对值）
                importance = np.abs(model.coef_)
                
                # 找到不重要的权重
                if importance.ndim == 1:
                    # 一维权重
                    unimportant_mask = importance < self.importance_threshold
                    if np.any(unimportant_mask):
                        model.coef_[unimportant_mask] *= self.forgetting_rate
                        return True
                else:
                    # 多维权重
                    for i in range(model.coef_.shape[0]):
                        unimportant_mask = importance[i] < self.importance_threshold
                        if np.any(unimportant_mask):
                            model.coef_[i, unimportant_mask] *= self.forgetting_rate
                    return True
            
            return False
            
        except Exception as e:
            warnings.warn(f"基于重要性的遗忘失败: {e}")
            return False
    
    def _time_based_forgetting(self, learning_history: List[Dict]) -> bool:
        """基于时间的遗忘"""
        # 这里实现基于学习历史的遗忘
        # 例如，降低旧知识的影响
        return False
    
    def _performance_based_forgetting(self, 
                                     model: Any,
                                     new_data: np.ndarray,
                                     new_labels: np.ndarray) -> bool:
        """基于性能的遗忘"""
        # 如果在新数据上性能下降，触发遗忘
        try:
            from sklearn.metrics import accuracy_score
            
            predictions = model.predict(new_data)
            accuracy = accuracy_score(new_labels, predictions)
            
            if accuracy < 0.5:  # 性能较差
                # 重置部分权重
                if hasattr(model, 'coef_'):
                    if isinstance(model.coef_, np.ndarray):
                        # 随机重置一部分权重
                        reset_mask = np.random.rand(*model.coef_.shape) < 0.1
                        model.coef_[reset_mask] = np.random.randn(np.sum(reset_mask)) * 0.01
                        return True
            
            return False
            
        except Exception as e:
            warnings.warn(f"基于性能的遗忘失败: {e}")
            return False
