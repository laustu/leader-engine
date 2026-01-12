import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from datetime import datetime
import warnings
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score,
    confusion_matrix, classification_report, roc_auc_score
)
from scipy import stats

class PredictionEvaluator:
    """预测评估器"""
    
    def __init__(self, config: Dict):
        """
        初始化预测评估器
        
        Args:
            config: 配置字典
        """
        self.config = config
        
    def evaluate_classification(self, 
                               y_true: np.ndarray,
                               y_pred: np.ndarray,
                               y_prob: Optional[np.ndarray] = None) -> Dict:
        """
        评估分类预测
        
        Args:
            y_true: 真实标签
            y_pred: 预测标签
            y_prob: 预测概率（可选）
            
        Returns:
            分类评估指标
        """
        if len(y_true) == 0 or len(y_pred) == 0:
            return {}
        
        # 基础指标
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        # 混淆矩阵
        cm = confusion_matrix(y_true, y_pred)
        
        # 分类报告
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm.tolist(),
            'classification_report': report
        }
        
        # AUC（如果提供了概率）
        if y_prob is not None and len(y_prob.shape) > 1 and y_prob.shape[1] > 1:
            try:
                auc = roc_auc_score(y_true, y_prob, multi_class='ovr')
                metrics['auc'] = auc
            except:
                pass
        
        # 计算每个类别的指标
        if cm.shape[0] > 1:
            class_metrics = self._calculate_class_metrics(cm)
            metrics['class_metrics'] = class_metrics
        
        return metrics
    
    def _calculate_class_metrics(self, cm: np.ndarray) -> Dict:
        """计算每个类别的指标"""
        n_classes = cm.shape[0]
        class_metrics = {}
        
        for i in range(n_classes):
            tp = cm[i, i]
            fp = cm[:, i].sum() - tp
            fn = cm[i, :].sum() - tp
            tn = cm.sum() - (tp + fp + fn)
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            class_metrics[str(i)] = {
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'support': cm[i, :].sum()
            }
        
        return class_metrics
    
    def evaluate_regression(self, 
                           y_true: np.ndarray,
                           y_pred: np.ndarray) -> Dict:
        """
        评估回归预测
        
        Args:
            y_true: 真实值
            y_pred: 预测值
            
        Returns:
            回归评估指标
        """
        if len(y_true) == 0 or len(y_pred) == 0:
            return {}
        
        # 误差指标
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100  # 避免除零
        
        # R方
        r2 = r2_score(y_true, y_pred)
        
        # 其他统计指标
        correlation = np.corrcoef(y_true, y_pred)[0, 1]
        
        # 方向准确性
        direction_acc = self._calculate_direction_accuracy(y_true, y_pred)
        
        # 误差分布统计
        errors = y_pred - y_true
        error_stats = {
            'mean': np.mean(errors),
            'std': np.std(errors),
            'skewness': stats.skew(errors),
            'kurtosis': stats.kurtosis(errors),
            'max_error': np.max(np.abs(errors)),
            'median_abs_error': np.median(np.abs(errors))
        }
        
        metrics = {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'mape': mape,
            'r2': r2,
            'correlation': correlation,
            'direction_accuracy': direction_acc,
            'error_stats': error_stats
        }
        
        return metrics
    
    def _calculate_direction_accuracy(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """计算方向准确性"""
        if len(y_true) < 2:
            return 0.0
        
        # 计算真实和预测的方向（涨/跌/平）
        true_direction = np.sign(np.diff(y_true))
        pred_direction = np.sign(np.diff(y_pred))
        
        # 排除平的情况
        mask = (true_direction != 0) & (pred_direction != 0)
        if mask.sum() > 0:
            accuracy = (true_direction[mask] == pred_direction[mask]).mean()
        else:
            accuracy = 0.0
        
        return accuracy
    
    def evaluate_probability_calibration(self,
                                        y_true: np.ndarray,
                                        y_prob: np.ndarray,
                                        n_bins: int = 10) -> Dict:
        """
        评估概率校准
        
        Args:
            y_true: 真实标签（二分类）
            y_prob: 预测概率
            n_bins: 分箱数量
            
        Returns:
            校准评估指标
        """
        if len(y_true) == 0 or len(y_prob) == 0:
            return {}
        
        # 确保是二分类
        if len(np.unique(y_true)) != 2:
            return {'error': '需要二分类数据'}
        
        # 分箱
        bins = np.linspace(0, 1, n_bins + 1)
        bin_indices = np.digitize(y_prob, bins) - 1
        bin_indices = np.clip(bin_indices, 0, n_bins - 1)
        
        calibration_data = []
        for i in range(n_bins):
            mask = bin_indices == i
            if mask.sum() > 0:
                mean_prob = y_prob[mask].mean()
                mean_actual = y_true[mask].mean()
                calibration_data.append({
                    'bin': i,
                    'mean_predicted': mean_prob,
                    'mean_actual': mean_actual,
                    'count': mask.sum(),
                    'calibration_error': abs(mean_prob - mean_actual)
                })
        
        # 计算校准误差
        calibration_errors = [d['calibration_error'] for d in calibration_data]
        ece = np.average(calibration_errors, 
                        weights=[d['count'] for d in calibration_data])
        
        # Brier分数
        brier = np.mean((y_prob - y_true) ** 2)
        
        # 可靠性图数据
        reliability_data = pd.DataFrame(calibration_data)
        
        metrics = {
            'expected_calibration_error': ece,
            'brier_score': brier,
            'reliability_data': reliability_data.to_dict('records'),
            'calibration_summary': {
                'avg_calibration_error': np.mean(calibration_errors),
                'max_calibration_error': np.max(calibration_errors),
                'min_calibration_error': np.min(calibration_errors)
            }
        }
        
        return metrics
    
    def evaluate_ranking(self,
                        true_ranks: np.ndarray,
                        pred_ranks: np.ndarray,
                        top_k: List[int] = [1, 3, 5, 10]) -> Dict:
        """
        评估排名预测
        
        Args:
            true_ranks: 真实排名
            pred_ranks: 预测排名
            top_k: 评估的K值列表
            
        Returns:
            排名评估指标
        """
        if len(true_ranks) == 0 or len(pred_ranks) == 0:
            return {}
        
        # 计算Top-K准确率
        top_k_acc = {}
        for k in top_k:
            if k <= len(pred_ranks):
                top_pred = pred_ranks[:k]
                top_true = true_ranks[:k]
                overlap = len(set(top_pred) & set(top_true))
                accuracy = overlap / k
                top_k_acc[f'top_{k}_accuracy'] = accuracy
        
        # 计算Spearman等级相关系数
        try:
            # 创建排名映射
            true_dict = {item: rank for rank, item in enumerate(true_ranks)}
            pred_dict = {item: rank for rank, item in enumerate(pred_ranks)}
            
            # 获取共同项目
            common_items = set(true_ranks) & set(pred_ranks)
            true_common_ranks = [true_dict[item] for item in common_items]
            pred_common_ranks = [pred_dict[item] for item in common_items]
            
            if len(common_items) > 1:
                spearman = stats.spearmanr(true_common_ranks, pred_common_ranks)[0]
            else:
                spearman = 0.0
        except:
            spearman = 0.0
        
        # 计算Kendall Tau
        try:
            if len(common_items) > 1:
                kendall_tau = stats.kendalltau(true_common_ranks, pred_common_ranks)[0]
            else:
                kendall_tau = 0.0
        except:
            kendall_tau = 0.0
        
        # 计算NDCG (Normalized Discounted Cumulative Gain)
        ndcg_scores = {}
        for k in top_k:
            if k <= len(pred_ranks):
                ndcg = self._calculate_ndcg(true_ranks, pred_ranks, k)
                ndcg_scores[f'ndcg@{k}'] = ndcg
        
        metrics = {
            'top_k_accuracy': top_k_acc,
            'spearman_correlation': spearman,
            'kendall_tau': kendall_tau,
            'ndcg_scores': ndcg_scores,
            'common_items_count': len(common_items) if 'common_items' in locals() else 0
        }
        
        return metrics
    
    def _calculate_ndcg(self, true_ranks: np.ndarray, 
                       pred_ranks: np.ndarray, 
                       k: int) -> float:
        """计算NDCG"""
        # 简化的NDCG计算，假设相关性分数为1/排名
        relevance_true = {item: 1/(rank+1) for rank, item in enumerate(true_ranks)}
        
        # 计算DCG
        dcg = 0
        for i in range(min(k, len(pred_ranks))):
            item = pred_ranks[i]
            relevance = relevance_true.get(item, 0)
            dcg += relevance / np.log2(i + 2)  # i+2因为索引从0开始
        
        # 计算IDCG（理想情况）
        ideal_relevance = sorted([1/(rank+1) for rank in range(len(true_ranks))], reverse=True)
        idcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(ideal_relevance[:k]))
        
        return dcg / idcg if idcg > 0 else 0.0
    
    def evaluate_time_series_prediction(self,
                                       y_true: pd.Series,
                                       y_pred: pd.Series,
                                       horizon: int = 1) -> Dict:
        """
        评估时间序列预测
        
        Args:
            y_true: 真实时间序列
            y_pred: 预测时间序列
            horizon: 预测步长
            
        Returns:
            时间序列评估指标
        """
        if len(y_true) == 0 or len(y_pred) == 0:
            return {}
        
        # 基础回归指标
        regression_metrics = self.evaluate_regression(y_true.values, y_pred.values)
        
        # 时间序列特定指标
        # 1. MASE (Mean Absolute Scaled Error)
        mase = self._calculate_mase(y_true.values, y_pred.values, horizon)
        
        # 2. SMAPE (Symmetric Mean Absolute Percentage Error)
        smape = self._calculate_smape(y_true.values, y_pred.values)
        
        # 3. 预测区间覆盖率（如果有的话）
        # 这里简化，假设有置信区间
        
        # 4. 自相关性检验（检验残差是否白噪声）
        residuals = y_true.values - y_pred.values
        acf_stats = self._check_residual_autocorrelation(residuals)
        
        # 5. 预测误差的稳定性（滚动误差）
        if len(y_true) > 20:
            rolling_mae = pd.Series(y_true.values - y_pred.values).rolling(window=20).apply(
                lambda x: np.mean(np.abs(x))
            ).dropna()
            rolling_error_stats = {
                'mean': rolling_mae.mean(),
                'std': rolling_mae.std(),
                'trend': self._calculate_trend(rolling_mae.values)
            }
        else:
            rolling_error_stats = {}
        
        metrics = {
            **regression_metrics,
            'mase': mase,
            'smape': smape,
            'residual_autocorrelation': acf_stats,
            'rolling_error_stats': rolling_error_stats,
            'time_series_length': len(y_true)
        }
        
        return metrics
    
    def _calculate_mase(self, y_true: np.ndarray, 
                       y_pred: np.ndarray, 
                       horizon: int) -> float:
        """计算MASE"""
        if len(y_true) < 2:
            return 0.0
        
        # 计算朴素预测的MAE（使用滞后horizon）
        if len(y_true) > horizon:
            naive_errors = np.abs(y_true[horizon:] - y_true[:-horizon])
            mae_naive = np.mean(naive_errors)
        else:
            mae_naive = np.mean(np.abs(np.diff(y_true)))
        
        # 计算预测的MAE
        mae_forecast = mean_absolute_error(y_true, y_pred)
        
        return mae_forecast / mae_naive if mae_naive > 0 else float('inf')
    
    def _calculate_smape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """计算SMAPE"""
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
        mask = denominator > 0
        if mask.sum() > 0:
            smape = np.mean(np.abs(y_true[mask] - y_pred[mask]) / denominator[mask]) * 100
        else:
            smape = 0.0
        
        return smape
    
    def _check_residual_autocorrelation(self, residuals: np.ndarray, 
                                       max_lag: int = 10) -> Dict:
        """检查残差自相关性"""
        if len(residuals) < max_lag + 2:
            return {}
        
        from statsmodels.tsa.stattools import acf
        
        try:
            acf_values = acf(residuals, nlags=max_lag, fft=False)
            
            # 检查是否有显著的自相关性
            significance_level = 1.96 / np.sqrt(len(residuals))
            significant_lags = []
            for lag in range(1, len(acf_values)):
                if abs(acf_values[lag]) > significance_level:
                    significant_lags.append(lag)
            
            return {
                'acf_values': acf_values.tolist(),
                'significant_lags': significant_lags,
                'is_white_noise': len(significant_lags) == 0,
                'max_acf': np.max(np.abs(acf_values[1:])) if len(acf_values) > 1 else 0
            }
        except:
            return {}
    
    def _calculate_trend(self, values: np.ndarray) -> float:
        """计算趋势（斜率）"""
        if len(values) < 2:
            return 0.0
        
        x = np.arange(len(values))
        slope, _, _, _, _ = stats.linregress(x, values)
        
        return slope
    
    def compare_models(self,
                      predictions_list: List[Dict[str, Any]],
                      metric_names: List[str]) -> pd.DataFrame:
        """
        比较多个模型
        
        Args:
            predictions_list: 每个模型的预测结果列表
            metric_names: 要比较的指标名称
            
        Returns:
            比较结果DataFrame
        """
        comparison_data = []
        
        for i, pred_dict in enumerate(predictions_list):
            model_name = pred_dict.get('model_name', f'Model_{i+1}')
            metrics = pred_dict.get('metrics', {})
            
            row = {'model': model_name}
            
            # 提取需要的指标
            for metric in metric_names:
                if metric in metrics:
                    row[metric] = metrics[metric]
                else:
                    # 尝试从嵌套结构中查找
                    value = self._find_metric_in_dict(metrics, metric)
                    row[metric] = value
            
            comparison_data.append(row)
        
        df = pd.DataFrame(comparison_data)
        
        # 添加排名
        for metric in metric_names:
            if metric in df.columns:
                # 对于某些指标，越大越好；对于误差指标，越小越好
                if metric in ['accuracy', 'precision', 'recall', 'f1_score', 
                            'r2', 'correlation', 'sharpe_ratio']:
                    df[f'{metric}_rank'] = df[metric].rank(ascending=False, method='min')
                else:
                    df[f'{metric}_rank'] = df[metric].rank(ascending=True, method='min')
        
        return df
    
    def _find_metric_in_dict(self, metrics_dict: Dict, metric_path: str) -> Any:
        """在嵌套字典中查找指标"""
        keys = metric_path.split('.')
        current = metrics_dict
        
        for key in keys:
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                return None
        
        return current
    
    def calculate_statistical_significance(self,
                                         metrics_a: Dict[str, float],
                                         metrics_b: Dict[str, float],
                                         n_samples: int = 1000) -> Dict:
        """
        计算统计显著性
        
        Args:
            metrics_a: 模型A的指标
            metrics_b: 模型B的指标
            n_samples: 重采样次数
            
        Returns:
            显著性检验结果
        """
        significance_results = {}
        
        # 找出共同的指标
        common_metrics = set(metrics_a.keys()) & set(metrics_b.keys())
        
        for metric in common_metrics:
            value_a = metrics_a[metric]
            value_b = metrics_b[metric]
            
            # 简化的显著性检验
            # 在实际应用中，这里应该使用适当的统计检验
            
            diff = value_a - value_b
            abs_diff = abs(diff)
            
            # 计算相对改进
            if abs(value_b) > 0:
                relative_improvement = diff / abs(value_b) * 100
            else:
                relative_improvement = 0.0
            
            # 判断是否显著（简化的规则）
            # 这里可以根据具体指标设置不同的阈值
            if metric in ['accuracy', 'precision', 'recall', 'f1_score']:
                threshold = 0.01  # 1%的改进
                is_significant = abs_diff > threshold
            elif metric in ['mae', 'mse', 'rmse']:
                threshold = 0.05  # 5%的改进
                is_significant = abs_diff > threshold
            else:
                is_significant = False
            
            significance_results[metric] = {
                'value_a': value_a,
                'value_b': value_b,
                'difference': diff,
                'relative_improvement': relative_improvement,
                'is_significant': is_significant,
                'confidence_level': 0.95 if is_significant else 0.0
            }
        
        return significance_results
    
    def generate_evaluation_report(self,
                                  predictions: Dict[str, Any],
                                  evaluation_type: str = 'classification') -> Dict:
        """
        生成评估报告
        
        Args:
            predictions: 预测数据和真实数据
            evaluation_type: 评估类型
            
        Returns:
            评估报告
        """
        report = {
            'timestamp': datetime.now().isoformat(),
            'evaluation_type': evaluation_type,
            'summary': {},
            'detailed_metrics': {},
            'recommendations': []
        }
        
        y_true = predictions.get('y_true')
        y_pred = predictions.get('y_pred')
        
        if y_true is None or y_pred is None:
            report['error'] = '缺少真实值或预测值'
            return report
        
        # 根据类型进行评估
        if evaluation_type == 'classification':
            y_prob = predictions.get('y_prob')
            metrics = self.evaluate_classification(y_true, y_pred, y_prob)
            
            # 生成总结
            report['summary'] = {
                'accuracy': metrics.get('accuracy', 0),
                'f1_score': metrics.get('f1_score', 0),
                'confusion_matrix_summary': self._summarize_confusion_matrix(
                    metrics.get('confusion_matrix', [])
                )
            }
            
            # 详细指标
            report['detailed_metrics'] = metrics
            
            # 建议
            if metrics.get('accuracy', 0) < 0.6:
                report['recommendations'].append('准确率较低，建议改进特征工程或模型选择')
            if 'class_metrics' in metrics:
                # 检查是否有类别不平衡
                class_metrics = metrics['class_metrics']
                supports = [m['support'] for m in class_metrics.values()]
                if max(supports) / min(supports) > 10:
                    report['recommendations'].append('检测到类别不平衡，建议使用重采样或类别权重')
        
        elif evaluation_type == 'regression':
            metrics = self.evaluate_regression(y_true, y_pred)
            
            report['summary'] = {
                'mae': metrics.get('mae', 0),
                'r2': metrics.get('r2', 0),
                'direction_accuracy': metrics.get('direction_accuracy', 0)
            }
            
            report['detailed_metrics'] = metrics
            
            if metrics.get('r2', 0) < 0.5:
                report['recommendations'].append('R²较低，模型解释力不足')
            if metrics.get('direction_accuracy', 0) < 0.6:
                report['recommendations'].append('方向预测准确率较低，影响交易信号')
        
        elif evaluation_type == 'time_series':
            if isinstance(y_true, pd.Series) and isinstance(y_pred, pd.Series):
                metrics = self.evaluate_time_series_prediction(y_true, y_pred)
                
                report['summary'] = {
                    'mae': metrics.get('mae', 0),
                    'mase': metrics.get('mase', 0),
                    'smape': metrics.get('smape', 0)
                }
                
                report['detailed_metrics'] = metrics
                
                residual_stats = metrics.get('residual_autocorrelation', {})
                if not residual_stats.get('is_white_noise', True):
                    report['recommendations'].append('残差存在自相关性，模型可能遗漏了时间模式')
        
        return report
    
    def _summarize_confusion_matrix(self, cm: List[List[int]]) -> Dict:
        """总结混淆矩阵"""
        if not cm:
            return {}
        
        cm_array = np.array(cm)
        n_classes = cm_array.shape[0]
        
        summary = {
            'total_samples': cm_array.sum(),
            'n_classes': n_classes,
            'class_distribution': cm_array.sum(axis=1).tolist()
        }
        
        if n_classes == 2:
            tn, fp, fn, tp = cm_array.ravel()
            summary.update({
                'true_positive': int(tp),
                'true_negative': int(tn),
                'false_positive': int(fp),
                'false_negative': int(fn),
                'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
                'recall': tp / (tp + fn) if (tp + fn) > 0 else 0
            })
        
        return summary
        