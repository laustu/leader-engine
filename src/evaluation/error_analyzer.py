import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from datetime import datetime
import warnings
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA

class ErrorAnalyzer:
    """错误分析器"""
    
    def __init__(self, config: Dict):
        """
        初始化错误分析器
        
        Args:
            config: 配置字典
        """
        self.config = config
    
    def analyze_errors(self,
                      y_true: np.ndarray,
                      y_pred: np.ndarray,
                      features: Optional[pd.DataFrame] = None,
                      sample_weights: Optional[np.ndarray] = None) -> Dict:
        """
        分析预测错误
        
        Args:
            y_true: 真实值
            y_pred: 预测值
            features: 特征数据（可选）
            sample_weights: 样本权重（可选）
            
        Returns:
            错误分析结果
        """
        if len(y_true) == 0 or len(y_pred) == 0:
            return {}
        
        # 计算错误
        errors = y_pred - y_true
        absolute_errors = np.abs(errors)
        
        # 基础错误统计
        error_stats = self._calculate_error_statistics(errors, absolute_errors)
        
        # 错误类型分析
        error_types = self._analyze_error_types(y_true, y_pred, errors)
        
        # 错误模式识别
        error_patterns = self._identify_error_patterns(errors, features)
        
        # 严重错误分析
        severe_errors = self._analyze_severe_errors(y_true, y_pred, errors, features)
        
        # 错误相关性分析
        error_correlations = self._analyze_error_correlations(errors, features)
        
        # 错误聚类分析
        error_clusters = self._cluster_errors(errors, features, absolute_errors)
        
        results = {
            'error_statistics': error_stats,
            'error_types': error_types,
            'error_patterns': error_patterns,
            'severe_errors': severe_errors,
            'error_correlations': error_correlations,
            'error_clusters': error_clusters,
            'total_samples': len(y_true),
            'error_rate': (absolute_errors > 0).sum() / len(y_true) if len(y_true) > 0 else 0
        }
        
        return results
    
    def _calculate_error_statistics(self, 
                                  errors: np.ndarray,
                                  absolute_errors: np.ndarray) -> Dict:
        """计算错误统计"""
        return {
            'mean_error': np.mean(errors),
            'median_error': np.median(errors),
            'std_error': np.std(errors),
            'skewness': float(pd.Series(errors).skew()),
            'kurtosis': float(pd.Series(errors).kurtosis()),
            'mean_absolute_error': np.mean(absolute_errors),
            'median_absolute_error': np.median(absolute_errors),
            'max_absolute_error': np.max(absolute_errors),
            'min_absolute_error': np.min(absolute_errors),
            'q1_absolute_error': np.percentile(absolute_errors, 25),
            'q3_absolute_error': np.percentile(absolute_errors, 75),
            'error_iqr': np.percentile(absolute_errors, 75) - np.percentile(absolute_errors, 25),
            'error_variance': np.var(errors)
        }
    
    def _analyze_error_types(self,
                           y_true: np.ndarray,
                           y_pred: np.ndarray,
                           errors: np.ndarray) -> Dict:
        """分析错误类型"""
        n_samples = len(y_true)
        
        # 方向错误（对于回归问题）
        if np.issubdtype(y_true.dtype, np.number):
            # 计算方向
            true_changes = np.diff(y_true)
            pred_changes = np.diff(y_pred)
            
            direction_errors = 0
            if len(true_changes) > 0 and len(pred_changes) > 0:
                # 排除变化为0的情况
                mask = (true_changes != 0) & (pred_changes != 0)
                if mask.sum() > 0:
                    direction_errors = (np.sign(true_changes[mask]) != np.sign(pred_changes[mask])).sum()
            
            direction_error_rate = direction_errors / max(1, len(true_changes))
        
        # 分类错误
        else:
            # 对于分类问题，计算不同类型错误
            confusion_matrix = {}
            for true, pred in zip(y_true, y_pred):
                key = (true, pred)
                confusion_matrix[key] = confusion_matrix.get(key, 0) + 1
            
            # 统计错误类型
            error_types_count = {}
            for (true, pred), count in confusion_matrix.items():
                if true != pred:
                    error_types_count[f"{true}_to_{pred}"] = count
            
            direction_error_rate = sum(error_types_count.values()) / n_samples if n_samples > 0 else 0
        
        # 错误大小分类
        absolute_errors = np.abs(errors)
        
        if len(absolute_errors) > 0:
            # 计算百分位数
            q1 = np.percentile(absolute_errors, 25)
            q2 = np.percentile(absolute_errors, 50)
            q3 = np.percentile(absolute_errors, 75)
            
            # 分类错误
            small_errors = (absolute_errors <= q1).sum()
            medium_errors = ((absolute_errors > q1) & (absolute_errors <= q3)).sum()
            large_errors = (absolute_errors > q3).sum()
        else:
            small_errors = medium_errors = large_errors = 0
        
        return {
            'direction_error_rate': direction_error_rate if 'direction_error_rate' in locals() else 0,
            'small_errors': small_errors,
            'medium_errors': medium_errors,
            'large_errors': large_errors,
            'small_error_rate': small_errors / n_samples if n_samples > 0 else 0,
            'medium_error_rate': medium_errors / n_samples if n_samples > 0 else 0,
            'large_error_rate': large_errors / n_samples if n_samples > 0 else 0
        }
    
    def _identify_error_patterns(self,
                               errors: np.ndarray,
                               features: Optional[pd.DataFrame]) -> Dict:
        """识别错误模式"""
        patterns = {
            'systematic_bias': self._check_systematic_bias(errors),
            'heteroscedasticity': self._check_heteroscedasticity(errors, features),
            'outliers': self._identify_error_outliers(errors),
            'temporal_patterns': self._check_temporal_patterns(errors),
            'periodic_patterns': self._check_periodic_patterns(errors)
        }
        
        return patterns
    
    def _check_systematic_bias(self, errors: np.ndarray) -> Dict:
        """检查系统性偏差"""
        from scipy import stats
        
        n_samples = len(errors)
        
        # t检验检查均值是否显著不为0
        if n_samples > 1:
            t_stat, p_value = stats.ttest_1samp(errors, 0)
            has_systematic_bias = p_value < 0.05 and abs(np.mean(errors)) > 0.01
        else:
            t_stat = p_value = 0
            has_systematic_bias = False
        
        return {
            'has_systematic_bias': has_systematic_bias,
            'mean_bias': np.mean(errors),
            't_statistic': t_stat,
            'p_value': p_value,
            'bias_direction': 'positive' if np.mean(errors) > 0 else 'negative'
        }
    
    def _check_heteroscedasticity(self,
                                 errors: np.ndarray,
                                 features: Optional[pd.DataFrame]) -> Dict:
        """检查异方差性"""
        if features is None or features.empty:
            return {'detected': False, 'reason': 'No features provided'}
        
        # 简化版：检查误差方差是否与预测值相关
        if len(errors) > 10:
            # 使用Breusch-Pagan检验的简化版本
            from scipy import stats
            
            # 计算误差的绝对值与预测值的相关性
            if 'y_pred' in features.columns:
                pred_values = features['y_pred']
                correlation = np.corrcoef(np.abs(errors), pred_values)[0, 1]
                
                # 执行相关性检验
                if len(errors) > 2:
                    t_stat, p_value = stats.pearsonr(np.abs(errors), pred_values)
                    has_heteroscedasticity = p_value < 0.05
                else:
                    t_stat = p_value = 0
                    has_heteroscedasticity = False
            else:
                correlation = 0
                has_heteroscedasticity = False
                t_stat = p_value = 0
        else:
            correlation = 0
            has_heteroscedasticity = False
            t_stat = p_value = 0
        
        return {
            'detected': has_heteroscedasticity,
            'correlation': correlation,
            't_statistic': t_stat,
            'p_value': p_value
        }
    
    def _identify_error_outliers(self, errors: np.ndarray) -> Dict:
        """识别错误异常值"""
        if len(errors) < 5:
            return {'outliers': [], 'count': 0}
        
        # 使用IQR方法识别异常值
        q1 = np.percentile(errors, 25)
        q3 = np.percentile(errors, 75)
        iqr = q3 - q1
        
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        outliers_mask = (errors < lower_bound) | (errors > upper_bound)
        outlier_indices = np.where(outliers_mask)[0].tolist()
        outlier_values = errors[outliers_mask].tolist()
        
        return {
            'outliers': outlier_indices,
            'outlier_values': outlier_values,
            'count': len(outlier_indices),
            'outlier_rate': len(outlier_indices) / len(errors),
            'bounds': {'lower': lower_bound, 'upper': upper_bound}
        }
    
    def _check_temporal_patterns(self, errors: np.ndarray) -> Dict:
        """检查时间模式"""
        if len(errors) < 10:
            return {'detected': False}
        
        # 检查自相关性
        from statsmodels.tsa.stattools import acf
        
        try:
            acf_values = acf(errors, nlags=min(10, len(errors)//2), fft=False)
            
            # 检查是否有显著的自相关性
            significance_level = 1.96 / np.sqrt(len(errors))
            significant_lags = []
            for lag in range(1, len(acf_values)):
                if abs(acf_values[lag]) > significance_level:
                    significant_lags.append(lag)
            
            has_temporal_pattern = len(significant_lags) > 0
            
            return {
                'detected': has_temporal_pattern,
                'significant_lags': significant_lags,
                'max_autocorrelation': np.max(np.abs(acf_values[1:])) if len(acf_values) > 1 else 0
            }
        except:
            return {'detected': False, 'error': 'ACF calculation failed'}
    
    def _check_periodic_patterns(self, errors: np.ndarray) -> Dict:
        """检查周期性模式"""
        if len(errors) < 20:
            return {'detected': False}
        
        # 使用FFT检测周期性
        try:
            from scipy import fftpack
            
            # 计算FFT
            fft_values = fftpack.fft(errors)
            frequencies = fftpack.fftfreq(len(errors))
            
            # 计算功率谱
            power_spectrum = np.abs(fft_values) ** 2
            
            # 找出主要频率（排除直流分量）
            mask = frequencies > 0
            if mask.sum() > 0:
                dominant_freq_idx = np.argmax(power_spectrum[mask])
                dominant_freq = frequencies[mask][dominant_freq_idx]
                dominant_power = power_spectrum[mask][dominant_freq_idx]
                
                # 检查是否有显著周期性
                has_periodic_pattern = dominant_power > np.mean(power_spectrum) * 2
                
                return {
                    'detected': has_periodic_pattern,
                    'dominant_frequency': dominant_freq,
                    'dominant_power': dominant_power,
                    'period': 1/dominant_freq if dominant_freq != 0 else 0
                }
            else:
                return {'detected': False}
        except:
            return {'detected': False, 'error': 'FFT calculation failed'}
    
    def _analyze_severe_errors(self,
                             y_true: np.ndarray,
                             y_pred: np.ndarray,
                             errors: np.ndarray,
                             features: Optional[pd.DataFrame]) -> Dict:
        """分析严重错误"""
        if len(errors) == 0:
            return {}
        
        absolute_errors = np.abs(errors)
        
        # 识别严重错误（前10%）
        threshold = np.percentile(absolute_errors, 90)
        severe_mask = absolute_errors >= threshold
        
        severe_error_indices = np.where(severe_mask)[0]
        n_severe = len(severe_error_indices)
        
        if n_severe == 0:
            return {
                'count': 0,
                'rate': 0,
                'analysis': {}
            }
        
        # 分析严重错误的特征
        analysis = {
            'count': n_severe,
            'rate': n_severe / len(errors),
            'avg_severe_error': np.mean(absolute_errors[severe_mask]),
            'max_severe_error': np.max(absolute_errors[severe_mask]),
            'severe_error_indices': severe_error_indices.tolist()
        }
        
        # 如果有特征数据，分析严重错误的特征模式
        if features is not None and not features.empty:
            # 获取严重错误的特征
            severe_features = features.iloc[severe_error_indices]
            all_features = features
            
            # 比较严重错误样本和全部样本的特征统计
            feature_comparison = {}
            for col in features.columns:
                if pd.api.types.is_numeric_dtype(features[col]):
                    severe_mean = severe_features[col].mean()
                    all_mean = all_features[col].mean()
                    
                    feature_comparison[col] = {
                        'severe_mean': severe_mean,
                        'all_mean': all_mean,
                        'difference': severe_mean - all_mean,
                        'relative_difference': (severe_mean - all_mean) / abs(all_mean) if all_mean != 0 else 0
                    }
            
            analysis['feature_comparison'] = feature_comparison
            
            # 识别严重错误的常见特征值
            common_patterns = self._find_common_patterns(severe_features)
            analysis['common_patterns'] = common_patterns
        
        return analysis
    
    def _find_common_patterns(self, features: pd.DataFrame) -> Dict:
        """查找常见模式"""
        if features.empty:
            return {}
        
        patterns = {}
        
        for col in features.columns:
            if pd.api.types.is_numeric_dtype(features[col]):
                # 对于数值特征，检查是否集中在特定范围
                q1 = features[col].quantile(0.25)
                q3 = features[col].quantile(0.75)
                
                if q3 - q1 < features[col].std():  # 如果IQR较小，说明集中在某个范围
                    median = features[col].median()
                    patterns[col] = {
                        'type': 'concentrated',
                        'median': median,
                        'range': (q1, q3),
                        'concentration': 1 - (q3 - q1) / features[col].std() if features[col].std() > 0 else 1
                    }
            else:
                # 对于分类特征，查找最常见的值
                value_counts = features[col].value_counts()
                if len(value_counts) > 0:
                    most_common = value_counts.index[0]
                    frequency = value_counts.iloc[0] / len(features)
                    
                    if frequency > 0.5:  # 如果超过50%的样本有这个值
                        patterns[col] = {
                            'type': 'categorical',
                            'most_common': most_common,
                            'frequency': frequency
                        }
        
        return patterns
    
    def _analyze_error_correlations(self,
                                  errors: np.ndarray,
                                  features: Optional[pd.DataFrame]) -> Dict:
        """分析错误相关性"""
        if features is None or features.empty:
            return {}
        
        correlations = {}
        
        for col in features.columns:
            if pd.api.types.is_numeric_dtype(features[col]):
                feature_values = features[col].values
                
                if len(feature_values) == len(errors):
                    # 计算相关性
                    correlation = np.corrcoef(errors, feature_values)[0, 1]
                    
                    # 计算相关性的p值
                    if len(errors) > 2:
                        from scipy import stats
                        _, p_value = stats.pearsonr(errors, feature_values)
                    else:
                        p_value = 1.0
                    
                    correlations[col] = {
                        'correlation': correlation,
                        'p_value': p_value,
                        'is_significant': p_value < 0.05
                    }
        
        # 按相关性绝对值排序
        sorted_correlations = dict(sorted(
            correlations.items(),
            key=lambda x: abs(x[1]['correlation']),
            reverse=True
        ))
        
        return {
            'feature_correlations': sorted_correlations,
            'top_correlated_features': list(sorted_correlations.keys())[:5]
        }
    
    def _cluster_errors(self,
                       errors: np.ndarray,
                       features: Optional[pd.DataFrame],
                       absolute_errors: np.ndarray) -> Dict:
        """聚类分析错误"""
        if features is None or features.empty or len(errors) < 10:
            return {'n_clusters': 0, 'clusters': []}
        
        try:
            # 选择数值特征
            numeric_cols = features.select_dtypes(include=[np.number]).columns.tolist()
            if not numeric_cols:
                return {'n_clusters': 0, 'clusters': []}
            
            # 准备特征矩阵
            X = features[numeric_cols].values
            
            # 标准化特征
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            # 使用DBSCAN聚类
            dbscan = DBSCAN(eps=0.5, min_samples=5)
            clusters = dbscan.fit_predict(X_scaled)
            
            n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)
            
            # 分析每个簇的错误特征
            cluster_analysis = []
            for cluster_id in set(clusters):
                if cluster_id == -1:
                    continue  # 跳过噪声点
                
                mask = clusters == cluster_id
                cluster_errors = errors[mask]
                cluster_abs_errors = absolute_errors[mask]
                
                cluster_analysis.append({
                    'cluster_id': int(cluster_id),
                    'size': mask.sum(),
                    'mean_error': np.mean(cluster_errors) if len(cluster_errors) > 0 else 0,
                    'std_error': np.std(cluster_errors) if len(cluster_errors) > 0 else 0,
                    'mean_absolute_error': np.mean(cluster_abs_errors) if len(cluster_abs_errors) > 0 else 0,
                    'error_indices': np.where(mask)[0].tolist()
                })
            
            return {
                'n_clusters': n_clusters,
                'clusters': cluster_analysis,
                'noise_points': (clusters == -1).sum(),
                'clustering_method': 'DBSCAN'
            }
        except Exception as e:
            return {
                'n_clusters': 0,
                'clusters': [],
                'error': str(e)
            }
    
    def identify_root_causes(self,
                           error_analysis: Dict,
                           feature_importance: Optional[Dict] = None) -> List[Dict]:
        """
        识别错误根本原因
        
        Args:
            error_analysis: 错误分析结果
            feature_importance: 特征重要性（可选）
            
        Returns:
            根本原因列表
        """
        root_causes = []
        
        # 检查系统性偏差
        systematic_bias = error_analysis.get('error_patterns', {}).get('systematic_bias', {})
        if systematic_bias.get('has_systematic_bias', False):
            root_causes.append({
                'type': 'systematic_bias',
                'description': f"模型存在{systematic_bias['bias_direction']}方向的系统性偏差",
                'severity': 'high',
                'suggested_fix': '检查特征工程或添加偏差校正',
                'metrics': {
                    'mean_bias': systematic_bias['mean_bias'],
                    'p_value': systematic_bias['p_value']
                }
            })
        
        # 检查异方差性
        heteroscedasticity = error_analysis.get('error_patterns', {}).get('heteroscedasticity', {})
        if heteroscedasticity.get('detected', False):
            root_causes.append({
                'type': 'heteroscedasticity',
                'description': '误差方差与预测值相关，存在异方差性',
                'severity': 'medium',
                'suggested_fix': '考虑使用加权回归或变换目标变量',
                'metrics': {
                    'correlation': heteroscedasticity['correlation'],
                    'p_value': heteroscedasticity['p_value']
                }
            })
        
        # 检查时间模式
        temporal_patterns = error_analysis.get('error_patterns', {}).get('temporal_patterns', {})
        if temporal_patterns.get('detected', False):
            root_causes.append({
                'type': 'temporal_autocorrelation',
                'description': '误差存在时间自相关性',
                'severity': 'medium',
                'suggested_fix': '添加滞后特征或使用时间序列模型',
                'metrics': {
                    'significant_lags': temporal_patterns.get('significant_lags', []),
                    'max_autocorrelation': temporal_patterns.get('max_autocorrelation', 0)
                }
            })
        
        # 检查严重错误
        severe_errors = error_analysis.get('severe_errors', {})
        if severe_errors.get('rate', 0) > 0.1:  # 如果严重错误超过10%
            root_causes.append({
                'type': 'high_severe_error_rate',
                'description': f"严重错误率较高 ({severe_errors['rate']*100:.1f}%)",
                'severity': 'high',
                'suggested_fix': '检查特征异常值或添加异常值检测',
                'metrics': {
                    'severe_error_rate': severe_errors['rate'],
                    'avg_severe_error': severe_errors.get('avg_severe_error', 0)
                }
            })
        
        # 检查特征相关性
        error_correlations = error_analysis.get('error_correlations', {}).get('feature_correlations', {})
        for feature, corr_info in list(error_correlations.items())[:3]:  # 取前3个最相关的
            if corr_info.get('is_significant', False) and abs(corr_info['correlation']) > 0.3:
                direction = 'positive' if corr_info['correlation'] > 0 else 'negative'
                root_causes.append({
                    'type': 'feature_correlation',
                    'description': f"误差与特征'{feature}'存在{direction}相关性",
                    'severity': 'medium',
                    'suggested_fix': f'重新检查特征"{feature}"的定义或添加交互特征',
                    'metrics': {
                        'correlation': corr_info['correlation'],
                        'p_value': corr_info['p_value']
                    }
                })
        
        # 根据特征重要性添加建议
        if feature_importance:
            important_features = list(feature_importance.keys())[:5]
            root_causes.append({
                'type': 'feature_importance_summary',
                'description': f"最重要的特征: {', '.join(important_features)}",
                'severity': 'info',
                'suggested_fix': '重点关注这些特征的质量和定义',
                'metrics': {'top_features': important_features}
            })
        
        return root_causes
    
    def plot_error_analysis(self,
                          error_analysis: Dict,
                          save_path: Optional[str] = None):
        """
        绘制错误分析图表
        
        Args:
            error_analysis: 错误分析结果
            save_path: 保存路径（可选）
        """
        if not error_analysis:
            print("没有错误分析数据可绘制")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('错误分析', fontsize=16)
        
        # 1. 错误分布直方图
        ax1 = axes[0, 0]
        errors = error_analysis.get('errors', [])
        if errors:
            ax1.hist(errors, bins=50, alpha=0.7, edgecolor='black')
            ax1.axvline(x=np.mean(errors), color='red', linestyle='--',
                       label=f'均值: {np.mean(errors):.4f}')
            ax1.axvline(x=0, color='green', linestyle='-', alpha=0.5)
            ax1.set_title('错误分布')
            ax1.set_xlabel('误差')
            ax1.set_ylabel('频率')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
        else:
            ax1.text(0.5, 0.5, '无错误数据', ha='center', va='center')
        
        # 2. 错误类型分布
        ax2 = axes[0, 1]
        error_types = error_analysis.get('error_types', {})
        if error_types:
            sizes = [
                error_types.get('small_errors', 0),
                error_types.get('medium_errors', 0),
                error_types.get('large_errors', 0)
            ]
            labels = ['小错误', '中错误', '大错误']
            colors = ['lightgreen', 'orange', 'red']
            
            ax2.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%')
            ax2.set_title('错误类型分布')
        else:
            ax2.text(0.5, 0.5, '无错误类型数据', ha='center', va='center')
        
        # 3. 严重错误分析
        ax3 = axes[0, 2]
        severe_errors = error_analysis.get('severe_errors', {})
        if severe_errors and 'feature_comparison' in severe_errors:
            features = list(severe_errors['feature_comparison'].keys())[:5]
            differences = []
            
            for feature in features:
                diff = severe_errors['feature_comparison'][feature].get('relative_difference', 0)
                differences.append(diff * 100)  # 转换为百分比
            
            if differences:
                ax3.barh(features, differences)
                ax3.axvline(x=0, color='black', linestyle='-', alpha=0.5)
                ax3.set_title('严重错误特征差异 (%)')
                ax3.set_xlabel('相对差异 (%)')
                ax3.grid(True, alpha=0.3, axis='x')
        else:
            ax3.text(0.5, 0.5, '无严重错误数据', ha='center', va='center')
        
        # 4. 错误自相关图
        ax4 = axes[1, 0]
        temporal_patterns = error_analysis.get('error_patterns', {}).get('temporal_patterns', {})
        if temporal_patterns.get('detected', False) and 'significant_lags' in temporal_patterns:
            lags = temporal_patterns.get('significant_lags', [])
            if lags:
                ax4.bar(range(len(lags)), [1] * len(lags))
                ax4.set_xticks(range(len(lags)))
                ax4.set_xticklabels(lags)
                ax4.set_title('显著自相关滞后')
                ax4.set_xlabel('滞后')
                ax4.set_ylabel('显著性')
                ax4.grid(True, alpha=0.3)
        else:
            ax4.text(0.5, 0.5, '无时间模式数据', ha='center', va='center')
        
        # 5. 特征相关性
        ax5 = axes[1, 1]
        error_correlations = error_analysis.get('error_correlations', {})
        if error_correlations and 'top_correlated_features' in error_correlations:
            top_features = error_correlations['top_correlated_features'][:5]
            correlations = []
            
            for feature in top_features:
                if feature in error_correlations.get('feature_correlations', {}):
                    corr = error_correlations['feature_correlations'][feature].get('correlation', 0)
                    correlations.append(corr)
            
            if correlations:
                colors = ['red' if c > 0 else 'blue' for c in correlations]
                ax5.barh(top_features, correlations, color=colors)
                ax5.axvline(x=0, color='black', linestyle='-', alpha=0.5)
                ax5.set_title('特征与误差相关性')
                ax5.set_xlabel('相关系数')
                ax5.grid(True, alpha=0.3, axis='x')
        else:
            ax5.text(0.5, 0.5, '无相关性数据', ha='center', va='center')
        
        # 6. 聚类分析
        ax6 = axes[1, 2]
        error_clusters = error_analysis.get('error_clusters', {})
        if error_clusters and 'clusters' in error_clusters:
            clusters = error_clusters['clusters']
            if clusters:
                sizes = [c['size'] for c in clusters]
                mean_errors = [c['mean_absolute_error'] for c in clusters]
                
                scatter = ax6.scatter(sizes, mean_errors, s=100, alpha=0.6)
                ax6.set_title('错误聚类分析')
                ax6.set_xlabel('簇大小')
                ax6.set_ylabel('平均绝对误差')
                ax6.grid(True, alpha=0.3)
                
                # 添加标签
                for i, (size, error) in enumerate(zip(sizes, mean_errors)):
                    ax6.text(size, error, f'C{i}', fontsize=9)
        else:
            ax6.text(0.5, 0.5, '无聚类数据', ha='center', va='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存至: {save_path}")
        
        plt.show()
    
    def generate_error_report(self,
                            error_analysis: Dict,
                            root_causes: List[Dict]) -> Dict:
        """
        生成错误报告
        
        Args:
            error_analysis: 错误分析结果
            root_causes: 根本原因列表
            
        Returns:
            错误报告
        """
        report = {
            'timestamp': datetime.now().isoformat(),
            'summary': {
                'total_errors': error_analysis.get('total_samples', 0),
                'error_rate': error_analysis.get('error_rate', 0),
                'mean_absolute_error': error_analysis.get('error_statistics', {}).get('mean_absolute_error', 0),
                'direction_error_rate': error_analysis.get('error_types', {}).get('direction_error_rate', 0)
            },
            'key_findings': [],
            'root_causes': root_causes,
            'recommendations': [],
            'severity_assessment': self._assess_error_severity(error_analysis)
        }
        
        # 提取关键发现
        patterns = error_analysis.get('error_patterns', {})
        
        if patterns.get('systematic_bias', {}).get('has_systematic_bias', False):
            report['key_findings'].append('检测到系统性偏差')
        
        if patterns.get('heteroscedasticity', {}).get('detected', False):
            report['key_findings'].append('检测到异方差性')
        
        if patterns.get('temporal_patterns', {}).get('detected', False):
            report['key_findings'].append('检测到时间自相关性')
        
        severe_errors = error_analysis.get('severe_errors', {})
        if severe_errors.get('rate', 0) > 0.1:
            report['key_findings'].append(f"严重错误率较高 ({severe_errors['rate']*100:.1f}%)")
        
        # 生成建议
        for cause in root_causes:
            if cause['severity'] in ['high', 'medium']:
                report['recommendations'].append({
                    'priority': cause['severity'],
                    'action': cause['suggested_fix'],
                    'reason': cause['description']
                })
        
        # 按优先级排序建议
        priority_order = {'high': 1, 'medium': 2, 'low': 3, 'info': 4}
        report['recommendations'].sort(key=lambda x: priority_order.get(x['priority'], 5))
        
        return report
    
    def _assess_error_severity(self, error_analysis: Dict) -> str:
        """评估错误严重性"""
        severity_score = 0
        
        # 系统性偏差
        bias = error_analysis.get('error_patterns', {}).get('systematic_bias', {})
        if bias.get('has_systematic_bias', False):
            severity_score += 2
        
        # 严重错误率
        severe_errors = error_analysis.get('severe_errors', {})
        if severe_errors.get('rate', 0) > 0.2:
            severity_score += 3
        elif severe_errors.get('rate', 0) > 0.1:
            severity_score += 2
        elif severe_errors.get('rate', 0) > 0.05:
            severity_score += 1
        
        # 方向错误率
        direction_error = error_analysis.get('error_types', {}).get('direction_error_rate', 0)
        if direction_error > 0.4:
            severity_score += 3
        elif direction_error > 0.3:
            severity_score += 2
        elif direction_error > 0.2:
            severity_score += 1
        
        # 评估总体严重性
        if severity_score >= 5:
            return 'critical'
        elif severity_score >= 3:
            return 'high'
        elif severity_score >= 2:
            return 'medium'
        else:
            return 'low'
            