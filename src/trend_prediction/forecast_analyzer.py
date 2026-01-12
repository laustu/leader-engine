"""
预测分析器 - 分析预测结果
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
import logging

logger = logging.getLogger(__name__)


class ForecastAnalyzer:
    """预测分析器"""
    
    def __init__(self, config: Dict = None):
        """
        初始化分析器
        
        Args:
            config: 配置
        """
        self.config = config or {}
        
    def analyze_prediction_distribution(self, 
                                       predictions: List[float],
                                       actuals: Optional[List[float]] = None) -> Dict:
        """
        分析预测分布
        
        Args:
            predictions: 预测值列表
            actuals: 实际值列表
            
        Returns:
            Dict: 分布分析结果
        """
        predictions_array = np.array(predictions)
        
        analysis = {
            'count': len(predictions_array),
            'mean': float(np.mean(predictions_array)),
            'median': float(np.median(predictions_array)),
            'std': float(np.std(predictions_array)),
            'min': float(np.min(predictions_array)),
            'max': float(np.max(predictions_array)),
            'skewness': float(pd.Series(predictions_array).skew()),
            'kurtosis': float(pd.Series(predictions_array).kurtosis()),
            'positive_ratio': float(np.mean(predictions_array > 0)),
            'negative_ratio': float(np.mean(predictions_array < 0)),
            'zero_ratio': float(np.mean(predictions_array == 0))
        }
        
        # 分位数
        quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
        for q in quantiles:
            analysis[f'quantile_{int(q*100)}'] = float(np.percentile(predictions_array, q * 100))
        
        # 与实际值比较
        if actuals is not None and len(actuals) == len(predictions):
            actuals_array = np.array(actuals)
            errors = predictions_array - actuals_array
            
            analysis.update({
                'mae': float(np.mean(np.abs(errors))),
                'mse': float(np.mean(errors ** 2)),
                'rmse': float(np.sqrt(np.mean(errors ** 2))),
                'mean_error': float(np.mean(errors)),
                'std_error': float(np.std(errors)),
                'correlation': float(np.corrcoef(predictions_array, actuals_array)[0, 1])
            })
            
            # 方向准确率
            pred_direction = np.where(predictions_array > 0, 1, 0)
            actual_direction = np.where(actuals_array > 0, 1, 0)
            analysis['direction_accuracy'] = float(np.mean(pred_direction == actual_direction))
        
        return analysis
    
    def analyze_forecast_consistency(self,
                                    forecast_results: Dict[str, Any],
                                    window: int = 20) -> pd.DataFrame:
        """
        分析预测一致性
        
        Args:
            forecast_results: 预测结果
            window: 分析窗口
            
        Returns:
            DataFrame: 一致性分析
        """
        consistency_data = []
        
        for stock_code, result in forecast_results.items():
            if 'predictions' not in result:
                continue
            
            predictions = result['predictions']
            
            # 预测值变化
            if len(predictions) > 1:
                pred_changes = np.diff(predictions)
                consistency = 1 - np.std(pred_changes) / (np.std(predictions) + 1e-6)
            else:
                consistency = 1.0
            
            # 置信度分析
            confidence = result.get('confidence', 0.5)
            
            consistency_data.append({
                'stock_code': stock_code,
                'consistency_score': float(consistency),
                'confidence': float(confidence),
                'n_predictions': len(predictions),
                'prediction_range': float(max(predictions) - min(predictions)) if predictions else 0
            })
        
        consistency_df = pd.DataFrame(consistency_data)
        
        if not consistency_df.empty:
            # 计算综合得分
            consistency_df['composite_score'] = (
                0.4 * consistency_df['consistency_score'] +
                0.6 * consistency_df['confidence']
            )
            
            consistency_df = consistency_df.sort_values('composite_score', ascending=False)
        
        return consistency_df
    
    def analyze_prediction_trend(self,
                                historical_predictions: Dict[str, List[float]],
                                historical_actuals: Optional[Dict[str, List[float]]] = None) -> Dict:
        """
        分析预测趋势
        
        Args:
            historical_predictions: 历史预测数据
            historical_actuals: 历史实际数据
            
        Returns:
            Dict: 趋势分析结果
        """
        trend_analysis = {
            'overall_trend': {},
            'by_stock': {},
            'performance_metrics': {}
        }
        
        all_predictions = []
        all_actuals = []
        
        for stock_code, predictions in historical_predictions.items():
            # 个股趋势分析
            stock_trend = self._analyze_stock_trend(predictions)
            trend_analysis['by_stock'][stock_code] = stock_trend
            
            all_predictions.extend(predictions)
            
            # 如果有实际值
            if historical_actuals and stock_code in historical_actuals:
                actuals = historical_actuals[stock_code]
                min_len = min(len(predictions), len(actuals))
                
                if min_len > 0:
                    stock_performance = self._calculate_stock_performance(
                        predictions[:min_len], actuals[:min_len]
                    )
                    trend_analysis['performance_metrics'][stock_code] = stock_performance
                    
                    all_actuals.extend(actuals[:min_len])
        
        # 整体趋势分析
        if all_predictions:
            trend_analysis['overall_trend'] = self._analyze_stock_trend(all_predictions)
        
        # 整体性能指标
        if all_actuals and len(all_predictions) == len(all_actuals):
            overall_performance = self._calculate_stock_performance(all_predictions, all_actuals)
            trend_analysis['overall_performance'] = overall_performance
        
        return trend_analysis
    
    def _analyze_stock_trend(self, predictions: List[float]) -> Dict:
        """分析个股预测趋势"""
        if len(predictions) < 2:
            return {'trend': 'insufficient_data'}
        
        pred_series = pd.Series(predictions)
        
        # 趋势方向
        slope = np.polyfit(range(len(pred_series)), pred_series, 1)[0]
        
        if slope > 0.001:
            trend_direction = 'up'
        elif slope < -0.001:
            trend_direction = 'down'
        else:
            trend_direction = 'flat'
        
        # 波动性
        volatility = pred_series.std()
        
        # 自相关性
        autocorr = pred_series.autocorr(lag=1)
        
        # 趋势强度
        if len(pred_series) >= 5:
            ma_short = pred_series.rolling(window=3).mean()
            ma_long = pred_series.rolling(window=5).mean()
            trend_strength = abs(ma_short.iloc[-1] - ma_long.iloc[-1]) / (volatility + 1e-6)
        else:
            trend_strength = 0
        
        return {
            'trend_direction': trend_direction,
            'trend_strength': float(trend_strength),
            'slope': float(slope),
            'volatility': float(volatility),
            'autocorrelation': float(autocorr if not pd.isna(autocorr) else 0),
            'mean': float(pred_series.mean()),
            'std': float(pred_series.std())
        }
    
    def _calculate_stock_performance(self, predictions: List[float], actuals: List[float]) -> Dict:
        """计算个股预测性能"""
        predictions_array = np.array(predictions)
        actuals_array = np.array(actuals)
        
        errors = predictions_array - actuals_array
        
        performance = {
            'mae': float(np.mean(np.abs(errors))),
            'mse': float(np.mean(errors ** 2)),
            'rmse': float(np.sqrt(np.mean(errors ** 2))),
            'mean_error': float(np.mean(errors)),
            'std_error': float(np.std(errors)),
            'correlation': float(np.corrcoef(predictions_array, actuals_array)[0, 1]) if len(predictions) > 1 else 0,
            'r_squared': self._calculate_r_squared(predictions_array, actuals_array)
        }
        
        # 方向准确率
        pred_direction = np.where(predictions_array > 0, 1, 0)
        actual_direction = np.where(actuals_array > 0, 1, 0)
        performance['direction_accuracy'] = float(np.mean(pred_direction == actual_direction))
        
        # 预测偏差（偏乐观还是偏悲观）
        positive_bias = np.mean(errors[predictions_array > 0])
        negative_bias = np.mean(errors[predictions_array < 0])
        performance['positive_bias'] = float(positive_bias)
        performance['negative_bias'] = float(negative_bias)
        
        return performance
    
    def _calculate_r_squared(self, predictions: np.ndarray, actuals: np.ndarray) -> float:
        """计算R平方"""
        ss_res = np.sum((actuals - predictions) ** 2)
        ss_tot = np.sum((actuals - np.mean(actuals)) ** 2)
        
        if ss_tot == 0:
            return 0
        
        r2 = 1 - (ss_res / ss_tot)
        return float(r2)
    
    def create_visualization(self,
                            forecast_results: Dict[str, Any],
                            save_path: Optional[str] = None,
                            figsize: Tuple[int, int] = (15, 10)):
        """
        创建可视化
        
        Args:
            forecast_results: 预测结果
            save_path: 保存路径
            figsize: 图形大小
        """
        if not forecast_results:
            logger.warning("没有预测结果可供可视化")
            return
        
        # 创建图形
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # 1. 预测值分布
        all_predictions = []
        for result in forecast_results.values():
            if 'predictions' in result:
                all_predictions.extend(result['predictions'])
        
        if all_predictions:
            axes[0, 0].hist(all_predictions, bins=30, edgecolor='black', alpha=0.7)
            axes[0, 0].axvline(x=np.mean(all_predictions), color='red', linestyle='--', label='Mean')
            axes[0, 0].set_xlabel('Prediction Value')
            axes[0, 0].set_ylabel('Frequency')
            axes[0, 0].set_title('Distribution of Predictions')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
        
        # 2. 置信度分布
        confidences = []
        stock_codes = []
        for stock_code, result in forecast_results.items():
            if 'confidence' in result:
                confidences.append(result['confidence'])
                stock_codes.append(stock_code)
        
        if confidences:
            axes[0, 1].bar(stock_codes[:10], confidences[:10], alpha=0.7)
            axes[0, 1].set_xlabel('Stock Code')
            axes[0, 1].set_ylabel('Confidence')
            axes[0, 1].set_title('Prediction Confidence by Stock (Top 10)')
            axes[0, 1].tick_params(axis='x', rotation=45)
            axes[0, 1].grid(True, alpha=0.3)
        
        # 3. 预测方向分布
        directions = []
        for result in forecast_results.values():
            if 'direction' in result:
                directions.append(result['direction'])
        
        if directions:
            direction_counts = pd.Series(directions).value_counts()
            axes[1, 0].pie(direction_counts.values, labels=direction_counts.index, 
                          autopct='%1.1f%%', startangle=90)
            axes[1, 0].set_title('Distribution of Prediction Directions')
        
        # 4. 预测时间序列（示例股票）
        example_stocks = list(forecast_results.keys())[:3]
        for i, stock_code in enumerate(example_stocks):
            if i < 3 and 'predictions' in forecast_results[stock_code]:
                predictions = forecast_results[stock_code]['predictions']
                days = range(1, len(predictions) + 1)
                axes[1, 1].plot(days, predictions, marker='o', label=stock_code)
        
        if example_stocks:
            axes[1, 1].set_xlabel('Forecast Day')
            axes[1, 1].set_ylabel('Predicted Return')
            axes[1, 1].set_title('Multi-day Forecast for Example Stocks')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"可视化保存到: {save_path}")
        
        plt.show()
    
    def generate_summary_report(self,
                               forecast_results: Dict[str, Any],
                               evaluation_results: Optional[Dict] = None) -> Dict:
        """
        生成总结报告
        
        Args:
            forecast_results: 预测结果
            evaluation_results: 评估结果
            
        Returns:
            Dict: 总结报告
        """
        summary = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_stocks': len(forecast_results),
            'prediction_summary': {},
            'performance_summary': {},
            'recommendations': []
        }
        
        # 预测总结
        directions = []
        confidences = []
        all_predictions = []
        
        for result in forecast_results.values():
            if 'direction' in result:
                directions.append(result['direction'])
            if 'confidence' in result:
                confidences.append(result['confidence'])
            if 'predictions' in result:
                all_predictions.extend(result['predictions'])
        
        if directions:
            direction_counts = pd.Series(directions).value_counts().to_dict()
            summary['prediction_summary']['direction_distribution'] = direction_counts
            summary['prediction_summary']['bullish_ratio'] = direction_counts.get('up', 0) / len(directions)
        
        if confidences:
            summary['prediction_summary']['avg_confidence'] = np.mean(confidences)
            summary['prediction_summary']['confidence_std'] = np.std(confidences)
            summary['prediction_summary']['high_confidence_ratio'] = np.mean(np.array(confidences) > 0.7)
        
        if all_predictions:
            predictions_array = np.array(all_predictions)
            summary['prediction_summary']['avg_prediction'] = float(np.mean(predictions_array))
            summary['prediction_summary']['positive_prediction_ratio'] = float(np.mean(predictions_array > 0))
        
        # 性能总结
        if evaluation_results:
            summary['performance_summary'] = {
                'stocks_evaluated': evaluation_results.get('stocks_evaluated', 0),
                'avg_direction_accuracy': evaluation_results.get('avg_direction_accuracy', 0),
                'mae_by_day': evaluation_results.get('mae_by_day', {}),
                'mse_by_day': evaluation_results.get('mse_by_day', {})
            }
        
        # 生成建议
        bullish_ratio = summary['prediction_summary'].get('bullish_ratio', 0)
        avg_confidence = summary['prediction_summary'].get('avg_confidence', 0)
        
        if bullish_ratio > 0.6 and avg_confidence > 0.7:
            summary['recommendations'].append("市场情绪积极，建议增加仓位")
        elif bullish_ratio < 0.4 and avg_confidence > 0.7:
            summary['recommendations'].append("市场情绪消极，建议谨慎操作")
        else:
            summary['recommendations'].append("市场方向不明，建议观望或分散投资")
        
        if evaluation_results and 'avg_direction_accuracy' in evaluation_results:
            accuracy = evaluation_results['avg_direction_accuracy']
            if accuracy > 0.6:
                summary['recommendations'].append(f"模型预测准确率较高 ({accuracy:.1%})，可依赖模型信号")
            elif accuracy < 0.5:
                summary['recommendations'].append(f"模型预测准确率较低 ({accuracy:.1%})，建议结合其他分析")
        
        return summary
