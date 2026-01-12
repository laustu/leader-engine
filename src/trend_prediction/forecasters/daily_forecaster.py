"""
日度预测器 - 执行每日预测任务
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime, timedelta
import logging

from ..predictor import BasePredictor, PredictorFactory, ForecastResult
from ..feature_constructor import FeatureConstructor

logger = logging.getLogger(__name__)


class DailyForecaster:
    """日度预测器"""
    
    def __init__(self, config: Dict):
        """
        初始化日度预测器
        
        Args:
            config: 配置
        """
        self.config = config
        self.predictor = None
        self.feature_constructor = None
        self.forecast_cache = {}
        
    def initialize(self, predictor_type: str = 'ensemble'):
        """初始化预测器"""
        self.predictor = PredictorFactory.create_predictor(predictor_type, self.config)
        self.feature_constructor = FeatureConstructor(self.config)
        
        logger.info(f"初始化预测器: {predictor_type}")
    
    def prepare_training_data(self,
                             stock_data: Dict[str, pd.DataFrame],
                             market_data: pd.DataFrame,
                             sector_data: Optional[Dict[str, pd.DataFrame]] = None,
                             forecast_days: int = 5) -> Tuple[pd.DataFrame, pd.Series, Dict]:
        """
        准备训练数据
        
        Args:
            stock_data: 股票数据字典
            market_data: 市场数据
            sector_data: 板块数据字典
            forecast_days: 预测天数
            
        Returns:
            Tuple: (特征数据, 目标变量, 特征信息)
        """
        all_features = []
        all_targets = []
        feature_info = {}
        
        for stock_code, data in stock_data.items():
            try:
                # 获取板块数据
                sector_data_for_stock = None
                if sector_data and stock_code in sector_data:
                    sector_data_for_stock = sector_data[stock_code]
                
                # 创建特征
                features = self.feature_constructor.create_features(
                    data, market_data, sector_data_for_stock
                )
                
                # 创建目标变量
                target = self.feature_constructor.create_target_variable(
                    data, forecast_days, target_type='return'
                )
                
                # 对齐数据
                common_idx = features.index.intersection(target.index)
                if len(common_idx) > 50:  # 至少需要50个样本
                    features_aligned = features.loc[common_idx]
                    target_aligned = target.loc[common_idx]
                    
                    # 添加股票代码作为特征
                    features_aligned['stock_code_hash'] = hash(stock_code) % 1000
                    
                    all_features.append(features_aligned)
                    all_targets.append(target_aligned)
                    
                    feature_info[stock_code] = {
                        'n_samples': len(features_aligned),
                        'feature_cols': list(features_aligned.columns),
                        'date_range': (features_aligned.index[0], features_aligned.index[-1])
                    }
                    
            except Exception as e:
                logger.error(f"准备股票 {stock_code} 数据失败: {e}")
                continue
        
        if not all_features:
            raise ValueError("没有可用的训练数据")
        
        # 合并所有股票数据
        combined_features = pd.concat(all_features, axis=0)
        combined_target = pd.concat(all_targets, axis=0)
        
        # 清理数据
        combined_features = combined_features.fillna(method='ffill').fillna(method='bfill').fillna(0)
        combined_target = combined_target.fillna(method='ffill').fillna(method='bfill').fillna(0)
        
        # 移除仍然有缺失值的行
        valid_idx = ~combined_features.isna().any(axis=1) & ~combined_target.isna()
        combined_features = combined_features[valid_idx]
        combined_target = combined_target[valid_idx]
        
        logger.info(f"训练数据准备完成: {len(combined_features)} 个样本, {len(combined_features.columns)} 个特征")
        
        return combined_features, combined_target, feature_info
    
    def train_predictor(self,
                       stock_data: Dict[str, pd.DataFrame],
                       market_data: pd.DataFrame,
                       sector_data: Optional[Dict[str, pd.DataFrame]] = None,
                       validation_split: float = 0.2) -> Dict:
        """
        训练预测器
        
        Args:
            stock_data: 股票数据
            market_data: 市场数据
            sector_data: 板块数据
            validation_split: 验证集比例
            
        Returns:
            Dict: 训练结果
        """
        if self.predictor is None:
            self.initialize()
        
        # 准备数据
        X, y, feature_info = self.prepare_training_data(
            stock_data, market_data, sector_data
        )
        
        # 划分训练集和验证集
        n_samples = len(X)
        n_train = int(n_samples * (1 - validation_split))
        
        X_train = X.iloc[:n_train]
        y_train = y.iloc[:n_train]
        X_val = X.iloc[n_train:]
        y_val = y.iloc[n_train:]
        
        logger.info(f"训练集: {len(X_train)}, 验证集: {len(X_val)}")
        
        # 训练模型
        training_result = self.predictor.train(X_train, y_train, X_val, y_val)
        
        # 评估模型
        evaluation_result = self.predictor.evaluate(X_val, y_val)
        
        return {
            'training': training_result,
            'evaluation': evaluation_result,
            'feature_info': feature_info,
            'data_stats': {
                'total_samples': n_samples,
                'train_samples': len(X_train),
                'val_samples': len(X_val),
                'n_features': X.shape[1]
            }
        }
    
    def forecast_stock(self,
                      stock_code: str,
                      stock_data: pd.DataFrame,
                      market_data: pd.DataFrame,
                      sector_data: Optional[pd.DataFrame] = None,
                      forecast_days: int = 5) -> ForecastResult:
        """
        预测单只股票
        
        Args:
            stock_code: 股票代码
            stock_data: 股票数据
            market_data: 市场数据
            sector_data: 板块数据
            forecast_days: 预测天数
            
        Returns:
            ForecastResult: 预测结果
        """
        if self.predictor is None or not self.predictor.is_trained:
            raise ValueError("预测器未训练")
        
        # 使用缓存（如果可用）
        cache_key = f"{stock_code}_{stock_data.index[-1].date()}"
        if cache_key in self.forecast_cache:
            logger.debug(f"使用缓存预测: {stock_code}")
            return self.forecast_cache[cache_key]
        
        # 预测
        try:
            result = self.predictor.forecast_multi_days(
                stock_code=stock_code,
                stock_data=stock_data,
                forecast_days=forecast_days,
                market_data=market_data,
                sector_data=sector_data
            )
            
            # 缓存结果
            self.forecast_cache[cache_key] = result
            
            return result
            
        except Exception as e:
            logger.error(f"预测股票 {stock_code} 失败: {e}")
            return None
    
    def forecast_multiple_stocks(self,
                                stocks_data: Dict[str, pd.DataFrame],
                                market_data: pd.DataFrame,
                                sector_data: Optional[Dict[str, pd.DataFrame]] = None,
                                forecast_days: int = 5,
                                top_n: Optional[int] = None) -> Dict[str, ForecastResult]:
        """
        预测多只股票
        
        Args:
            stocks_data: 股票数据字典
            market_data: 市场数据
            sector_data: 板块数据字典
            forecast_days: 预测天数
            top_n: 只返回前N个预测结果
            
        Returns:
            Dict: 预测结果字典
        """
        forecast_results = {}
        
        for stock_code, stock_data in stocks_data.items():
            try:
                # 获取对应的板块数据
                sector_data_for_stock = None
                if sector_data and stock_code in sector_data:
                    sector_data_for_stock = sector_data[stock_code]
                
                result = self.forecast_stock(
                    stock_code=stock_code,
                    stock_data=stock_data,
                    market_data=market_data,
                    sector_data=sector_data_for_stock,
                    forecast_days=forecast_days
                )
                
                if result:
                    forecast_results[stock_code] = result
                    
            except Exception as e:
                logger.error(f"预测股票 {stock_code} 失败: {e}")
                continue
        
        # 按置信度排序
        if top_n is not None and len(forecast_results) > top_n:
            sorted_results = sorted(
                forecast_results.items(),
                key=lambda x: x[1].confidence,
                reverse=True
            )
            forecast_results = dict(sorted_results[:top_n])
        
        return forecast_results
    
    def generate_forecast_report(self,
                                forecast_results: Dict[str, ForecastResult],
                                historical_data: Optional[Dict[str, pd.DataFrame]] = None) -> pd.DataFrame:
        """
        生成预测报告
        
        Args:
            forecast_results: 预测结果
            historical_data: 历史数据
            
        Returns:
            DataFrame: 预测报告
        """
        report_data = []
        
        for stock_code, result in forecast_results.items():
            # 基础信息
            row = {
                'stock_code': stock_code,
                'forecast_date': result.forecast_date.strftime('%Y-%m-%d'),
                'direction': result.direction,
                'confidence': result.confidence,
                'model_type': result.model_info.get('model_type', 'unknown'),
                'forecast_days': result.model_info.get('forecast_days', 5)
            }
            
            # 预测值
            for i, pred in enumerate(result.predictions):
                row[f'day_{i+1}_pred'] = pred
            
            # 概率值
            for i, prob in enumerate(result.probabilities):
                row[f'day_{i+1}_prob'] = prob
            
            # 历史表现（如果有）
            if historical_data and stock_code in historical_data:
                hist_data = historical_data[stock_code]
                if 'close' in hist_data.columns:
                    recent_return = hist_data['close'].pct_change(5).iloc[-1] if len(hist_data) > 5 else 0
                    row['recent_5d_return'] = recent_return
            
            report_data.append(row)
        
        report_df = pd.DataFrame(report_data)
        
        # 计算综合得分
        if 'confidence' in report_df.columns and 'recent_5d_return' in report_df.columns:
            report_df['composite_score'] = (
                0.7 * report_df['confidence'] + 
                0.3 * report_df['recent_5d_return'].abs()
            )
            report_df = report_df.sort_values('composite_score', ascending=False)
        
        return report_df
    
    def evaluate_forecast_accuracy(self,
                                 forecast_results: Dict[str, ForecastResult],
                                 actual_returns: Dict[str, List[float]],
                                 evaluation_days: int = 5) -> Dict:
        """
        评估预测准确性
        
        Args:
            forecast_results: 预测结果
            actual_returns: 实际收益率
            evaluation_days: 评估天数
            
        Returns:
            Dict: 评估结果
        """
        if not forecast_results or not actual_returns:
            return {}
        
        evaluation_results = {
            'stocks_evaluated': 0,
            'direction_accuracy': [],
            'mae_by_day': {f'day_{i+1}': [] for i in range(evaluation_days)},
            'mse_by_day': {f'day_{i+1}': [] for i in range(evaluation_days)},
            'individual_results': {}
        }
        
        for stock_code, result in forecast_results.items():
            if stock_code not in actual_returns:
                continue
            
            actual = actual_returns[stock_code]
            predicted = result.predictions[:evaluation_days]
            
            if len(actual) != len(predicted):
                continue
            
            # 方向准确率
            actual_direction = [1 if r > 0 else 0 for r in actual]
            pred_direction = [1 if p > 0 else 0 for p in predicted]
            direction_accuracy = np.mean(np.array(actual_direction) == np.array(pred_direction))
            
            evaluation_results['direction_accuracy'].append(direction_accuracy)
            
            # 每日误差
            for i in range(len(predicted)):
                if i < len(actual):
                    error = predicted[i] - actual[i]
                    evaluation_results['mae_by_day'][f'day_{i+1}'].append(abs(error))
                    evaluation_results['mse_by_day'][f'day_{i+1}'].append(error ** 2)
            
            # 个股结果
            evaluation_results['individual_results'][stock_code] = {
                'direction_accuracy': direction_accuracy,
                'mae': np.mean([abs(p - a) for p, a in zip(predicted, actual) if i < len(actual)]),
                'correlation': np.corrcoef(predicted, actual[:len(predicted)])[0, 1] if len(predicted) > 1 else 0
            }
            
            evaluation_results['stocks_evaluated'] += 1
        
        # 汇总统计
        if evaluation_results['direction_accuracy']:
            evaluation_results['avg_direction_accuracy'] = np.mean(evaluation_results['direction_accuracy'])
            evaluation_results['std_direction_accuracy'] = np.std(evaluation_results['direction_accuracy'])
        
        for day in evaluation_results['mae_by_day']:
            if evaluation_results['mae_by_day'][day]:
                evaluation_results['mae_by_day'][day] = np.mean(evaluation_results['mae_by_day'][day])
                evaluation_results['mse_by_day'][day] = np.mean(evaluation_results['mse_by_day'][day])
        
        return evaluation_results
    
    def save_forecast_results(self,
                             forecast_results: Dict[str, ForecastResult],
                             report_df: pd.DataFrame,
                             save_path: str):
        """保存预测结果"""
        import pickle
        
        save_data = {
            'forecast_results': forecast_results,
            'report': report_df,
            'timestamp': datetime.now(),
            'config': self.config
        }
        
        with open(save_path, 'wb') as f:
            pickle.dump(save_data, f)
        
        logger.info(f"预测结果保存到: {save_path}")
        
        # 同时保存为CSV
        csv_path = save_path.replace('.pkl', '.csv')
        report_df.to_csv(csv_path, index=False)
        logger.info(f"预测报告保存到: {csv_path}")
    
    def load_forecast_results(self, load_path: str) -> Dict:
        """加载预测结果"""
        import pickle
        
        with open(load_path, 'rb') as f:
            save_data = pickle.load(f)
        
        logger.info(f"预测结果从 {load_path} 加载")
        
        return save_data
        