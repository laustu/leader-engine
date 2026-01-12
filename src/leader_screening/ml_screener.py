import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
import pickle
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import xgboost as xgb
from .screening_strategy import ScreeningStrategy, StockScore

class MLScreener(ScreeningStrategy):
    """机器学习筛选器"""
    
    def __init__(self, config: Dict):
        super().__init__(config)
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = []
        self._init_model()
    
    def _init_model(self):
        """初始化机器学习模型"""
        model_type = self.config.get('model_type', 'xgboost')
        
        if model_type == 'xgboost':
            self.model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                objective='binary:logistic',
                random_state=42
            )
        elif model_type == 'random_forest':
            from sklearn.ensemble import RandomForestClassifier
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42
            )
        else:
            # 默认使用逻辑回归
            from sklearn.linear_model import LogisticRegression
            self.model = LogisticRegression(random_state=42)
    
    def calculate_scores(self, stock_data: pd.DataFrame, 
                        sector_data: pd.DataFrame) -> List[StockScore]:
        """
        使用机器学习模型计算股票分数
        
        Args:
            stock_data: 股票数据
            sector_data: 板块数据
            
        Returns:
            股票评分列表
        """
        if stock_data.empty:
            return []
        
        # 准备特征数据
        X = self._prepare_features(stock_data, sector_data)
        
        if X.empty:
            return []
        
        # 预测概率
        if self.model is not None:
            try:
                # 标准化特征
                X_scaled = self.scaler.transform(X)
                
                # 预测
                if hasattr(self.model, 'predict_proba'):
                    probabilities = self.model.predict_proba(X_scaled)
                    # 取正类的概率作为分数
                    scores = probabilities[:, 1] if probabilities.shape[1] > 1 else probabilities[:, 0]
                else:
                    scores = self.model.predict(X_scaled)
                
                # 转换为0-100分
                scores = scores * 100
                
            except Exception as e:
                print(f"模型预测失败: {e}")
                # 回退到多因子方法
                from .multi_factor_screener import MultiFactorScreener
                backup_screener = MultiFactorScreener(self.config)
                return backup_screener.calculate_scores(stock_data, sector_data)
        else:
            # 如果模型未训练，使用多因子方法
            from .multi_factor_screener import MultiFactorScreener
            backup_screener = MultiFactorScreener(self.config)
            return backup_screener.calculate_scores(stock_data, sector_data)
        
        # 创建StockScore对象
        stock_scores = []
        for i, (idx, row) in enumerate(stock_data.iterrows()):
            stock_code = row.get('code', str(idx))
            stock_name = row.get('name', '')
            sector = row.get('sector', '')
            
            # 获取因子分数（这里简化为使用所有特征）
            factor_scores = {}
            if i < len(scores):
                for j, col in enumerate(X.columns):
                    if j < 10:  # 只取前10个特征
                        factor_scores[col] = X.iloc[i, j]
            
            # 创建StockScore对象
            stock_score = StockScore(
                stock_code=stock_code,
                stock_name=stock_name,
                total_score=float(scores[i]) if i < len(scores) else 0,
                factor_scores=factor_scores,
                sector=sector,
                ranking=0,
                confidence=self._calculate_model_confidence()
            )
            
            stock_scores.append(stock_score)
        
        return stock_scores
    
    def _prepare_features(self, stock_data: pd.DataFrame,
                         sector_data: pd.DataFrame) -> pd.DataFrame:
        """准备特征数据"""
        features = pd.DataFrame(index=stock_data.index)
        
        # 价格动量特征
        for period in [1, 5, 20, 60]:
            col_name = f'return_{period}d'
            if col_name in stock_data.columns:
                features[col_name] = stock_data[col_name]
        
        # 成交量特征
        for col in ['volume_ratio', 'turnover_rate', 'avg_amount']:
            if col in stock_data.columns:
                features[col] = stock_data[col]
        
        # 相对强度特征
        for col in ['sector_relative_5d', 'market_relative_5d']:
            if col in stock_data.columns:
                features[col] = stock_data[col]
        
        # 基本面特征
        for col in ['roe', 'pe_ratio', 'pb_ratio', 'peg_ratio']:
            if col in stock_data.columns:
                features[col] = stock_data[col]
        
        # 技术指标特征
        for col in ['rsi', 'macd', 'bollinger_position', 'atr_ratio']:
            if col in stock_data.columns:
                features[col] = stock_data[col]
        
        # 处理缺失值
        features = features.fillna(features.mean())
        
        # 记录特征列
        self.feature_columns = features.columns.tolist()
        
        return features
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              X_val: pd.DataFrame = None, y_val: pd.Series = None):
        """
        训练模型
        
        Args:
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征（可选）
            y_val: 验证标签（可选）
        """
        if X_train.empty or y_train.empty:
            print("训练数据为空")
            return
        
        # 标准化特征
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # 训练模型
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            self.model.fit(
                X_train_scaled, y_train,
                eval_set=[(X_val_scaled, y_val)],
                verbose=False
            )
        else:
            self.model.fit(X_train_scaled, y_train)
        
        print("模型训练完成")
    
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """
        评估模型
        
        Args:
            X_test: 测试特征
            y_test: 测试标签
            
        Returns:
            评估指标字典
        """
        if X_test.empty or y_test.empty:
            return {}
        
        # 预测
        X_test_scaled = self.scaler.transform(X_test)
        y_pred = self.model.predict(X_test_scaled)
        y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]
        
        # 计算指标
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'auc': self._calculate_auc(y_test, y_pred_proba)
        }
        
        return metrics
    
    def _calculate_auc(self, y_true, y_score):
        """计算AUC"""
        try:
            from sklearn.metrics import roc_auc_score
            return roc_auc_score(y_true, y_score)
        except:
            return 0.5
    
    def get_feature_importance(self) -> pd.DataFrame:
        """获取特征重要性"""
        if self.model is None:
            return pd.DataFrame()
        
        importance_data = []
        
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            
            for i, (col, imp) in enumerate(zip(self.feature_columns, importances)):
                importance_data.append({
                    'feature': col,
                    'importance': imp,
                    'rank': i + 1
                })
        elif hasattr(self.model, 'coef_'):
            # 对于线性模型，使用系数绝对值
            coefs = np.abs(self.model.coef_[0])
            
            for i, (col, coef) in enumerate(zip(self.feature_columns, coefs)):
                importance_data.append({
                    'feature': col,
                    'importance': coef,
                    'rank': i + 1
                })
        
        df = pd.DataFrame(importance_data)
        if not df.empty:
            df = df.sort_values('importance', ascending=False).reset_index(drop=True)
        
        return df
    
    def _calculate_model_confidence(self) -> float:
        """计算模型置信度"""
        # 这里可以基于模型性能、训练数据质量等计算置信度
        # 简化版：返回固定值或基于模型属性
        
        if self.model is None:
            return 0.5
        
        # 基于模型类型和训练状态
        confidence = 0.7
        
        # 如果模型有feature_importances_，可以基于特征重要性计算
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            if len(importances) > 0:
                # 检查特征重要性是否集中
                top_3_importance = np.sort(importances)[-3:].sum()
                if top_3_importance > 0.5:  # 如果前3个特征占50%以上
                    confidence += 0.1
        
        return min(confidence, 1.0)
    
    def save_model(self, filepath: str):
        """保存模型"""
        if self.model is not None:
            model_data = {
                'model': self.model,
                'scaler': self.scaler,
                'feature_columns': self.feature_columns
            }
            with open(filepath, 'wb') as f:
                pickle.dump(model_data, f)
    
    def load_model(self, filepath: str):
        """加载模型"""
        try:
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.feature_columns = model_data['feature_columns']
            
            print(f"模型已加载: {filepath}")
        except Exception as e:
            print(f"加载模型失败: {e}")
    
    def create_training_data(self, historical_data: pd.DataFrame,
                           lookback_days: int = 60,
                           forward_days: int = 5,
                           target_threshold: float = 0.05) -> Tuple[pd.DataFrame, pd.Series]:
        """
        创建训练数据
        
        Args:
            historical_data: 历史数据
            lookback_days: 回看天数
            forward_days: 向前预测天数
            target_threshold: 目标阈值
            
        Returns:
            特征矩阵和标签
        """
        # 这里实现训练数据创建的复杂逻辑
        # 简化版：返回空数据
        
        warnings.warn("训练数据创建功能需要具体实现")
        return pd.DataFrame(), pd.Series()
        