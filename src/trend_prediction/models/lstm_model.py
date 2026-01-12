"""
LSTM模型 - 基于LSTM的走势预测
"""
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from typing import Dict, List, Tuple, Optional, Any
import logging

from .base_model import BaseModel

logger = logging.getLogger(__name__)


class LSTMModel(BaseModel):
    """LSTM预测模型"""
    
    def __init__(self, config: Dict):
        super().__init__(config)
        
        # LSTM特定配置
        self.lstm_config = config.get('lstm', {
            'sequence_length': 20,
            'lstm_units': [64, 32],
            'dropout_rate': 0.2,
            'recurrent_dropout': 0.2,
            'dense_units': [32, 16],
            'learning_rate': 0.001
        })
        
        self.sequence_length = self.lstm_config['sequence_length']
        self.model = None
        self.scaler = None
        
    def _build_model(self, input_shape: Tuple) -> keras.Model:
        """构建LSTM模型"""
        model = keras.Sequential()
        
        # 输入层
        model.add(keras.layers.Input(shape=input_shape))
        
        # LSTM层
        lstm_units = self.lstm_config['lstm_units']
        for i, units in enumerate(lstm_units):
            return_sequences = (i < len(lstm_units) - 1)  # 最后一层不返回序列
            model.add(keras.layers.LSTM(
                units=units,
                return_sequences=return_sequences,
                dropout=self.lstm_config['dropout_rate'],
                recurrent_dropout=self.lstm_config['recurrent_dropout']
            ))
        
        # Dense层
        dense_units = self.lstm_config['dense_units']
        for units in dense_units:
            model.add(keras.layers.Dense(units, activation='relu'))
            model.add(keras.layers.Dropout(0.2))
        
        # 输出层
        if self.task_type == 'regression':
            model.add(keras.layers.Dense(1))
        elif self.task_type == 'classification':
            model.add(keras.layers.Dense(self.num_classes, activation='softmax'))
        
        # 编译模型
        optimizer = keras.optimizers.Adam(learning_rate=self.lstm_config['learning_rate'])
        
        if self.task_type == 'regression':
            model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        elif self.task_type == 'classification':
            model.compile(optimizer=optimizer, 
                         loss='categorical_crossentropy', 
                         metrics=['accuracy'])
        
        return model
    
    def _prepare_sequences(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """准备序列数据"""
        # 转换为numpy数组
        X_array = X.values
        
        # 创建序列
        sequences = []
        targets = [] if y is not None else None
        
        for i in range(len(X_array) - self.sequence_length + 1):
            seq = X_array[i:i + self.sequence_length]
            sequences.append(seq)
            
            if y is not None and i + self.sequence_length - 1 < len(y):
                target = y.iloc[i + self.sequence_length - 1]
                targets.append(target)
        
        sequences = np.array(sequences)
        
        if targets is not None:
            targets = np.array(targets)
            
            if self.task_type == 'classification':
                # 对分类目标进行one-hot编码
                targets = keras.utils.to_categorical(targets, num_classes=self.num_classes)
        
        return sequences, targets
    
    def train(self, 
              X_train: pd.DataFrame,
              y_train: pd.Series,
              X_val: Optional[pd.DataFrame] = None,
              y_val: Optional[pd.Series] = None) -> Dict:
        """训练模型"""
        # 确定任务类型
        self._determine_task_type(y_train)
        
        # 准备训练序列
        X_seq_train, y_seq_train = self._prepare_sequences(X_train, y_train)
        
        if X_seq_train.shape[0] == 0:
            logger.error("训练序列为空")
            return {}
        
        # 构建模型
        input_shape = (self.sequence_length, X_seq_train.shape[2])
        self.model = self._build_model(input_shape)
        
        # 回调函数
        callbacks = []
        
        # Early stopping
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss' if X_val is not None else 'loss',
            patience=10,
            restore_best_weights=True
        )
        callbacks.append(early_stopping)
        
        # 学习率调整
        lr_scheduler = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss' if X_val is not None else 'loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6
        )
        callbacks.append(lr_scheduler)
        
        # 准备验证数据
        validation_data = None
        if X_val is not None and y_val is not None:
            X_seq_val, y_seq_val = self._prepare_sequences(X_val, y_val)
            if X_seq_val.shape[0] > 0:
                validation_data = (X_seq_val, y_seq_val)
        
        # 训练模型
        history = self.model.fit(
            X_seq_train, y_seq_train,
            epochs=self.training_config['epochs'],
            batch_size=self.training_config['batch_size'],
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1
        )
        
        self.is_trained = True
        
        # 记录训练历史
        training_history = {
            'loss': history.history['loss'],
            'val_loss': history.history.get('val_loss', []),
            'epochs': len(history.history['loss'])
        }
        
        if self.task_type == 'regression':
            training_history['mae'] = history.history.get('mae', [])
            training_history['val_mae'] = history.history.get('val_mae', [])
        elif self.task_type == 'classification':
            training_history['accuracy'] = history.history.get('accuracy', [])
            training_history['val_accuracy'] = history.history.get('val_accuracy', [])
        
        return training_history
    
    def predict(self, 
                X: pd.DataFrame,
                return_proba: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """预测"""
        if not self.is_trained or self.model is None:
            raise ValueError("模型未训练")
        
        # 准备序列
        X_seq, _ = self._prepare_sequences(X)
        
        if X_seq.shape[0] == 0:
            logger.warning("预测序列为空")
            return np.array([]), None
        
        # 预测
        predictions = self.model.predict(X_seq, verbose=0)
        
        if self.task_type == 'regression':
            # 回归任务
            predictions = predictions.flatten()
            probabilities = None
        
        elif self.task_type == 'classification':
            # 分类任务
            if return_proba:
                probabilities = predictions
                predictions = np.argmax(predictions, axis=1)
            else:
                predictions = np.argmax(predictions, axis=1)
                probabilities = None
        
        # 只返回最后一个预测值（最近的时间点）
        if len(predictions) > 0:
            predictions = predictions[-1:]
            if probabilities is not None and len(probabilities) > 0:
                probabilities = probabilities[-1:]
        
        return predictions, probabilities
    
    def save(self, path: str):
        """保存模型"""
        if self.model is not None:
            self.model.save(path)
            logger.info(f"模型保存到: {path}")
    
    def load(self, path: str):
        """加载模型"""
        self.model = keras.models.load_model(path)
        self.is_trained = True
        logger.info(f"模型从 {path} 加载")
    
    def forecast_sequence(self,
                         X: pd.DataFrame,
                         steps: int = 5) -> np.ndarray:
        """
        多步预测
        
        Args:
            X: 输入特征
            steps: 预测步数
            
        Returns:
            np.ndarray: 多步预测结果
        """
        if not self.is_trained or self.model is None:
            raise ValueError("模型未训练")
        
        # 获取最近的序列
        X_seq, _ = self._prepare_sequences(X.tail(self.sequence_length * 2))
        
        if X_seq.shape[0] == 0:
            return np.array([])
        
        # 获取最后一个序列
        last_sequence = X_seq[-1:]
        
        # 递归预测
        predictions = []
        current_sequence = last_sequence.copy()
        
        for _ in range(steps):
            # 预测下一步
            pred = self.model.predict(current_sequence, verbose=0)
            
            if self.task_type == 'regression':
                pred_value = pred[0, 0]
            else:
                pred_value = np.argmax(pred[0])
            
            predictions.append(pred_value)
            
            # 更新序列（简化处理）
            # 实际应用中需要根据预测值更新特征
            if current_sequence.shape[1] > 1:
                # 移除第一个时间步，添加预测值
                current_sequence = np.roll(current_sequence, -1, axis=1)
                # 这里需要实际的特征更新逻辑
        
        return np.array(predictions)
