import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime
import warnings
import json

@dataclass
class OptimizationResult:
    """优化结果数据类"""
    optimization_id: str
    optimization_type: str
    best_parameters: Dict[str, Any]
    best_score: float
    optimization_history: List[Dict]
    start_time: datetime
    end_time: datetime
    total_iterations: int
    convergence_status: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            'optimization_id': self.optimization_id,
            'optimization_type': self.optimization_type,
            'best_parameters': self.best_parameters,
            'best_score': self.best_score,
            'total_iterations': self.total_iterations,
            'convergence_status': self.convergence_status,
            'duration_seconds': (self.end_time - self.start_time).total_seconds(),
            'metadata': self.metadata
        }
    
    def save(self, filepath: str):
        """保存优化结果"""
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
    
    @classmethod
    def load(cls, filepath: str):
        """加载优化结果"""
        import pickle
        with open(filepath, 'rb') as f:
            return pickle.load(f)

class Optimizer:
    """优化器基类"""
    
    def __init__(self, config: Dict):
        """
        初始化优化器
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.optimization_history = []
        self.best_score = -np.inf
        self.best_params = None
        self.current_iteration = 0
        
    def optimize(self, 
                 objective_function: Callable,
                 search_space: Dict,
                 max_iterations: int = 100,
                 **kwargs) -> OptimizationResult:
        """
        执行优化
        
        Args:
            objective_function: 目标函数
            search_space: 搜索空间
            max_iterations: 最大迭代次数
            
        Returns:
            优化结果
        """
        start_time = datetime.now()
        
        # 生成优化ID
        optimization_id = self._generate_optimization_id()
        
        # 初始化优化历史
        self.optimization_history = []
        self.best_score = -np.inf
        self.best_params = None
        self.current_iteration = 0
        
        # 执行优化循环
        for iteration in range(max_iterations):
            self.current_iteration = iteration
            
            # 获取下一组参数
            params = self._get_next_parameters(search_space)
            
            # 评估目标函数
            score, additional_info = self._evaluate_objective(
                objective_function, params, **kwargs
            )
            
            # 更新最佳结果
            if score > self.best_score:
                self.best_score = score
                self.best_params = params
            
            # 记录迭代结果
            iteration_result = {
                'iteration': iteration,
                'parameters': params,
                'score': score,
                'best_score': self.best_score,
                'additional_info': additional_info
            }
            self.optimization_history.append(iteration_result)
            
            # 检查收敛条件
            if self._check_convergence():
                break
        
        # 创建优化结果
        result = OptimizationResult(
            optimization_id=optimization_id,
            optimization_type=self.__class__.__name__,
            best_parameters=self.best_params,
            best_score=self.best_score,
            optimization_history=self.optimization_history,
            start_time=start_time,
            end_time=datetime.now(),
            total_iterations=self.current_iteration + 1,
            convergence_status=self._determine_convergence_status(),
            metadata={
                'search_space': search_space,
                'max_iterations': max_iterations,
                'config': self.config
            }
        )
        
        return result
    
    def _generate_optimization_id(self) -> str:
        """生成优化ID"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        random_suffix = np.random.randint(1000, 9999)
        return f"opt_{timestamp}_{random_suffix}"
    
    def _get_next_parameters(self, search_space: Dict) -> Dict:
        """获取下一组参数（需子类实现）"""
        raise NotImplementedError
    
    def _evaluate_objective(self, 
                          objective_function: Callable,
                          params: Dict,
                          **kwargs) -> Tuple[float, Dict]:
        """评估目标函数"""
        try:
            result = objective_function(params, **kwargs)
            
            if isinstance(result, tuple):
                score = result[0]
                additional_info = result[1] if len(result) > 1 else {}
            else:
                score = result
                additional_info = {}
            
            return float(score), additional_info
            
        except Exception as e:
            warnings.warn(f"目标函数评估失败: {e}")
            return -np.inf, {'error': str(e)}
    
    def _check_convergence(self) -> bool:
        """检查收敛条件（需子类实现）"""
        return False
    
    def _determine_convergence_status(self) -> str:
        """确定收敛状态"""
        if self.current_iteration < 5:
            return 'insufficient_iterations'
        
        # 检查最近几次迭代的改进
        recent_scores = [h['score'] for h in self.optimization_history[-5:]]
        if np.std(recent_scores) < 1e-6:
            return 'converged'
        else:
            return 'max_iterations_reached'
    
    def plot_optimization_history(self, save_path: Optional[str] = None):
        """绘制优化历史"""
        import matplotlib.pyplot as plt
        
        if not self.optimization_history:
            print("没有优化历史数据可绘制")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # 1. 分数变化曲线
        ax1 = axes[0, 0]
        iterations = [h['iteration'] for h in self.optimization_history]
        scores = [h['score'] for h in self.optimization_history]
        best_scores = [h['best_score'] for h in self.optimization_history]
        
        ax1.plot(iterations, scores, 'b-', alpha=0.5, label='当前分数')
        ax1.plot(iterations, best_scores, 'r-', linewidth=2, label='最佳分数')
        ax1.set_xlabel('迭代次数')
        ax1.set_ylabel('分数')
        ax1.set_title('优化进度')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 参数重要性（如果有参数值的话）
        ax2 = axes[0, 1]
        # 这里需要根据具体优化类型实现
        
        # 3. 收敛性检查
        ax3 = axes[1, 0]
        if len(scores) > 10:
            window_size = min(10, len(scores) // 4)
            rolling_mean = np.convolve(scores, np.ones(window_size)/window_size, mode='valid')
            ax3.plot(range(window_size-1, len(scores)), rolling_mean, 'g-')
            ax3.set_xlabel('迭代次数')
            ax3.set_ylabel(f'滚动平均分数 (窗口={window_size})')
            ax3.set_title('收敛性分析')
            ax3.grid(True, alpha=0.3)
        
        # 4. 分数分布直方图
        ax4 = axes[1, 1]
        ax4.hist(scores, bins=20, alpha=0.7, edgecolor='black')
        ax4.axvline(x=np.mean(scores), color='red', linestyle='--', label=f'均值: {np.mean(scores):.3f}')
        ax4.set_xlabel('分数')
        ax4.set_ylabel('频率')
        ax4.set_title('分数分布')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存至: {save_path}")
        
        plt.show()
    
    def get_optimization_summary(self) -> Dict:
        """获取优化摘要"""
        if not self.optimization_history:
            return {}
        
        scores = [h['score'] for h in self.optimization_history]
        
        return {
            'best_score': self.best_score,
            'average_score': np.mean(scores),
            'std_score': np.std(scores),
            'total_iterations': len(self.optimization_history),
            'improvement_rate': self._calculate_improvement_rate(),
            'parameter_sensitivity': self._estimate_parameter_sensitivity()
        }
    
    def _calculate_improvement_rate(self) -> float:
        """计算改进率"""
        if len(self.optimization_history) < 2:
            return 0.0
        
        initial_score = self.optimization_history[0]['score']
        final_score = self.optimization_history[-1]['score']
        
        if initial_score != 0:
            return (final_score - initial_score) / abs(initial_score)
        else:
            return 0.0
    
    def _estimate_parameter_sensitivity(self) -> Dict:
        """估计参数敏感性（简化版）"""
        # 这里需要根据具体的优化历史分析参数敏感性
        # 简化版：返回空字典
        return {}
        