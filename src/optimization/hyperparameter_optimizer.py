import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
import optuna
from optuna.samplers import TPESampler, RandomSampler, CmaEsSampler
from optuna.pruners import MedianPruner, SuccessiveHalvingPruner
import warnings
from datetime import datetime
import pickle

from .optimizer import Optimizer, OptimizationResult

class HyperparameterOptimizer(Optimizer):
    """超参数优化器"""
    
    def __init__(self, config: Dict):
        super().__init__(config)
        self.study = None
        self.sampler_type = config.get('sampler', 'tpe')
        self.pruner_type = config.get('pruner', 'median')
        self.direction = config.get('direction', 'maximize')
        
    def optimize(self,
                 objective_function: Callable,
                 search_space: Dict,
                 max_iterations: int = 100,
                 n_trials: Optional[int] = None,
                 timeout: Optional[int] = None,
                 **kwargs) -> OptimizationResult:
        """
        执行超参数优化
        
        Args:
            objective_function: 目标函数
            search_space: 搜索空间
            max_iterations: 最大迭代次数
            n_trials: 试验次数（如果提供，则忽略max_iterations）
            timeout: 超时时间（秒）
            
        Returns:
            优化结果
        """
        if n_trials is None:
            n_trials = max_iterations
        
        # 创建Optuna study
        study_name = f"hyperparam_opt_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # 选择采样器
        sampler = self._create_sampler()
        
        # 选择剪枝器
        pruner = self._create_pruner()
        
        # 创建study
        self.study = optuna.create_study(
            study_name=study_name,
            direction=self.direction,
            sampler=sampler,
            pruner=pruner,
            storage=None  # 使用内存存储
        )
        
        # 包装目标函数以支持Optuna
        def optuna_objective(trial):
            # 根据搜索空间建议参数
            params = {}
            for param_name, param_config in search_space.items():
                param_type = param_config.get('type', 'float')
                
                if param_type == 'float':
                    if 'log' in param_config and param_config['log']:
                        params[param_name] = trial.suggest_float(
                            param_name,
                            param_config['min'],
                            param_config['max'],
                            log=True
                        )
                    else:
                        params[param_name] = trial.suggest_float(
                            param_name,
                            param_config['min'],
                            param_config['max']
                        )
                
                elif param_type == 'int':
                    if 'log' in param_config and param_config['log']:
                        params[param_name] = trial.suggest_int(
                            param_name,
                            param_config['min'],
                            param_config['max'],
                            log=True
                        )
                    else:
                        params[param_name] = trial.suggest_int(
                            param_name,
                            param_config['min'],
                            param_config['max']
                        )
                
                elif param_type == 'categorical':
                    params[param_name] = trial.suggest_categorical(
                        param_name,
                        param_config['choices']
                    )
                
                else:
                    raise ValueError(f"不支持的参数类型: {param_type}")
            
            # 评估目标函数
            score, additional_info = self._evaluate_objective(
                objective_function, params, **kwargs
            )
            
            # 存储额外信息
            for key, value in additional_info.items():
                trial.set_user_attr(key, value)
            
            return score
        
        # 运行优化
        start_time = datetime.now()
        
        try:
            self.study.optimize(
                optuna_objective,
                n_trials=n_trials,
                timeout=timeout,
                show_progress_bar=True
            )
        except Exception as e:
            warnings.warn(f"优化过程中出现错误: {e}")
        
        # 提取优化历史
        optimization_history = []
        for trial in self.study.trials:
            iteration_result = {
                'iteration': trial.number,
                'parameters': trial.params,
                'score': trial.value,
                'best_score': self.study.best_value,
                'additional_info': trial.user_attrs
            }
            optimization_history.append(iteration_result)
        
        # 创建优化结果
        optimization_id = self._generate_optimization_id()
        
        result = OptimizationResult(
            optimization_id=optimization_id,
            optimization_type=self.__class__.__name__,
            best_parameters=self.study.best_params,
            best_score=self.study.best_value,
            optimization_history=optimization_history,
            start_time=start_time,
            end_time=datetime.now(),
            total_iterations=len(self.study.trials),
            convergence_status=self._determine_optuna_convergence(),
            metadata={
                'search_space': search_space,
                'n_trials': n_trials,
                'timeout': timeout,
                'sampler': self.sampler_type,
                'pruner': self.pruner_type,
                'direction': self.direction
            }
        )
        
        return result
    
    def _create_sampler(self):
        """创建采样器"""
        if self.sampler_type == 'tpe':
            return TPESampler(seed=42)
        elif self.sampler_type == 'random':
            return RandomSampler(seed=42)
        elif self.sampler_type == 'cmaes':
            return CmaEsSampler(seed=42)
        else:
            warnings.warn(f"未知的采样器类型: {self.sampler_type}，使用TPE")
            return TPESampler(seed=42)
    
    def _create_pruner(self):
        """创建剪枝器"""
        if self.pruner_type == 'median':
            return MedianPruner()
        elif self.pruner_type == 'halving':
            return SuccessiveHalvingPruner()
        else:
            return None
    
    def _determine_optuna_convergence(self) -> str:
        """确定Optuna收敛状态"""
        if self.study is None or len(self.study.trials) < 10:
            return 'insufficient_trials'
        
        # 检查最近10次试验的改进
        recent_trials = self.study.trials[-10:]
        recent_values = [t.value for t in recent_trials if t.value is not None]
        
        if not recent_values:
            return 'unknown'
        
        # 如果最近10次试验的标准差很小，认为收敛
        if np.std(recent_values) < 1e-6:
            return 'converged'
        
        # 检查是否有明显的改进
        if len(self.study.trials) > 20:
            early_values = [t.value for t in self.study.trials[:10] if t.value is not None]
            late_values = [t.value for t in self.study.trials[-10:] if t.value is not None]
            
            if early_values and late_values:
                early_mean = np.mean(early_values)
                late_mean = np.mean(late_values)
                
                if abs(late_mean - early_mean) / abs(early_mean) < 0.01:
                    return 'converged'
        
        return 'max_trials_reached'
    
    def get_parameter_importance(self) -> Dict:
        """获取参数重要性"""
        if self.study is None:
            return {}
        
        try:
            # 使用Optuna的Fanova重要性
            importance = optuna.importance.get_param_importances(self.study)
            return importance
        except Exception as e:
            warnings.warn(f"计算参数重要性失败: {e}")
            return {}
    
    def plot_parameter_relationships(self, save_path: Optional[str] = None):
        """绘制参数关系图"""
        if self.study is None:
            print("没有study数据")
            return
        
        try:
            # 1. 平行坐标图
            fig1 = optuna.visualization.plot_parallel_coordinate(self.study)
            
            # 2. 参数重要性图
            fig2 = optuna.visualization.plot_param_importances(self.study)
            
            # 3. 切片图
            fig3 = optuna.visualization.plot_slice(self.study)
            
            # 显示图表
            fig1.show()
            fig2.show()
            fig3.show()
            
            if save_path:
                # 保存图表（需要额外处理）
                pass
                
        except Exception as e:
            warnings.warn(f"绘制参数关系图失败: {e}")
    
    def create_hyperparameter_report(self, result: OptimizationResult) -> Dict:
        """创建超参数优化报告"""
        report = {
            'summary': {
                'best_score': result.best_score,
                'total_trials': result.total_iterations,
                'optimization_duration': result.end_time - result.start_time,
                'convergence_status': result.convergence_status
            },
            'best_parameters': result.best_parameters,
            'parameter_importance': self.get_parameter_importance(),
            'optimization_settings': result.metadata
        }
        
        # 添加统计信息
        scores = [trial['score'] for trial in result.optimization_history]
        report['statistics'] = {
            'mean_score': np.mean(scores),
            'std_score': np.std(scores),
            'min_score': np.min(scores),
            'max_score': np.max(scores),
            'median_score': np.median(scores)
        }
        
        # 添加改进分析
        if len(scores) > 1:
            improvement = (scores[-1] - scores[0]) / abs(scores[0]) if scores[0] != 0 else 0
            report['improvement_analysis'] = {
                'initial_score': scores[0],
                'final_score': scores[-1],
                'relative_improvement': improvement,
                'absolute_improvement': scores[-1] - scores[0]
            }
        
        return report
    
    def save_study(self, filepath: str):
        """保存study"""
        if self.study is not None:
            with open(filepath, 'wb') as f:
                pickle.dump(self.study, f)
    
    def load_study(self, filepath: str):
        """加载study"""
        with open(filepath, 'rb') as f:
            self.study = pickle.load(f)
    
    def suggest_parameters(self, n_suggestions: int = 5) -> List[Dict]:
        """建议参数组合"""
        if self.study is None:
            return []
        
        suggestions = []
        
        for _ in range(n_suggestions):
            # 使用Optuna的sampler建议参数
            trial = self.study.ask()
            suggestions.append(trial.params)
        
        return suggestions
    
    def optimize_with_warm_start(self,
                                objective_function: Callable,
                                search_space: Dict,
                                previous_study_path: str,
                                n_additional_trials: int = 50,
                                **kwargs) -> OptimizationResult:
        """
        使用热启动进行优化
        
        Args:
            objective_function: 目标函数
            search_space: 搜索空间
            previous_study_path: 之前study的路径
            n_additional_trials: 额外的试验次数
            
        Returns:
            优化结果
        """
        # 加载之前的study
        self.load_study(previous_study_path)
        
        if self.study is None:
            warnings.warn("无法加载之前的study，进行常规优化")
            return self.optimize(objective_function, search_space, 
                               max_iterations=n_additional_trials, **kwargs)
        
        # 继续优化
        def optuna_objective(trial):
            # 根据搜索空间建议参数
            params = {}
            for param_name, param_config in search_space.items():
                param_type = param_config.get('type', 'float')
                
                if param_type == 'float':
                    params[param_name] = trial.suggest_float(
                        param_name,
                        param_config['min'],
                        param_config['max']
                    )
                elif param_type == 'int':
                    params[param_name] = trial.suggest_int(
                        param_name,
                        param_config['min'],
                        param_config['max']
                    )
                elif param_type == 'categorical':
                    params[param_name] = trial.suggest_categorical(
                        param_name,
                        param_config['choices']
                    )
            
            score, additional_info = self._evaluate_objective(
                objective_function, params, **kwargs
            )
            
            for key, value in additional_info.items():
                trial.set_user_attr(key, value)
            
            return score
        
        # 运行额外的优化
        start_time = datetime.now()
        
        try:
            self.study.optimize(
                optuna_objective,
                n_trials=n_additional_trials,
                show_progress_bar=True
            )
        except Exception as e:
            warnings.warn(f"优化过程中出现错误: {e}")
        
        # 创建优化结果
        optimization_history = []
        for trial in self.study.trials:
            iteration_result = {
                'iteration': trial.number,
                'parameters': trial.params,
                'score': trial.value,
                'best_score': self.study.best_value,
                'additional_info': trial.user_attrs
            }
            optimization_history.append(iteration_result)
        
        optimization_id = self._generate_optimization_id()
        
        result = OptimizationResult(
            optimization_id=optimization_id,
            optimization_type=f"{self.__class__.__name__}_warm_start",
            best_parameters=self.study.best_params,
            best_score=self.study.best_value,
            optimization_history=optimization_history,
            start_time=start_time,
            end_time=datetime.now(),
            total_iterations=len(self.study.trials),
            convergence_status=self._determine_optuna_convergence(),
            metadata={
                'search_space': search_space,
                'n_additional_trials': n_additional_trials,
                'total_trials': len(self.study.trials),
                'previous_study': previous_study_path,
                'warm_start': True
            }
        )
        
        return result
