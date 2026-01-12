import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Callable
import warnings
from datetime import datetime, timedelta
from scipy import optimize
import itertools

from .optimizer import Optimizer, OptimizationResult

class StrategyOptimizer(Optimizer):
    """策略优化器"""
    
    def __init__(self, config: Dict):
        super().__init__(config)
        self.strategy_parameters = {}
        self.performance_metrics = {}
        self.optimization_constraints = {}
        
    def optimize(self,
                 strategy_function: Callable,
                 parameter_space: Dict,
                 historical_data: pd.DataFrame,
                 performance_metric: str = 'sharpe_ratio',
                 max_iterations: int = 100,
                 optimization_method: str = 'grid_search',
                 **kwargs) -> OptimizationResult:
        """
        执行策略优化
        
        Args:
            strategy_function: 策略函数
            parameter_space: 参数空间
            historical_data: 历史数据
            performance_metric: 性能指标
            max_iterations: 最大迭代次数
            optimization_method: 优化方法
            
        Returns:
            优化结果
        """
        start_time = datetime.now()
        
        # 生成优化ID
        optimization_id = self._generate_optimization_id()
        
        # 根据优化方法选择策略
        if optimization_method == 'grid_search':
            result = self._grid_search_optimization(
                strategy_function, parameter_space, historical_data,
                performance_metric, max_iterations, **kwargs
            )
        elif optimization_method == 'genetic':
            result = self._genetic_optimization(
                strategy_function, parameter_space, historical_data,
                performance_metric, max_iterations, **kwargs
            )
        elif optimization_method == 'bayesian':
            result = self._bayesian_optimization(
                strategy_function, parameter_space, historical_data,
                performance_metric, max_iterations, **kwargs
            )
        else:
            raise ValueError(f"不支持的优化方法: {optimization_method}")
        
        # 更新优化历史
        result.start_time = start_time
        result.end_time = datetime.now()
        result.optimization_id = optimization_id
        result.optimization_type = f"strategy_{optimization_method}"
        
        # 保存优化结果
        self.strategy_parameters = result.best_parameters
        self.performance_metrics = self._calculate_performance_metrics(
            strategy_function, result.best_parameters, historical_data, **kwargs
        )
        
        return result
    
    def _grid_search_optimization(self,
                                 strategy_function: Callable,
                                 parameter_space: Dict,
                                 historical_data: pd.DataFrame,
                                 performance_metric: str,
                                 max_iterations: int,
                                 **kwargs) -> OptimizationResult:
        """网格搜索优化"""
        # 生成参数网格
        param_grid = self._generate_parameter_grid(parameter_space, max_iterations)
        
        # 定义目标函数
        def objective_function(params, **kwargs):
            # 运行策略
            strategy_results = strategy_function(params, historical_data, **kwargs)
            
            # 计算性能指标
            score = self._calculate_performance_score(strategy_results, performance_metric)
            
            # 记录额外信息
            additional_info = {
                'performance_metrics': self._extract_performance_metrics(strategy_results),
                'strategy_results': self._summarize_strategy_results(strategy_results)
            }
            
            return score, additional_info
        
        # 执行网格搜索
        optimization_history = []
        best_score = -np.inf
        best_params = None
        
        for i, params in enumerate(param_grid):
            if i >= max_iterations:
                break
            
            # 评估策略
            score, additional_info = self._evaluate_objective(
                objective_function, params, **kwargs
            )
            
            # 更新最佳结果
            if score > best_score:
                best_score = score
                best_params = params
            
            # 记录迭代结果
            iteration_result = {
                'iteration': i,
                'parameters': params,
                'score': score,
                'best_score': best_score,
                'additional_info': additional_info
            }
            optimization_history.append(iteration_result)
            
            # 打印进度
            if (i + 1) % 10 == 0:
                print(f"进度: {i+1}/{min(len(param_grid), max_iterations)}, "
                      f"最佳分数: {best_score:.4f}")
        
        # 创建优化结果
        result = OptimizationResult(
            optimization_id=self._generate_optimization_id(),
            optimization_type='strategy_grid_search',
            best_parameters=best_params,
            best_score=best_score,
            optimization_history=optimization_history,
            start_time=datetime.now(),
            end_time=datetime.now(),
            total_iterations=min(len(param_grid), max_iterations),
            convergence_status='grid_search_completed',
            metadata={
                'parameter_space': parameter_space,
                'performance_metric': performance_metric,
                'optimization_method': 'grid_search',
                'max_iterations': max_iterations,
                'total_grid_points': len(param_grid)
            }
        )
        
        return result
    
    def _genetic_optimization(self,
                             strategy_function: Callable,
                             parameter_space: Dict,
                             historical_data: pd.DataFrame,
                             performance_metric: str,
                             max_iterations: int,
                             **kwargs) -> OptimizationResult:
        """遗传算法优化"""
        from deap import base, creator, tools, algorithms
        
        # 定义目标函数
        def objective_function(params, **kwargs):
            # 运行策略
            strategy_results = strategy_function(params, historical_data, **kwargs)
            
            # 计算性能指标
            score = self._calculate_performance_score(strategy_results, performance_metric)
            
            return score
        
        # 创建遗传算法所需的数据结构
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        creator.create("Individual", list, fitness=creator.FitnessMax)
        
        # 初始化工具箱
        toolbox = base.Toolbox()
        
        # 定义参数生成函数
        param_generators = {}
        for param_name, param_config in parameter_space.items():
            param_type = param_config.get('type', 'float')
            
            if param_type == 'float':
                low = param_config['min']
                high = param_config['max']
                
                def make_float_generator(low, high):
                    return lambda: np.random.uniform(low, high)
                
                param_generators[param_name] = make_float_generator(low, high)
            
            elif param_type == 'int':
                low = param_config['min']
                high = param_config['max']
                
                def make_int_generator(low, high):
                    return lambda: np.random.randint(low, high + 1)
                
                param_generators[param_name] = make_int_generator(low, high)
            
            elif param_type == 'categorical':
                choices = param_config['choices']
                
                def make_categorical_generator(choices):
                    return lambda: np.random.choice(choices)
                
                param_generators[param_name] = make_categorical_generator(choices)
        
        # 注册个体和种群生成函数
        def create_individual():
            individual = []
            for param_name in parameter_space.keys():
                generator = param_generators[param_name]
                individual.append(generator())
            return creator.Individual(individual)
        
        toolbox.register("individual", create_individual)
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        
        # 定义评估函数
        def evaluate(individual):
            # 将个体转换为参数字典
            params = {}
            for i, (param_name, param_config) in enumerate(parameter_space.items()):
                param_type = param_config.get('type', 'float')
                value = individual[i]
                
                if param_type == 'int':
                    value = int(value)
                
                params[param_name] = value
            
            # 评估策略
            score = objective_function(params, **kwargs)
            return (score,)
        
        toolbox.register("evaluate", evaluate)
        
        # 定义遗传操作
        toolbox.register("mate", tools.cxBlend, alpha=0.5)
        
        def mutate(individual, indpb=0.1):
            for i, (param_name, param_config) in enumerate(parameter_space.items()):
                if np.random.random() < indpb:
                    param_type = param_config.get('type', 'float')
                    
                    if param_type == 'float':
                        low = param_config['min']
                        high = param_config['max']
                        individual[i] = np.random.uniform(low, high)
                    
                    elif param_type == 'int':
                        low = param_config['min']
                        high = param_config['max']
                        individual[i] = np.random.randint(low, high + 1)
                    
                    elif param_type == 'categorical':
                        choices = param_config['choices']
                        individual[i] = np.random.choice(choices)
            
            return individual,
        
        toolbox.register("mutate", mutate, indpb=0.2)
        toolbox.register("select", tools.selTournament, tournsize=3)
        
        # 创建初始种群
        population_size = min(50, max_iterations // 2)
        population = toolbox.population(n=population_size)
        
        # 运行遗传算法
        n_generations = max_iterations // population_size
        
        optimization_history = []
        best_score = -np.inf
        best_individual = None
        
        for gen in range(n_generations):
            # 选择下一代
            offspring = toolbox.select(population, len(population))
            
            # 克隆选中的个体
            offspring = list(map(toolbox.clone, offspring))
            
            # 应用交叉和变异
            for child1, child2 in zip(offspring[::2], offspring[1::2]):
                if np.random.random() < 0.5:
                    toolbox.mate(child1, child2)
                    del child1.fitness.values
                    del child2.fitness.values
            
            for mutant in offspring:
                if np.random.random() < 0.2:
                    toolbox.mutate(mutant)
                    del mutant.fitness.values
            
            # 评估新的个体
            invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
            fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
            for ind, fit in zip(invalid_ind, fitnesses):
                ind.fitness.values = fit
            
            # 替换种群
            population[:] = offspring
            
            # 记录最佳个体
            current_best = tools.selBest(population, 1)[0]
            current_score = current_best.fitness.values[0]
            
            if current_score > best_score:
                best_score = current_score
                best_individual = current_best
            
            # 记录迭代结果
            iteration_result = {
                'generation': gen,
                'best_score': best_score,
                'population_size': len(population),
                'average_fitness': np.mean([ind.fitness.values[0] for ind in population])
            }
            optimization_history.append(iteration_result)
            
            # 打印进度
            if (gen + 1) % 5 == 0:
                print(f"代: {gen+1}/{n_generations}, 最佳分数: {best_score:.4f}")
        
        # 将最佳个体转换为参数字典
        best_params = {}
        if best_individual is not None:
            for i, (param_name, param_config) in enumerate(parameter_space.items()):
                param_type = param_config.get('type', 'float')
                value = best_individual[i]
                
                if param_type == 'int':
                    value = int(value)
                
                best_params[param_name] = value
        
        # 创建优化结果
        result = OptimizationResult(
            optimization_id=self._generate_optimization_id(),
            optimization_type='strategy_genetic',
            best_parameters=best_params,
            best_score=best_score,
            optimization_history=optimization_history,
            start_time=datetime.now(),
            end_time=datetime.now(),
            total_iterations=n_generations * population_size,
            convergence_status='genetic_completed',
            metadata={
                'parameter_space': parameter_space,
                'performance_metric': performance_metric,
                'optimization_method': 'genetic',
                'max_iterations': max_iterations,
                'population_size': population_size,
                'n_generations': n_generations
            }
        )
        
        return result
    
    def _bayesian_optimization(self,
                              strategy_function: Callable,
                              parameter_space: Dict,
                              historical_data: pd.DataFrame,
                              performance_metric: str,
                              max_iterations: int,
                              **kwargs) -> OptimizationResult:
        """贝叶斯优化"""
        try:
            from skopt import gp_minimize
            from skopt.space import Real, Integer, Categorical
            from skopt.utils import use_named_args
            
            # 将参数空间转换为skopt格式
            dimensions = []
            param_names = []
            
            for param_name, param_config in parameter_space.items():
                param_type = param_config.get('type', 'float')
                
                if param_type == 'float':
                    dimension = Real(
                        low=param_config['min'],
                        high=param_config['max'],
                        name=param_name
                    )
                
                elif param_type == 'int':
                    dimension = Integer(
                        low=param_config['min'],
                        high=param_config['max'],
                        name=param_name
                    )
                
                elif param_type == 'categorical':
                    dimension = Categorical(
                        categories=param_config['choices'],
                        name=param_name
                    )
                
                dimensions.append(dimension)
                param_names.append(param_name)
            
            # 定义目标函数（负号因为skopt默认最小化）
            @use_named_args(dimensions)
            def objective(**params):
                # 运行策略
                strategy_results = strategy_function(params, historical_data, **kwargs)
                
                # 计算性能指标
                score = self._calculate_performance_score(strategy_results, performance_metric)
                
                # skopt最小化目标，所以返回负分
                return -score
            
            # 运行贝叶斯优化
            result_gp = gp_minimize(
                func=objective,
                dimensions=dimensions,
                n_calls=max_iterations,
                random_state=42,
                verbose=True
            )
            
            # 提取优化历史
            optimization_history = []
            for i, (params, score) in enumerate(zip(result_gp.x_iters, result_gp.func_vals)):
                # 将参数列表转换为字典
                param_dict = {name: value for name, value in zip(param_names, params)}
                
                iteration_result = {
                    'iteration': i,
                    'parameters': param_dict,
                    'score': -score,  # 转换回正分
                    'best_score': -result_gp.fun,
                    'additional_info': {}
                }
                optimization_history.append(iteration_result)
            
            # 创建最佳参数字典
            best_params = {name: value for name, value in zip(param_names, result_gp.x)}
            
            # 创建优化结果
            result = OptimizationResult(
                optimization_id=self._generate_optimization_id(),
                optimization_type='strategy_bayesian',
                best_parameters=best_params,
                best_score=-result_gp.fun,
                optimization_history=optimization_history,
                start_time=datetime.now(),
                end_time=datetime.now(),
                total_iterations=len(result_gp.x_iters),
                convergence_status='bayesian_completed',
                metadata={
                    'parameter_space': parameter_space,
                    'performance_metric': performance_metric,
                    'optimization_method': 'bayesian',
                    'max_iterations': max_iterations,
                    'acquisition_function': 'EI',
                    'random_state': 42
                }
            )
            
            return result
            
        except ImportError:
            warnings.warn("skopt未安装，使用网格搜索替代")
            return self._grid_search_optimization(
                strategy_function, parameter_space, historical_data,
                performance_metric, max_iterations, **kwargs
            )
    
    def _generate_parameter_grid(self, 
                                parameter_space: Dict, 
                                max_points: int = 100) -> List[Dict]:
        """生成参数网格"""
        param_lists = {}
        
        for param_name, param_config in parameter_space.items():
            param_type = param_config.get('type', 'float')
            
            if param_type == 'float':
                # 对于浮点参数，生成指定数量的点
                low = param_config['min']
                high = param_config['max']
                n_points = min(param_config.get('n_points', 10), max_points // len(parameter_space))
                
                if 'log' in param_config and param_config['log']:
                    # 对数尺度
                    param_lists[param_name] = np.logspace(
                        np.log10(low), np.log10(high), n_points
                    )
                else:
                    # 线性尺度
                    param_lists[param_name] = np.linspace(low, high, n_points)
            
            elif param_type == 'int':
                # 对于整数参数，生成所有可能的值或抽样
                low = param_config['min']
                high = param_config['max']
                
                if high - low + 1 <= 10:
                    # 如果可能的值不多，生成所有值
                    param_lists[param_name] = list(range(low, high + 1))
                else:
                    # 否则抽样
                    n_points = min(10, max_points // len(parameter_space))
                    param_lists[param_name] = np.linspace(low, high, n_points).astype(int).tolist()
            
            elif param_type == 'categorical':
                # 对于分类参数，使用所有可能的值
                param_lists[param_name] = param_config['choices']
        
        # 生成参数组合网格
        param_names = list(param_lists.keys())
        param_values = list(param_lists.values())
        
        # 计算所有可能的组合数
        total_combinations = np.prod([len(vals) for vals in param_values])
        
        if total_combinations <= max_points:
            # 如果组合数不多，生成所有组合
            param_combinations = list(itertools.product(*param_values))
        else:
            # 否则随机抽样
            param_combinations = []
            for _ in range(max_points):
                combination = []
                for vals in param_values:
                    combination.append(np.random.choice(vals))
                param_combinations.append(tuple(combination))
        
        # 转换为字典列表
        param_dicts = []
        for combination in param_combinations:
            param_dict = {name: value for name, value in zip(param_names, combination)}
            param_dicts.append(param_dict)
        
        return param_dicts
    
    def _calculate_performance_score(self, 
                                   strategy_results: Dict, 
                                   metric: str) -> float:
        """计算性能分数"""
        if metric == 'sharpe_ratio':
            returns = strategy_results.get('returns', [])
            if len(returns) > 1 and np.std(returns) > 0:
                return np.mean(returns) / np.std(returns) * np.sqrt(252)
            else:
                return 0.0
        
        elif metric == 'total_return':
            returns = strategy_results.get('returns', [])
            if returns:
                return (1 + np.array(returns)).prod() - 1
            else:
                return 0.0
        
        elif metric == 'max_drawdown':
            returns = strategy_results.get('returns', [])
            if returns:
                cumulative = (1 + np.array(returns)).cumprod()
                running_max = np.maximum.accumulate(cumulative)
                drawdown = (cumulative - running_max) / running_max
                return abs(drawdown.min())
            else:
                return 0.0
        
        elif metric == 'win_rate':
            trades = strategy_results.get('trades', [])
            if trades:
                winning_trades = sum(1 for trade in trades if trade.get('pnl', 0) > 0)
                return winning_trades / len(trades)
            else:
                return 0.0
        
        elif metric == 'profit_factor':
            trades = strategy_results.get('trades', [])
            if trades:
                gross_profit = sum(trade.get('pnl', 0) for trade in trades if trade.get('pnl', 0) > 0)
                gross_loss = abs(sum(trade.get('pnl', 0) for trade in trades if trade.get('pnl', 0) < 0))
                
                if gross_loss > 0:
                    return gross_profit / gross_loss
                else:
                    return float('inf') if gross_profit > 0 else 0.0
            else:
                return 0.0
        
        else:
            # 默认使用夏普比率
            returns = strategy_results.get('returns', [])
            if len(returns) > 1 and np.std(returns) > 0:
                return np.mean(returns) / np.std(returns) * np.sqrt(252)
            else:
                return 0.0
    
    def _extract_performance_metrics(self, strategy_results: Dict) -> Dict:
        """提取性能指标"""
        metrics = {
            'total_return': self._calculate_performance_score(strategy_results, 'total_return'),
            'sharpe_ratio': self._calculate_performance_score(strategy_results, 'sharpe_ratio'),
            'max_drawdown': self._calculate_performance_score(strategy_results, 'max_drawdown'),
            'win_rate': self._calculate_performance_score(strategy_results, 'win_rate'),
            'profit_factor': self._calculate_performance_score(strategy_results, 'profit_factor')
        }
        
        # 添加其他指标
        trades = strategy_results.get('trades', [])
        if trades:
            metrics['total_trades'] = len(trades)
            metrics['avg_trade'] = np.mean([t.get('pnl', 0) for t in trades])
        
        returns = strategy_results.get('returns', [])
        if returns:
            metrics['volatility'] = np.std(returns) * np.sqrt(252)
            metrics['avg_daily_return'] = np.mean(returns)
        
        return metrics
    
    def _summarize_strategy_results(self, strategy_results: Dict) -> Dict:
        """总结策略结果"""
        summary = {
            'returns_summary': {},
            'trades_summary': {},
            'risk_metrics': {}
        }
        
        # 收益率总结
        returns = strategy_results.get('returns', [])
        if returns:
            summary['returns_summary'] = {
                'total_return': (1 + np.array(returns)).prod() - 1,
                'annual_return': ((1 + np.array(returns)).prod() ** (252/len(returns))) - 1,
                'sharpe_ratio': np.mean(returns) / np.std(returns) * np.sqrt(252) if np.std(returns) > 0 else 0,
                'volatility': np.std(returns) * np.sqrt(252),
                'max_drawdown': self._calculate_max_drawdown(returns),
                'positive_days': sum(1 for r in returns if r > 0) / len(returns)
            }
        
        # 交易总结
        trades = strategy_results.get('trades', [])
        if trades:
            pnls = [t.get('pnl', 0) for t in trades]
            holding_periods = [t.get('holding_period', 0) for t in trades]
            
            summary['trades_summary'] = {
                'total_trades': len(trades),
                'winning_trades': sum(1 for p in pnls if p > 0),
                'losing_trades': sum(1 for p in pnls if p < 0),
                'win_rate': sum(1 for p in pnls if p > 0) / len(pnls) if pnls else 0,
                'avg_win': np.mean([p for p in pnls if p > 0]) if any(p > 0 for p in pnls) else 0,
                'avg_loss': np.mean([abs(p) for p in pnls if p < 0]) if any(p < 0 for p in pnls) else 0,
                'profit_factor': abs(sum(p for p in pnls if p > 0) / sum(p for p in pnls if p < 0)) if sum(p for p in pnls if p < 0) != 0 else float('inf'),
                'avg_holding_period': np.mean(holding_periods) if holding_periods else 0
            }
        
        # 风险指标
        if returns:
            summary['risk_metrics'] = {
                'var_95': np.percentile(returns, 5) if len(returns) > 1 else 0,
                'cvar_95': np.mean([r for r in returns if r <= np.percentile(returns, 5)]) if len(returns) > 1 else 0,
                'sortino_ratio': self._calculate_sortino_ratio(returns),
                'calmar_ratio': self._calculate_calmar_ratio(returns)
            }
        
        return summary
    
    def _calculate_max_drawdown(self, returns: List[float]) -> float:
        """计算最大回撤"""
        if not returns:
            return 0.0
        
        cumulative = (1 + np.array(returns)).cumprod()
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        
        return abs(drawdown.min())
    
    def _calculate_sortino_ratio(self, returns: List[float], risk_free_rate: float = 0.02) -> float:
        """计算索提诺比率"""
        if not returns:
            return 0.0
        
        excess_returns = np.array(returns) - risk_free_rate / 252
        downside_returns = excess_returns[excess_returns < 0]
        
        if len(downside_returns) > 1 and np.std(downside_returns) > 0:
            return np.mean(excess_returns) / np.std(downside_returns) * np.sqrt(252)
        else:
            return 0.0
    
    def _calculate_calmar_ratio(self, returns: List[float]) -> float:
        """计算Calmar比率"""
        if not returns:
            return 0.0
        
        total_return = (1 + np.array(returns)).prod() - 1
        annual_return = (1 + total_return) ** (252 / len(returns)) - 1
        max_dd = self._calculate_max_drawdown(returns)
        
        if max_dd > 0:
            return annual_return / max_dd
        else:
            return float('inf') if annual_return > 0 else 0.0
    
    def _calculate_performance_metrics(self,
                                      strategy_function: Callable,
                                      parameters: Dict,
                                      historical_data: pd.DataFrame,
                                      **kwargs) -> Dict:
        """计算性能指标"""
        # 运行策略
        strategy_results = strategy_function(parameters, historical_data, **kwargs)
        
        # 提取性能指标
        metrics = self._extract_performance_metrics(strategy_results)
        
        # 添加策略特定指标
        metrics['strategy_specific'] = {
            'parameters': parameters,
            'data_period': {
                'start': historical_data.index.min().strftime('%Y-%m-%d'),
                'end': historical_data.index.max().strftime('%Y-%m-%d'),
                'days': len(historical_data)
            }
        }
        
        return metrics
    
    def analyze_parameter_sensitivity(self,
                                     strategy_function: Callable,
                                     base_parameters: Dict,
                                     historical_data: pd.DataFrame,
                                     parameter_to_analyze: str,
                                     value_range: List,
                                     **kwargs) -> Dict:
        """
        分析参数敏感性
        
        Args:
            strategy_function: 策略函数
            base_parameters: 基础参数
            historical_data: 历史数据
            parameter_to_analyze: 要分析的参数
            value_range: 参数值范围
            
        Returns:
            敏感性分析结果
        """
        sensitivity_results = []
        
        for value in value_range:
            # 复制基础参数并修改要分析的参数
            test_parameters = base_parameters.copy()
            test_parameters[parameter_to_analyze] = value
            
            # 运行策略
            strategy_results = strategy_function(test_parameters, historical_data, **kwargs)
            
            # 计算性能指标
            sharpe_ratio = self._calculate_performance_score(strategy_results, 'sharpe_ratio')
            total_return = self._calculate_performance_score(strategy_results, 'total_return')
            max_drawdown = self._calculate_performance_score(strategy_results, 'max_drawdown')
            
            # 记录结果
            sensitivity_results.append({
                'parameter_value': value,
                'sharpe_ratio': sharpe_ratio,
                'total_return': total_return,
                'max_drawdown': max_drawdown,
                'strategy_results': self._summarize_strategy_results(strategy_results)
            })
        
        # 分析敏感性
        sharpe_values = [r['sharpe_ratio'] for r in sensitivity_results]
        return_values = [r['total_return'] for r in sensitivity_results]
        drawdown_values = [r['max_drawdown'] for r in sensitivity_results]
        
        analysis = {
            'parameter_name': parameter_to_analyze,
            'value_range': value_range,
            'sensitivity_results': sensitivity_results,
            'sensitivity_analysis': {
                'sharpe_correlation': np.corrcoef(value_range, sharpe_values)[0, 1] if len(value_range) > 1 else 0,
                'return_correlation': np.corrcoef(value_range, return_values)[0, 1] if len(value_range) > 1 else 0,
                'drawdown_correlation': np.corrcoef(value_range, drawdown_values)[0, 1] if len(value_range) > 1 else 0,
                'optimal_sharpe_value': value_range[np.argmax(sharpe_values)] if sharpe_values else None,
                'optimal_return_value': value_range[np.argmax(return_values)] if return_values else None,
                'min_drawdown_value': value_range[np.argmin(drawdown_values)] if drawdown_values else None
            }
        }
        
        return analysis
    
    def create_strategy_report(self, 
                              optimization_result: OptimizationResult,
                              strategy_function: Callable,
                              historical_data: pd.DataFrame,
                              **kwargs) -> Dict:
        """创建策略报告"""
        # 获取最佳参数
        best_params = optimization_result.best_parameters
        
        # 运行策略
        strategy_results = strategy_function(best_params, historical_data, **kwargs)
        
        # 提取性能指标
        performance_metrics = self._extract_performance_metrics(strategy_results)
        strategy_summary = self._summarize_strategy_results(strategy_results)
        
        # 创建报告
        report = {
            'optimization_summary': {
                'best_score': optimization_result.best_score,
                'total_iterations': optimization_result.total_iterations,
                'convergence_status': optimization_result.convergence_status,
                'optimization_duration': (optimization_result.end_time - optimization_result.start_time).total_seconds()
            },
            'best_parameters': best_params,
            'performance_metrics': performance_metrics,
            'strategy_summary': strategy_summary,
            'optimization_history_summary': {
                'score_progression': [h['score'] for h in optimization_result.optimization_history],
                'best_score_progression': [h['best_score'] for h in optimization_result.optimization_history],
                'parameter_evolution': self._analyze_parameter_evolution(optimization_result.optimization_history)
            },
            'recommendations': self._generate_strategy_recommendations(performance_metrics, strategy_summary)
        }
        
        return report
    
    def _analyze_parameter_evolution(self, optimization_history: List[Dict]) -> Dict:
        """分析参数演化"""
        if not optimization_history:
            return {}
        
        # 提取所有参数名
        first_params = optimization_history[0]['parameters']
        param_names = list(first_params.keys())
        
        evolution = {}
        for param_name in param_names:
            values = [h['parameters'][param_name] for h in optimization_history]
            
            evolution[param_name] = {
                'values': values,
                'mean': np.mean(values) if values else 0,
                'std': np.std(values) if len(values) > 1 else 0,
                'min': np.min(values) if values else 0,
                'max': np.max(values) if values else 0,
                'final_value': values[-1] if values else 0
            }
        
        return evolution
    
    def _generate_strategy_recommendations(self,
                                         performance_metrics: Dict,
                                         strategy_summary: Dict) -> List[Dict]:
        """生成策略建议"""
        recommendations = []
        
        # 检查夏普比率
        sharpe_ratio = performance_metrics.get('sharpe_ratio', 0)
        if sharpe_ratio < 0.5:
            recommendations.append({
                'type': 'risk_adjustment',
                'priority': 'high',
                'description': f'夏普比率较低 ({sharpe_ratio:.2f})，建议调整风险参数',
                'suggestion': '考虑降低仓位或增加止损'
            })
        
        # 检查最大回撤
        max_drawdown = performance_metrics.get('max_drawdown', 0)
        if max_drawdown > 0.2:
            recommendations.append({
                'type': 'risk_management',
                'priority': 'high',
                'description': f'最大回撤较大 ({max_drawdown:.1%})，风险较高',
                'suggestion': '增加止损比例或减少杠杆'
            })
        
        # 检查胜率
        win_rate = performance_metrics.get('win_rate', 0)
        if win_rate < 0.4:
            recommendations.append({
                'type': 'strategy_improvement',
                'priority': 'medium',
                'description': f'胜率较低 ({win_rate:.1%})',
                'suggestion': '优化入场信号或过滤条件'
            })
        
        # 检查交易频率
        trades_summary = strategy_summary.get('trades_summary', {})
        total_trades = trades_summary.get('total_trades', 0)
        
        if total_trades < 10:
            recommendations.append({
                'type': 'strategy_activation',
                'priority': 'medium',
                'description': f'交易次数较少 ({total_trades}次)',
                'suggestion': '放宽交易条件或扩大标的范围'
            })
        elif total_trades > 1000:
            recommendations.append({
                'type': 'cost_optimization',
                'priority': 'medium',
                'description': f'交易次数较多 ({total_trades}次)，交易成本可能较高',
                'suggestion': '增加过滤条件或合并交易信号'
            })
        
        # 按优先级排序
        priority_order = {'high': 1, 'medium': 2, 'low': 3}
        recommendations.sort(key=lambda x: priority_order.get(x['priority'], 4))
        
        return recommendations
