"""
评估模块使用示例
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.evaluation import (
    Backtester, PerformanceAnalyzer, PredictionEvaluator, 
    ErrorAnalyzer, AttributionAnalyzer
)

def example_backtesting():
    """回测示例"""
    print("=== 回测引擎示例 ===")
    
    # 初始化配置
    config = {
        'initial_capital': 1000000,
        'commission_rate': 0.0003,
        'slippage_rate': 0.0001,
        'max_positions': 10,
        'position_size': 0.1,
        'stop_loss_pct': 0.08,
        'take_profit_pct': 0.15
    }
    
    # 创建回测引擎
    backtester = Backtester(config)
    
    # 生成模拟数据
    np.random.seed(42)
    n_days = 252  # 1年数据
    dates = pd.date_range(start='2023-01-01', periods=n_days, freq='B')
    
    # 模拟10只股票
    n_stocks = 10
    stock_symbols = [f'STOCK{i:03d}' for i in range(1, n_stocks + 1)]
    
    # 生成价格数据
    price_data = {}
    for symbol in stock_symbols:
        # 随机生成价格序列
        base_price = np.random.uniform(10, 100)
        returns = np.random.normal(0.0005, 0.02, n_days)
        prices = base_price * (1 + returns).cumprod()
        
        df = pd.DataFrame({
            'open': prices * 0.99,
            'high': prices * 1.01,
            'low': prices * 0.98,
            'close': prices,
            'volume': np.random.randint(100000, 1000000, n_days)
        }, index=dates)
        
        price_data[symbol] = df
    
    # 生成交易信号
    signals = []
    for i, date in enumerate(dates[1:], 1):  # 从第二天开始
        # 随机选择1-3只股票
        n_signals = np.random.randint(1, 4)
        selected_stocks = np.random.choice(stock_symbols, n_signals, replace=False)
        
        for symbol in selected_stocks:
            signal_score = np.random.uniform(0.6, 1.0)  # 信号强度
            signals.append({
                'date': date.strftime('%Y-%m-%d'),
                'symbol': symbol,
                'signal_score': signal_score,
                'direction': 'long'
            })
    
    signals_df = pd.DataFrame(signals)
    
    # 运行回测
    start_date = dates[0]
    end_date = dates[-1]
    
    print(f"开始回测: {start_date.date()} 到 {end_date.date()}")
    print(f"股票数量: {len(stock_symbols)}")
    print(f"信号数量: {len(signals_df)}")
    
    result = backtester.run_backtest(signals_df, price_data, start_date, end_date)
    
    # 打印结果
    print("\n回测结果:")
    print(f"初始资金: {result.initial_capital:,.2f}")
    print(f"最终资金: {result.final_capital:,.2f}")
    print(f"总收益率: {result.total_return:.2%}")
    print(f"夏普比率: {result.sharpe_ratio:.2f}")
    print(f"最大回撤: {result.max_drawdown:.2%}")
    print(f"胜率: {result.win_rate:.2%}")
    print(f"总交易次数: {result.total_trades}")
    print(f"盈利因子: {result.profit_factor:.2f}")
    
    return result

def example_performance_analysis():
    """性能分析示例"""
    print("\n=== 性能分析示例 ===")
    
    # 初始化配置
    config = {
        'returns_analysis': {
            'risk_free_rate': 0.02
        }
    }
    
    # 创建性能分析器
    analyzer = PerformanceAnalyzer(config)
    
    # 生成模拟收益率数据
    np.random.seed(42)
    n_days = 252
    dates = pd.date_range(start='2023-01-01', periods=n_days, freq='B')
    
    # 策略收益率
    strategy_returns = pd.Series(
        np.random.normal(0.0008, 0.015, n_days),
        index=dates
    )
    
    # 基准收益率
    benchmark_returns = pd.Series(
        np.random.normal(0.0004, 0.012, n_days),
        index=dates
    )
    
    # 分析收益率
    print("收益率分析:")
    metrics = analyzer.analyze_returns(strategy_returns, benchmark_returns)
    
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            if 'ratio' in key or 'return' in key or 'drawdown' in key:
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")
    
    # 生成模拟交易数据
    trades = []
    for i in range(100):
        pnl = np.random.normal(1000, 500)
        trades.append({
            'pnl': pnl,
            'pnl_pct': pnl / 10000,
            'holding_days': np.random.randint(1, 21),
            'entry_time': datetime(2023, 1, 1) + timedelta(days=np.random.randint(0, 200)),
            'exit_time': datetime(2023, 1, 1) + timedelta(days=np.random.randint(1, 201))
        })
    
    # 分析交易
    print("\n交易分析:")
    trade_metrics = analyzer.analyze_trades(trades)
    
    for key, value in trade_metrics.items():
        if isinstance(value, (int, float)):
            if 'rate' in key or 'factor' in key:
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")
    
    # 生成报告
    print("\n生成综合报告...")
    report = analyzer.generate_report(strategy_returns, trades, benchmark_returns)
    
    print(f"报告时间: {report['timestamp']}")
    print(f"总结: {report['summary']}")
    
    # 绘制图表
    print("\n绘制性能图表...")
    analyzer.plot_performance(strategy_returns, benchmark_returns)
    
    return metrics, trade_metrics

def example_prediction_evaluation():
    """预测评估示例"""
    print("\n=== 预测评估示例 ===")
    
    # 初始化配置
    config = {}
    
    # 创建预测评估器
    evaluator = PredictionEvaluator(config)
    
    # 生成模拟数据
    np.random.seed(42)
    n_samples = 1000
    
    # 分类问题示例
    print("1. 分类评估:")
    y_true_clf = np.random.choice([0, 1], size=n_samples, p=[0.3, 0.7])
    y_pred_clf = np.random.choice([0, 1], size=n_samples, p=[0.25, 0.75])
    y_prob_clf = np.random.rand(n_samples)
    
    clf_metrics = evaluator.evaluate_classification(y_true_clf, y_pred_clf, y_prob_clf)
    print(f"  准确率: {clf_metrics.get('accuracy', 0):.4f}")
    print(f"  F1分数: {clf_metrics.get('f1_score', 0):.4f}")
    
    # 回归问题示例
    print("\n2. 回归评估:")
    y_true_reg = np.random.normal(0, 1, n_samples)
    y_pred_reg = y_true_reg + np.random.normal(0, 0.3, n_samples)
    
    reg_metrics = evaluator.evaluate_regression(y_true_reg, y_pred_reg)
    print(f"  MAE: {reg_metrics.get('mae', 0):.4f}")
    print(f"  R²: {reg_metrics.get('r2', 0):.4f}")
    print(f"  方向准确率: {reg_metrics.get('direction_accuracy', 0):.4f}")
    
    # 时间序列预测示例
    print("\n3. 时间序列评估:")
    dates = pd.date_range(start='2023-01-01', periods=n_samples, freq='D')
    y_true_ts = pd.Series(
        np.sin(np.linspace(0, 4*np.pi, n_samples)) + np.random.normal(0, 0.1, n_samples),
        index=dates
    )
    y_pred_ts = pd.Series(
        np.sin(np.linspace(0, 4*np.pi, n_samples)) + np.random.normal(0, 0.15, n_samples),
        index=dates
    )
    
    ts_metrics = evaluator.evaluate_time_series_prediction(y_true_ts, y_pred_ts)
    print(f"  MASE: {ts_metrics.get('mase', 0):.4f}")
    print(f"  SMAPE: {ts_metrics.get('smape', 0):.4f}")
    
    # 概率校准评估
    print("\n4. 概率校准评估:")
    y_true_cal = np.random.choice([0, 1], size=n_samples, p=[0.3, 0.7])
    y_prob_cal = np.clip(y_true_cal + np.random.normal(0, 0.2, n_samples), 0, 1)
    
    cal_metrics = evaluator.evaluate_probability_calibration(y_true_cal, y_prob_cal)
    print(f"  期望校准误差: {cal_metrics.get('expected_calibration_error', 0):.4f}")
    print(f"  Brier分数: {cal_metrics.get('brier_score', 0):.4f}")
    
    # 排名评估
    print("\n5. 排名评估:")
    true_ranks = np.arange(100)
    pred_ranks = np.random.permutation(100)
    
    rank_metrics = evaluator.evaluate_ranking(true_ranks, pred_ranks)
    print(f"  Top-1准确率: {rank_metrics.get('top_k_accuracy', {}).get('top_1_accuracy', 0):.4f}")
    print(f"  Spearman相关系数: {rank_metrics.get('spearman_correlation', 0):.4f}")
    
    # 模型比较
    print("\n6. 模型比较:")
    models_predictions = [
        {
            'model_name': 'Model_A',
            'metrics': {'accuracy': 0.85, 'precision': 0.83, 'recall': 0.82}
        },
        {
            'model_name': 'Model_B',
            'metrics': {'accuracy': 0.82, 'precision': 0.80, 'recall': 0.81}
        },
        {
            'model_name': 'Model_C',
            'metrics': {'accuracy': 0.88, 'precision': 0.86, 'recall': 0.87}
        }
    ]
    
    comparison_df = evaluator.compare_models(
        models_predictions,
        ['accuracy', 'precision', 'recall']
    )
    
    print("\n模型比较结果:")
    print(comparison_df.to_string())
    
    return clf_metrics, reg_metrics, ts_metrics

def example_error_analysis():
    """错误分析示例"""
    print("\n=== 错误分析示例 ===")
    
    # 初始化配置
    config = {
        'error_analysis': {
            'error_severity': {
                'small_error_percentile': 25,
                'large_error_percentile': 75
            }
        }
    }
    
    # 创建错误分析器
    analyzer = ErrorAnalyzer(config)
    
    # 生成模拟数据
    np.random.seed(42)
    n_samples = 1000
    
    # 真实值和预测值
    y_true = np.random.normal(0, 1, n_samples)
    y_pred = y_true + np.random.normal(0, 0.5, n_samples)
    
    # 特征数据
    features = pd.DataFrame({
        'feature1': np.random.normal(0, 1, n_samples),
        'feature2': np.random.normal(0, 1, n_samples),
        'feature3': np.random.choice(['A', 'B', 'C'], n_samples),
        'feature4': np.random.exponential(1, n_samples),
        'y_pred': y_pred
    })
    
    # 分析错误
    print("进行错误分析...")
    error_results = analyzer.analyze_errors(y_true, y_pred, features)
    
    # 打印错误统计
    error_stats = error_results.get('error_statistics', {})
    print("\n错误统计:")
    for key, value in error_stats.items():
        print(f"  {key}: {value:.6f}")
    
    # 分析错误类型
    error_types = error_results.get('error_types', {})
    print("\n错误类型分布:")
    print(f"  小错误: {error_types.get('small_errors', 0)} ({error_types.get('small_error_rate', 0):.1%})")
    print(f"  中错误: {error_types.get('medium_errors', 0)} ({error_types.get('medium_error_rate', 0):.1%})")
    print(f"  大错误: {error_types.get('large_errors', 0)} ({error_types.get('large_error_rate', 0):.1%})")
    
    # 识别根本原因
    feature_importance = {'feature1': 0.3, 'feature2': 0.25, 'feature3': 0.2, 'feature4': 0.15}
    root_causes = analyzer.identify_root_causes(error_results, feature_importance)
    
    print("\n识别到的根本原因:")
    for cause in root_causes[:3]:  # 只显示前3个
        print(f"  {cause['type']}: {cause['description']}")
        print(f"    建议: {cause['suggested_fix']}")
    
    # 生成错误报告
    print("\n生成错误报告...")
    error_report = analyzer.generate_error_report(error_results, root_causes)
    
    print(f"错误严重性评估: {error_report.get('severity_assessment', 'unknown')}")
    print(f"关键发现: {len(error_report.get('key_findings', []))}个")
    print(f"建议数量: {len(error_report.get('recommendations', []))}个")
    
    # 绘制错误分析图表
    print("\n绘制错误分析图表...")
    analyzer.plot_error_analysis(error_results)
    
    return error_results, root_causes

def example_attribution_analysis():
    """归因分析示例"""
    print("\n=== 归因分析示例 ===")
    
    # 初始化配置
    config = {
        'attribution_analysis': {
            'performance_attribution': {
                'factor_model': 'linear'
            },
            'prediction_attribution': {
                'method': 'shap'
            }
        }
    }
    
    # 创建归因分析器
    analyzer = AttributionAnalyzer(config)
    
    # 生成模拟数据
    np.random.seed(42)
    n_days = 252
    
    dates = pd.date_range(start='2023-01-01', periods=n_days, freq='B')
    
    # 策略收益率
    strategy_returns = pd.Series(
        np.random.normal(0.0008, 0.015, n_days),
        index=dates
    )
    
    # 因子收益率
    factor_names = ['market', 'size', 'value', 'momentum', 'quality']
    factor_returns = pd.DataFrame(
        np.random.normal(0.0002, 0.01, (n_days, len(factor_names))),
        index=dates,
        columns=factor_names
    )
    
    # 基准收益率
    benchmark_returns = pd.Series(
        np.random.normal(0.0004, 0.012, n_days),
        index=dates
    )
    
    # 绩效归因
    print("1. 绩效归因分析:")
    perf_attribution = analyzer.analyze_performance_attribution(
        strategy_returns, factor_returns, benchmark_returns
    )
    
    perf_summary = perf_attribution.get('summary', {})
    print(f"  主要驱动因素: {len(perf_summary.get('main_drivers', []))}个")
    print(f"  优势: {len(perf_summary.get('strengths', []))}个")
    print(f"  劣势: {len(perf_summary.get('weaknesses', []))}个")
    
    # 预测归因（模拟）
    print("\n2. 预测归因分析:")
    # 注意：这里需要实际的模型和特征数据
    # 由于是示例，我们只演示接口
    
    # 风险归因
    print("\n3. 风险归因分析:")
    risk_attribution = analyzer.analyze_risk_attribution(
        strategy_returns, factor_returns
    )
    
    risk_decomp = risk_attribution.get('risk_decomposition', {})
    if 'total_volatility' in risk_decomp:
        print(f"  总波动率: {risk_decomp['total_volatility']:.2%}")
        print(f"  系统性风险占比: {risk_decomp['systematic_risk_pct']:.1f}%")
    
    stress_test = risk_attribution.get('stress_test', {})
    if 'value_at_risk' in stress_test:
        print(f"  95% VaR: {stress_test['value_at_risk']:.2%}")
    
    # 生成综合报告
    print("\n4. 生成综合归因报告:")
    # 由于预测归因需要实际模型，这里传入空字典
    prediction_attribution = {}
    
    attribution_report = analyzer.generate_attribution_report(
        perf_attribution, prediction_attribution, risk_attribution
    )
    
    exec_summary = attribution_report.get('executive_summary', {})
    print(f"  绩效驱动因素: {len(exec_summary.get('performance_drivers', []))}个")
    print(f"  关键风险: {len(exec_summary.get('key_risks', []))}个")
    
    # 绘制归因分析图表
    print("\n5. 绘制归因分析图表...")
    attribution_results = {
        'performance': perf_attribution,
        'prediction': prediction_attribution,
        'risk': risk_attribution
    }
    analyzer.plot_attribution_analysis(attribution_results)
    
    return perf_attribution, risk_attribution

def main():
    """主函数"""
    print("开始运行评估模块示例...")
    
    try:
        # 1. 回测示例
        backtest_result = example_backtesting()
        
        # 2. 性能分析示例
        perf_metrics, trade_metrics = example_performance_analysis()
        
        # 3. 预测评估示例
        clf_metrics, reg_metrics, ts_metrics = example_prediction_evaluation()
        
        # 4. 错误分析示例
        error_results, root_causes = example_error_analysis()
        
        # 5. 归因分析示例
        perf_attribution, risk_attribution = example_attribution_analysis()
        
        print("\n=== 所有示例完成 ===")
        
        return {
            'backtest_result': backtest_result,
            'performance_metrics': perf_metrics,
            'prediction_metrics': {
                'classification': clf_metrics,
                'regression': reg_metrics,
                'time_series': ts_metrics
            },
            'error_results': error_results,
            'attribution_results': {
                'performance': perf_attribution,
                'risk': risk_attribution
            }
        }
        
    except Exception as e:
        print(f"运行示例时出错: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    results = main()
