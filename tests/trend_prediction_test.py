"""
走势预测模块使用示例
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import yaml

# 导入模块
from ..src.trend_prediction.forecasters.daily_forecaster import DailyForecaster

def main():
    # 加载配置
    with open('config/prediction_config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # 初始化预测器
    forecaster = DailyForecaster(config)
    forecaster.initialize(predictor_type='ensemble')
    
    # 示例数据（实际应从数据库或API获取）
    # 假设我们有以下数据
    stock_data = {
        '600519': pd.DataFrame({
            'date': pd.date_range('2024-01-01', '2024-03-01'),
            'open': np.random.randn(61) * 10 + 1800,
            'high': np.random.randn(61) * 12 + 1820,
            'low': np.random.randn(61) * 12 + 1780,
            'close': np.random.randn(61) * 10 + 1800,
            'volume': np.random.randn(61) * 1000000 + 5000000
        }).set_index('date'),
        
        '300750': pd.DataFrame({
            'date': pd.date_range('2024-01-01', '2024-03-01'),
            'open': np.random.randn(61) * 5 + 200,
            'high': np.random.randn(61) * 6 + 205,
            'low': np.random.randn(61) * 6 + 195,
            'close': np.random.randn(61) * 5 + 200,
            'volume': np.random.randn(61) * 500000 + 2000000
        }).set_index('date')
    }
    
    # 市场数据（示例）
    market_data = pd.DataFrame({
        'date': pd.date_range('2024-01-01', '2024-03-01'),
        'close': np.random.randn(61) * 50 + 3500
    }).set_index('date')
    
    # 训练预测器
    print("开始训练预测器...")
    training_result = forecaster.train_predictor(
        stock_data=stock_data,
        market_data=market_data,
        sector_data=None,
        validation_split=0.2
    )
    
    print(f"训练完成，验证集R2: {training_result['evaluation'].get('r2', 0):.4f}")
    
    # 预测
    print("\n开始预测...")
    forecast_results = forecaster.forecast_multiple_stocks(
        stocks_data=stock_data,
        market_data=market_data,
        forecast_days=5,
        top_n=10
    )
    
    # 生成报告
    report_df = forecaster.generate_forecast_report(forecast_results)
    print(f"\n预测报告:")
    print(report_df[['stock_code', 'direction', 'confidence', 'day_1_pred']].head())
    
    # 分析预测结果
    from src.trend_prediction.forecast_analyzer import ForecastAnalyzer
    
    analyzer = ForecastAnalyzer()
    summary = analyzer.generate_summary_report(forecast_results)
    
    print(f"\n预测总结:")
    print(f"预测股票数量: {summary['total_stocks']}")
    print(f"平均置信度: {summary['prediction_summary'].get('avg_confidence', 0):.2%}")
    print(f"看涨比例: {summary['prediction_summary'].get('bullish_ratio', 0):.2%}")
    
    print(f"\n投资建议:")
    for rec in summary['recommendations']:
        print(f"- {rec}")
    
    # 保存结果
    forecaster.save_forecast_results(
        forecast_results,
        report_df,
        'results/predictions/forecast_results.pkl'
    )

if __name__ == "__main__":
    main()