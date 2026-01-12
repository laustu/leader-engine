import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
from scipy import stats

class PerformanceAnalyzer:
    """性能分析器"""
    
    def __init__(self, config: Dict):
        """
        初始化性能分析器
        
        Args:
            config: 配置字典
        """
        self.config = config
        self._setup_plot_style()
    
    def _setup_plot_style(self):
        """设置绘图样式"""
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
    
    def analyze_returns(self, returns: pd.Series, 
                       benchmark_returns: Optional[pd.Series] = None) -> Dict:
        """
        分析收益率
        
        Args:
            returns: 策略收益率序列
            benchmark_returns: 基准收益率序列（可选）
            
        Returns:
            性能指标字典
        """
        if returns.empty:
            return {}
        
        # 基础统计
        total_return = (1 + returns).prod() - 1
        annual_return = (1 + total_return) ** (252 / len(returns)) - 1
        
        # 风险调整指标
        sharpe_ratio = self._calculate_sharpe_ratio(returns)
        sortino_ratio = self._calculate_sortino_ratio(returns)
        calmar_ratio = self._calculate_calmar_ratio(returns)
        
        # 最大回撤
        max_dd, dd_duration = self._calculate_max_drawdown(returns)
        
        # 偏度和峰度
        skewness = returns.skew()
        kurtosis = returns.kurtosis()
        
        # VaR和CVaR
        var_95 = self._calculate_var(returns, 0.95)
        cvar_95 = self._calculate_cvar(returns, 0.95)
        
        metrics = {
            'total_return': total_return,
            'annual_return': annual_return,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'calmar_ratio': calmar_ratio,
            'max_drawdown': max_dd,
            'max_drawdown_duration': dd_duration,
            'volatility': returns.std() * np.sqrt(252),
            'skewness': skewness,
            'kurtosis': kurtosis,
            'var_95': var_95,
            'cvar_95': cvar_95,
            'win_rate': (returns > 0).sum() / len(returns) if len(returns) > 0 else 0,
            'profit_factor': self._calculate_profit_factor(returns)
        }
        
        # 如果有基准，计算相对指标
        if benchmark_returns is not None and not benchmark_returns.empty:
            relative_metrics = self._calculate_relative_metrics(returns, benchmark_returns)
            metrics.update(relative_metrics)
        
        return metrics
    
    def _calculate_sharpe_ratio(self, returns: pd.Series, risk_free_rate: float = 0.02) -> float:
        """计算夏普比率"""
        if len(returns) < 2:
            return 0.0
        
        excess_returns = returns - risk_free_rate / 252
        if excess_returns.std() > 0:
            return np.sqrt(252) * excess_returns.mean() / excess_returns.std()
        return 0.0
    
    def _calculate_sortino_ratio(self, returns: pd.Series, risk_free_rate: float = 0.02) -> float:
        """计算索提诺比率"""
        if len(returns) < 2:
            return 0.0
        
        excess_returns = returns - risk_free_rate / 252
        downside_returns = excess_returns[excess_returns < 0]
        
        if len(downside_returns) > 1 and downside_returns.std() > 0:
            return np.sqrt(252) * excess_returns.mean() / downside_returns.std()
        return 0.0
    
    def _calculate_calmar_ratio(self, returns: pd.Series) -> float:
        """计算Calmar比率"""
        if len(returns) < 2:
            return 0.0
        
        annual_return = (1 + returns).prod() ** (252 / len(returns)) - 1
        max_dd, _ = self._calculate_max_drawdown(returns)
        
        if max_dd < 0:
            return annual_return / abs(max_dd)
        return 0.0 if annual_return == 0 else float('inf')
    
    def _calculate_max_drawdown(self, returns: pd.Series) -> Tuple[float, int]:
        """计算最大回撤和持续时间"""
        if returns.empty:
            return 0.0, 0
        
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        
        max_dd = drawdown.min()
        
        # 计算最大回撤持续时间
        max_dd_duration = 0
        current_duration = 0
        
        for dd in drawdown:
            if dd < -0.001:  # 回撤超过0.1%
                current_duration += 1
                max_dd_duration = max(max_dd_duration, current_duration)
            else:
                current_duration = 0
        
        return max_dd, max_dd_duration
    
    def _calculate_var(self, returns: pd.Series, confidence: float = 0.95) -> float:
        """计算在险价值"""
        if len(returns) < 10:
            return 0.0
        
        return np.percentile(returns, (1 - confidence) * 100)
    
    def _calculate_cvar(self, returns: pd.Series, confidence: float = 0.95) -> float:
        """计算条件在险价值"""
        if len(returns) < 10:
            return 0.0
        
        var = self._calculate_var(returns, confidence)
        cvar = returns[returns <= var].mean()
        
        return cvar if not np.isnan(cvar) else var
    
    def _calculate_profit_factor(self, returns: pd.Series) -> float:
        """计算盈利因子"""
        if len(returns) == 0:
            return 0.0
        
        gross_profit = returns[returns > 0].sum()
        gross_loss = abs(returns[returns < 0].sum())
        
        if gross_loss > 0:
            return gross_profit / gross_loss
        return float('inf') if gross_profit > 0 else 0.0
    
    def _calculate_relative_metrics(self, returns: pd.Series, 
                                  benchmark_returns: pd.Series) -> Dict:
        """计算相对基准的指标"""
        # 对齐数据
        aligned_data = pd.concat([returns, benchmark_returns], axis=1, join='inner')
        if aligned_data.empty:
            return {}
        
        strategy_returns = aligned_data.iloc[:, 0]
        bench_returns = aligned_data.iloc[:, 1]
        
        # 计算Alpha和Beta
        if len(strategy_returns) > 1:
            cov_matrix = np.cov(strategy_returns, bench_returns)
            beta = cov_matrix[0, 1] / cov_matrix[1, 1]
            alpha = strategy_returns.mean() - beta * bench_returns.mean()
        else:
            beta = 1.0
            alpha = 0.0
        
        # 计算信息比率
        tracking_error = (strategy_returns - bench_returns).std()
        information_ratio = 0.0
        if tracking_error > 0:
            information_ratio = (strategy_returns.mean() - bench_returns.mean()) / tracking_error * np.sqrt(252)
        
        # 计算相对最大回撤
        strategy_cum = (1 + strategy_returns).cumprod()
        bench_cum = (1 + bench_returns).cumprod()
        relative_cum = strategy_cum / bench_cum
        relative_dd = (relative_cum - relative_cum.expanding().max()) / relative_cum.expanding().max()
        relative_max_dd = relative_dd.min()
        
        # 计算超额收益
        excess_returns = strategy_returns - bench_returns
        excess_sharpe = self._calculate_sharpe_ratio(excess_returns)
        
        return {
            'alpha': alpha,
            'beta': beta,
            'information_ratio': information_ratio,
            'tracking_error': tracking_error * np.sqrt(252),
            'relative_max_drawdown': relative_max_dd,
            'excess_sharpe': excess_sharpe,
            'excess_return': excess_returns.mean() * 252
        }
    
    def analyze_trades(self, trades: List) -> Dict:
        """
        分析交易记录
        
        Args:
            trades: 交易记录列表
            
        Returns:
            交易分析指标
        """
        if not trades:
            return {}
        
        trades_df = pd.DataFrame([{
            'pnl': t.pnl,
            'pnl_pct': t.pnl_pct,
            'holding_days': t.holding_days,
            'entry_time': t.entry_time,
            'exit_time': t.exit_time
        } for t in trades])
        
        if trades_df.empty:
            return {}
        
        # 基础统计
        total_trades = len(trades_df)
        winning_trades = (trades_df['pnl'] > 0).sum()
        losing_trades = total_trades - winning_trades
        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        
        # 盈亏统计
        avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if winning_trades > 0 else 0
        avg_loss = trades_df[trades_df['pnl'] < 0]['pnl'].mean() if losing_trades > 0 else 0
        avg_trade = trades_df['pnl'].mean()
        
        # 风险回报比
        risk_reward_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')
        
        # 最大单笔盈亏
        max_win = trades_df['pnl'].max()
        max_loss = trades_df['pnl'].min()
        
        # 持仓时间统计
        avg_holding_days = trades_df['holding_days'].mean()
        median_holding_days = trades_df['holding_days'].median()
        
        # 连续盈亏
        consecutive_wins, consecutive_losses = self._calculate_consecutive_trades(trades_df)
        
        # 月度表现
        monthly_performance = self._calculate_monthly_performance(trades_df)
        
        return {
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'avg_trade': avg_trade,
            'risk_reward_ratio': risk_reward_ratio,
            'max_win': max_win,
            'max_loss': max_loss,
            'profit_factor': self._calculate_trades_profit_factor(trades_df),
            'expectancy': self._calculate_expectancy(trades_df),
            'avg_holding_days': avg_holding_days,
            'median_holding_days': median_holding_days,
            'max_consecutive_wins': consecutive_wins,
            'max_consecutive_losses': consecutive_losses,
            'monthly_performance': monthly_performance
        }
    
    def _calculate_consecutive_trades(self, trades_df: pd.DataFrame) -> Tuple[int, int]:
        """计算连续盈亏"""
        if trades_df.empty:
            return 0, 0
        
        max_wins = 0
        max_losses = 0
        current_wins = 0
        current_losses = 0
        
        for pnl in trades_df['pnl']:
            if pnl > 0:
                current_wins += 1
                current_losses = 0
                max_wins = max(max_wins, current_wins)
            else:
                current_losses += 1
                current_wins = 0
                max_losses = max(max_losses, current_losses)
        
        return max_wins, max_losses
    
    def _calculate_trades_profit_factor(self, trades_df: pd.DataFrame) -> float:
        """计算交易盈利因子"""
        if trades_df.empty:
            return 0.0
        
        gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
        gross_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum())
        
        if gross_loss > 0:
            return gross_profit / gross_loss
        return float('inf') if gross_profit > 0 else 0.0
    
    def _calculate_expectancy(self, trades_df: pd.DataFrame) -> float:
        """计算期望值"""
        if trades_df.empty:
            return 0.0
        
        win_rate = (trades_df['pnl'] > 0).sum() / len(trades_df)
        avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if win_rate > 0 else 0
        avg_loss = trades_df[trades_df['pnl'] < 0]['pnl'].mean() if win_rate < 1 else 0
        
        return win_rate * avg_win - (1 - win_rate) * abs(avg_loss)
    
    def _calculate_monthly_performance(self, trades_df: pd.DataFrame) -> Dict:
        """计算月度表现"""
        if trades_df.empty:
            return {}
        
        trades_df['month'] = pd.to_datetime(trades_df['entry_time']).dt.to_period('M')
        monthly_pnl = trades_df.groupby('month')['pnl'].sum()
        
        return {
            'best_month': monthly_pnl.max(),
            'worst_month': monthly_pnl.min(),
            'avg_monthly_pnl': monthly_pnl.mean(),
            'positive_months': (monthly_pnl > 0).sum() / len(monthly_pnl) if len(monthly_pnl) > 0 else 0
        }
    
    def plot_performance(self, returns: pd.Series, 
                        benchmark_returns: Optional[pd.Series] = None,
                        save_path: Optional[str] = None):
        """
        绘制性能图表
        
        Args:
            returns: 策略收益率
            benchmark_returns: 基准收益率（可选）
            save_path: 保存路径（可选）
        """
        if returns.empty:
            print("没有收益率数据可绘制")
            return
        
        fig, axes = plt.subplots(3, 2, figsize=(15, 12))
        fig.suptitle('策略性能分析', fontsize=16)
        
        # 1. 累计收益率曲线
        ax1 = axes[0, 0]
        cumulative_returns = (1 + returns).cumprod()
        ax1.plot(cumulative_returns.index, cumulative_returns, label='策略', linewidth=2)
        
        if benchmark_returns is not None and not benchmark_returns.empty:
            bench_cumulative = (1 + benchmark_returns).cumprod()
            ax1.plot(bench_cumulative.index, bench_cumulative, label='基准', linewidth=2, alpha=0.7)
        
        ax1.set_title('累计收益率')
        ax1.set_xlabel('日期')
        ax1.set_ylabel('累计收益')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 回撤曲线
        ax2 = axes[0, 1]
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        ax2.fill_between(drawdown.index, drawdown * 100, 0, color='red', alpha=0.3)
        ax2.plot(drawdown.index, drawdown * 100, color='darkred', linewidth=1)
        ax2.set_title('回撤曲线')
        ax2.set_xlabel('日期')
        ax2.set_ylabel('回撤 (%)')
        ax2.grid(True, alpha=0.3)
        
        # 3. 月度收益热力图
        ax3 = axes[1, 0]
        monthly_returns = returns.resample('M').apply(lambda x: (1 + x).prod() - 1)
        monthly_matrix = pd.DataFrame({
            '收益': monthly_returns.values
        }, index=monthly_returns.index)
        
        # 创建月度热力图数据
        monthly_returns.index = pd.to_datetime(monthly_returns.index)
        monthly_returns['year'] = monthly_returns.index.year
        monthly_returns['month'] = monthly_returns.index.month
        
        pivot_table = monthly_returns.pivot_table(
            values=0, index='year', columns='month', aggfunc='mean'
        )
        
        sns.heatmap(pivot_table * 100, annot=True, fmt='.1f', 
                   cmap='RdYlGn', center=0, ax=ax3)
        ax3.set_title('月度收益率热力图 (%)')
        ax3.set_xlabel('月份')
        ax3.set_ylabel('年份')
        
        # 4. 收益率分布直方图
        ax4 = axes[1, 1]
        ax4.hist(returns * 100, bins=50, alpha=0.7, edgecolor='black')
        ax4.axvline(x=returns.mean() * 100, color='red', linestyle='--', 
                   label=f'均值: {returns.mean()*100:.2f}%')
        ax4.set_title('日收益率分布')
        ax4.set_xlabel('日收益率 (%)')
        ax4.set_ylabel('频率')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. 滚动夏普比率
        ax5 = axes[2, 0]
        rolling_sharpe = returns.rolling(window=63).apply(
            lambda x: np.sqrt(252) * x.mean() / x.std() if x.std() > 0 else 0
        )
        ax5.plot(rolling_sharpe.index, rolling_sharpe, color='green', linewidth=2)
        ax5.axhline(y=rolling_sharpe.mean(), color='red', linestyle='--', 
                   label=f'平均: {rolling_sharpe.mean():.2f}')
        ax5.set_title('滚动夏普比率 (63日窗口)')
        ax5.set_xlabel('日期')
        ax5.set_ylabel('夏普比率')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # 6. 滚动相关性（如果有基准）
        ax6 = axes[2, 1]
        if benchmark_returns is not None and not benchmark_returns.empty:
            aligned_returns = pd.concat([returns, benchmark_returns], axis=1, join='inner')
            rolling_corr = aligned_returns.iloc[:, 0].rolling(window=63).corr(aligned_returns.iloc[:, 1])
            ax6.plot(rolling_corr.index, rolling_corr, color='purple', linewidth=2)
            ax6.axhline(y=rolling_corr.mean(), color='red', linestyle='--',
                       label=f'平均: {rolling_corr.mean():.2f}')
            ax6.set_title('滚动相关性 (63日窗口)')
        else:
            ax6.text(0.5, 0.5, '无基准数据', ha='center', va='center', fontsize=12)
            ax6.set_title('滚动相关性')
        
        ax6.set_xlabel('日期')
        ax6.set_ylabel('相关性')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存至: {save_path}")
        
        plt.show()
    
    def generate_report(self, returns: pd.Series, 
                       trades: Optional[List] = None,
                       benchmark_returns: Optional[pd.Series] = None) -> Dict:
        """
        生成综合报告
        
        Args:
            returns: 策略收益率
            trades: 交易记录（可选）
            benchmark_returns: 基准收益率（可选）
            
        Returns:
            综合报告字典
        """
        report = {
            'timestamp': datetime.now().isoformat(),
            'period': {
                'start': returns.index.min().isoformat() if not returns.empty else None,
                'end': returns.index.max().isoformat() if not returns.empty else None,
                'days': len(returns)
            }
        }
        
        # 收益率分析
        return_metrics = self.analyze_returns(returns, benchmark_returns)
        report['return_analysis'] = return_metrics
        
        # 交易分析
        if trades:
            trade_metrics = self.analyze_trades(trades)
            report['trade_analysis'] = trade_metrics
        
        # 风险分析
        risk_metrics = self._calculate_risk_metrics(returns)
        report['risk_analysis'] = risk_metrics
        
        # 基准比较（如果有）
        if benchmark_returns is not None:
            benchmark_comparison = self._compare_with_benchmark(returns, benchmark_returns)
            report['benchmark_comparison'] = benchmark_comparison
        
        # 评级
        report['rating'] = self._rate_performance(return_metrics, trade_metrics if trades else {})
        
        return report
    
    def _calculate_risk_metrics(self, returns: pd.Series) -> Dict:
        """计算风险指标"""
        if returns.empty:
            return {}
        
        return {
            'value_at_risk': {
                '95%': self._calculate_var(returns, 0.95),
                '99%': self._calculate_var(returns, 0.99)
            },
            'conditional_var': {
                '95%': self._calculate_cvar(returns, 0.95),
                '99%': self._calculate_cvar(returns, 0.99)
            },
            'skewness': returns.skew(),
            'kurtosis': returns.kurtosis(),
            'omega_ratio': self._calculate_omega_ratio(returns),
            'gain_loss_ratio': self._calculate_gain_loss_ratio(returns)
        }
    
    def _calculate_omega_ratio(self, returns: pd.Series, threshold: float = 0.0) -> float:
        """计算Omega比率"""
        if len(returns) < 2:
            return 0.0
        
        gains = returns[returns > threshold].sum()
        losses = abs(returns[returns <= threshold].sum())
        
        if losses > 0:
            return gains / losses
        return float('inf')
    
    def _calculate_gain_loss_ratio(self, returns: pd.Series) -> float:
        """计算损益比"""
        if len(returns) < 2:
            return 0.0
        
        positive_returns = returns[returns > 0]
        negative_returns = returns[returns < 0]
        
        if len(positive_returns) > 0 and len(negative_returns) > 0:
            avg_gain = positive_returns.mean()
            avg_loss = abs(negative_returns.mean())
            return avg_gain / avg_loss
        
        return 0.0
    
    def _compare_with_benchmark(self, returns: pd.Series, 
                               benchmark_returns: pd.Series) -> Dict:
        """与基准比较"""
        # 对齐数据
        aligned_data = pd.concat([returns, benchmark_returns], axis=1, join='inner')
        if aligned_data.empty:
            return {}
        
        strategy_returns = aligned_data.iloc[:, 0]
        bench_returns = aligned_data.iloc[:, 1]
        
        # 计算相对表现
        excess_returns = strategy_returns - bench_returns
        
        return {
            'excess_return_annual': excess_returns.mean() * 252,
            'information_ratio': self._calculate_sharpe_ratio(excess_returns),
            'active_share': self._calculate_active_share(strategy_returns, bench_returns),
            'tracking_error': excess_returns.std() * np.sqrt(252),
            'correlation': strategy_returns.corr(bench_returns),
            'beta': self._calculate_beta(strategy_returns, bench_returns),
            'alpha': self._calculate_alpha(strategy_returns, bench_returns)
        }
    
    def _calculate_active_share(self, strategy_returns: pd.Series,
                               benchmark_returns: pd.Series) -> float:
        """计算主动份额"""
        # 简化版：使用收益率的绝对差异
        return abs(strategy_returns - benchmark_returns).mean() * 252
    
    def _calculate_beta(self, strategy_returns: pd.Series,
                       benchmark_returns: pd.Series) -> float:
        """计算Beta"""
        if len(strategy_returns) > 1:
            cov_matrix = np.cov(strategy_returns, benchmark_returns)
            return cov_matrix[0, 1] / cov_matrix[1, 1]
        return 1.0
    
    def _calculate_alpha(self, strategy_returns: pd.Series,
                        benchmark_returns: pd.Series,
                        risk_free_rate: float = 0.02) -> float:
        """计算Alpha"""
        beta = self._calculate_beta(strategy_returns, benchmark_returns)
        alpha = strategy_returns.mean() - risk_free_rate/252 - beta * (benchmark_returns.mean() - risk_free_rate/252)
        return alpha * 252
    
    def _rate_performance(self, return_metrics: Dict, trade_metrics: Dict) -> Dict:
        """评估性能等级"""
        rating = {
            'overall': 'C',
            'return': 'C',
            'risk': 'C',
            'consistency': 'C',
            'details': {}
        }
        
        # 收益率评分
        sharpe = return_metrics.get('sharpe_ratio', 0)
        if sharpe > 1.5:
            rating['return'] = 'A'
        elif sharpe > 1.0:
            rating['return'] = 'B'
        elif sharpe > 0.5:
            rating['return'] = 'C'
        else:
            rating['return'] = 'D'
        
        # 风险评分
        max_dd = abs(return_metrics.get('max_drawdown', 0))
        if max_dd < 0.1:
            rating['risk'] = 'A'
        elif max_dd < 0.2:
            rating['risk'] = 'B'
        elif max_dd < 0.3:
            rating['risk'] = 'C'
        else:
            rating['risk'] = 'D'
        
        # 一致性评分
        win_rate = trade_metrics.get('win_rate', 0)
        if win_rate > 0.6:
            rating['consistency'] = 'A'
        elif win_rate > 0.5:
            rating['consistency'] = 'B'
        elif win_rate > 0.4:
            rating['consistency'] = 'C'
        else:
            rating['consistency'] = 'D'
        
        # 综合评分
        scores = {'A': 4, 'B': 3, 'C': 2, 'D': 1}
        avg_score = np.mean([scores[rating['return']], 
                            scores[rating['risk']], 
                            scores[rating['consistency']]])
        
        if avg_score >= 3.5:
            rating['overall'] = 'A'
        elif avg_score >= 2.5:
            rating['overall'] = 'B'
        elif avg_score >= 1.5:
            rating['overall'] = 'C'
        else:
            rating['overall'] = 'D'
        
        rating['details']['score'] = avg_score
        rating['details']['sharpe'] = sharpe
        rating['details']['max_drawdown'] = max_dd
        rating['details']['win_rate'] = win_rate
        
        return rating
        