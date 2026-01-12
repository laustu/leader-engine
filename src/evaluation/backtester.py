import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from datetime import datetime, timedelta
import warnings
from dataclasses import dataclass, field
from collections import defaultdict
import pickle
import json

@dataclass
class Trade:
    """交易记录"""
    trade_id: str
    symbol: str
    direction: str  # 'long' or 'short'
    entry_price: float
    exit_price: float
    entry_time: datetime
    exit_time: datetime
    quantity: int
    pnl: float = 0.0
    pnl_pct: float = 0.0
    holding_days: int = 0
    commission: float = 0.0
    stop_loss_hit: bool = False
    take_profit_hit: bool = False
    tags: Dict[str, Any] = field(default_factory=dict)

@dataclass
class BacktestResult:
    """回测结果"""
    # 基础信息
    start_date: datetime
    end_date: datetime
    initial_capital: float
    final_capital: float
    total_return: float
    
    # 交易统计
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    avg_win: float
    avg_loss: float
    avg_trade: float
    profit_factor: float
    
    # 持仓统计
    max_holdings: int
    avg_holding_days: float
    max_consecutive_wins: int
    max_consecutive_losses: int
    
    # 风险指标
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    max_drawdown_duration: int
    volatility: float
    beta: float
    alpha: float
    
    # 详细记录
    trades: List[Trade]
    daily_pnl: pd.Series
    daily_returns: pd.Series
    holdings_history: pd.DataFrame
    capital_history: pd.Series
    
    # 分组统计
    sector_performance: Dict[str, float]
    market_cap_performance: Dict[str, float]
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            'start_date': self.start_date.isoformat(),
            'end_date': self.end_date.isoformat(),
            'initial_capital': self.initial_capital,
            'final_capital': self.final_capital,
            'total_return': self.total_return,
            'total_trades': self.total_trades,
            'win_rate': self.win_rate,
            'sharpe_ratio': self.sharpe_ratio,
            'max_drawdown': self.max_drawdown,
            'profit_factor': self.profit_factor,
            'avg_trade': self.avg_trade
        }
    
    def to_dataframe(self) -> pd.DataFrame:
        """转换为DataFrame"""
        data = self.to_dict()
        return pd.DataFrame([data])

class Backtester:
    """回测引擎"""
    
    def __init__(self, config: Dict):
        """
        初始化回测引擎
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.initial_capital = config.get('initial_capital', 1000000)
        self.commission_rate = config.get('commission_rate', 0.0003)  # 0.03%
        self.slippage_rate = config.get('slippage_rate', 0.0001)  # 0.01%
        self.max_positions = config.get('max_positions', 10)
        self.position_size = config.get('position_size', 0.1)  # 10% per position
        
        # 风险控制
        self.stop_loss_pct = config.get('stop_loss_pct', 0.08)  # 8%
        self.take_profit_pct = config.get('take_profit_pct', 0.15)  # 15%
        self.max_daily_loss = config.get('max_daily_loss', 0.03)  # 3%
        self.max_total_loss = config.get('max_total_loss', 0.20)  # 20%
        
        # 回测状态
        self.capital = self.initial_capital
        self.positions = {}  # symbol -> Position
        self.trades = []
        self.current_date = None
        self.daily_pnl = {}
        self.daily_returns = {}
        self.holdings_history = []
        self.capital_history = []
        
    @dataclass
    class Position:
        """持仓数据类"""
        symbol: str
        entry_price: float
        entry_time: datetime
        quantity: int
        direction: str
        stop_loss: float
        take_profit: float
        current_price: float = 0.0
        current_value: float = 0.0
        unrealized_pnl: float = 0.0
        unrealized_pnl_pct: float = 0.0
    
    def run_backtest(self, 
                    signals: pd.DataFrame,
                    price_data: Dict[str, pd.DataFrame],
                    start_date: datetime,
                    end_date: datetime) -> BacktestResult:
        """
        运行回测
        
        Args:
            signals: 信号DataFrame，包含日期、股票、信号强度等
            price_data: 价格数据字典，股票代码->价格DataFrame
            start_date: 开始日期
            end_date: 结束日期
            
        Returns:
            回测结果
        """
        # 重置状态
        self._reset_state()
        
        # 生成交易日列表
        trading_dates = self._get_trading_dates(start_date, end_date, price_data)
        
        print(f"开始回测: {start_date.date()} 到 {end_date.date()}")
        print(f"交易日数量: {len(trading_dates)}")
        
        # 主回测循环
        for i, date in enumerate(trading_dates):
            self.current_date = date
            
            # 更新持仓价格
            self._update_positions(date, price_data)
            
            # 检查止损止盈
            self._check_stop_loss_take_profit(date, price_data)
            
            # 执行交易信号
            if i > 0:  # 第一天不交易，用于初始化
                self._execute_signals(date, signals, price_data)
            
            # 记录每日数据
            self._record_daily_data(date)
            
            # 检查总亏损限制
            if self._check_max_loss():
                print(f"达到最大亏损限制，停止回测 at {date.date()}")
                break
        
        # 在结束时平仓所有持仓
        self._close_all_positions(trading_dates[-1], price_data)
        
        # 生成回测结果
        result = self._generate_results(start_date, end_date)
        
        return result
    
    def _reset_state(self):
        """重置回测状态"""
        self.capital = self.initial_capital
        self.positions.clear()
        self.trades.clear()
        self.current_date = None
        self.daily_pnl.clear()
        self.daily_returns.clear()
        self.holdings_history.clear()
        self.capital_history.clear()
    
    def _get_trading_dates(self, start_date: datetime, end_date: datetime,
                          price_data: Dict[str, pd.DataFrame]) -> List[datetime]:
        """获取交易日列表"""
        # 从价格数据中提取所有日期
        all_dates = set()
        for df in price_data.values():
            if not df.empty:
                all_dates.update(pd.to_datetime(df.index).tolist())
        
        # 过滤日期范围并排序
        trading_dates = sorted([d for d in all_dates 
                               if start_date <= d <= end_date])
        
        return trading_dates
    
    def _update_positions(self, date: datetime, price_data: Dict[str, pd.DataFrame]):
        """更新持仓价格"""
        total_position_value = 0
        
        for symbol, position in list(self.positions.items()):
            if symbol in price_data:
                df = price_data[symbol]
                if date in df.index:
                    price = df.loc[date, 'close']
                    position.current_price = price
                    
                    # 计算持仓价值
                    if position.direction == 'long':
                        position.current_value = position.quantity * price
                        position.unrealized_pnl = position.quantity * (price - position.entry_price)
                    else:  # short
                        position.current_value = position.quantity * position.entry_price
                        position.unrealized_pnl = position.quantity * (position.entry_price - price)
                    
                    position.unrealized_pnl_pct = position.unrealized_pnl / (position.quantity * position.entry_price)
                    
                    total_position_value += position.current_value
        
        # 总资产 = 现金 + 持仓价值
        total_assets = self.capital + total_position_value
        return total_assets
    
    def _check_stop_loss_take_profit(self, date: datetime, price_data: Dict[str, pd.DataFrame]):
        """检查止损止盈"""
        for symbol, position in list(self.positions.items()):
            if symbol in price_data:
                df = price_data[symbol]
                if date in df.index:
                    price = df.loc[date, 'close']
                    
                    # 检查止损
                    if position.direction == 'long':
                        if price <= position.stop_loss:
                            self._close_position(symbol, date, price, 'stop_loss')
                        elif price >= position.take_profit:
                            self._close_position(symbol, date, price, 'take_profit')
                    else:  # short
                        if price >= position.stop_loss:
                            self._close_position(symbol, date, price, 'stop_loss')
                        elif price <= position.take_profit:
                            self._close_position(symbol, date, price, 'take_profit')
    
    def _close_position(self, symbol: str, date: datetime, price: float, reason: str):
        """平仓"""
        if symbol not in self.positions:
            return
        
        position = self.positions[symbol]
        
        # 计算盈亏
        if position.direction == 'long':
            pnl = position.quantity * (price - position.entry_price)
        else:  # short
            pnl = position.quantity * (position.entry_price - price)
        
        # 计算手续费
        commission = position.quantity * price * self.commission_rate
        
        # 更新现金
        if position.direction == 'long':
            self.capital += position.quantity * price - commission
        else:  # short
            self.capital += position.quantity * (2 * position.entry_price - price) - commission
        
        # 创建交易记录
        trade = Trade(
            trade_id=f"trade_{len(self.trades)+1:06d}",
            symbol=symbol,
            direction=position.direction,
            entry_price=position.entry_price,
            exit_price=price,
            entry_time=position.entry_time,
            exit_time=date,
            quantity=position.quantity,
            pnl=pnl,
            pnl_pct=pnl / (position.quantity * position.entry_price),
            holding_days=(date - position.entry_time).days,
            commission=commission,
            stop_loss_hit=(reason == 'stop_loss'),
            take_profit_hit=(reason == 'take_profit'),
            tags={'exit_reason': reason}
        )
        
        self.trades.append(trade)
        
        # 移除持仓
        del self.positions[symbol]
    
    def _execute_signals(self, date: datetime, 
                        signals: pd.DataFrame,
                        price_data: Dict[str, pd.DataFrame]):
        """执行交易信号"""
        # 获取当天的信号
        date_str = date.strftime('%Y-%m-%d')
        day_signals = signals[signals['date'] == date_str]
        
        if day_signals.empty:
            return
        
        # 按信号强度排序
        day_signals = day_signals.sort_values('signal_score', ascending=False)
        
        # 确定要交易的股票
        available_capital = self.capital * 0.9  # 保留10%现金
        max_new_positions = self.max_positions - len(self.positions)
        
        if max_new_positions <= 0:
            return
        
        # 选择前N个信号
        selected_signals = day_signals.head(min(max_new_positions, len(day_signals)))
        
        for _, signal in selected_signals.iterrows():
            symbol = signal['symbol']
            signal_score = signal['signal_score']
            signal_direction = signal.get('direction', 'long')  # 默认做多
            
            # 检查是否已经有持仓
            if symbol in self.positions:
                continue
            
            # 检查是否有价格数据
            if symbol not in price_data:
                continue
            
            df = price_data[symbol]
            if date not in df.index:
                continue
            
            price = df.loc[date, 'close']
            
            # 计算仓位大小
            position_value = min(available_capital * self.position_size, 
                               available_capital / max_new_positions)
            
            # 计算购买数量
            quantity = int(position_value / price)
            
            if quantity <= 0:
                continue
            
            # 计算手续费
            commission = quantity * price * self.commission_rate
            
            # 检查资金是否足够
            required_capital = quantity * price + commission
            if required_capital > self.capital:
                continue
            
            # 更新现金
            self.capital -= required_capital
            
            # 计算止损止盈价格
            if signal_direction == 'long':
                stop_loss = price * (1 - self.stop_loss_pct)
                take_profit = price * (1 + self.take_profit_pct)
            else:  # short
                stop_loss = price * (1 + self.stop_loss_pct)
                take_profit = price * (1 - self.take_profit_pct)
            
            # 创建持仓
            position = self.Position(
                symbol=symbol,
                entry_price=price,
                entry_time=date,
                quantity=quantity,
                direction=signal_direction,
                stop_loss=stop_loss,
                take_profit=take_profit,
                current_price=price
            )
            
            self.positions[symbol] = position
            
            # 更新可用资金和最大持仓数
            available_capital -= required_capital
            max_new_positions -= 1
    
    def _record_daily_data(self, date: datetime):
        """记录每日数据"""
        # 计算当日盈亏
        daily_pnl = 0
        
        # 已实现盈亏（来自当日平仓的交易）
        day_trades = [t for t in self.trades if t.exit_time.date() == date.date()]
        for trade in day_trades:
            daily_pnl += trade.pnl - trade.commission
        
        # 未实现盈亏（持仓盈亏变化）
        for position in self.positions.values():
            daily_pnl += position.unrealized_pnl
        
        # 记录
        self.daily_pnl[date] = daily_pnl
        
        # 计算总资产
        total_assets = self.capital
        for position in self.positions.values():
            total_assets += position.current_value
        
        # 计算日收益率
        if len(self.capital_history) > 0:
            prev_assets = self.capital_history[-1][1]
            if prev_assets > 0:
                daily_return = (total_assets - prev_assets) / prev_assets
            else:
                daily_return = 0
        else:
            daily_return = 0
        
        self.daily_returns[date] = daily_return
        self.capital_history.append((date, total_assets))
        
        # 记录持仓
        holdings = {pos.symbol: pos.quantity for pos in self.positions.values()}
        self.holdings_history.append({
            'date': date,
            'holdings': holdings,
            'num_positions': len(self.positions)
        })
    
    def _check_max_loss(self) -> bool:
        """检查是否达到最大亏损"""
        if not self.capital_history:
            return False
        
        current_assets = self.capital_history[-1][1]
        max_assets = max([assets for _, assets in self.capital_history])
        
        drawdown = (max_assets - current_assets) / max_assets
        
        return drawdown >= self.max_total_loss
    
    def _close_all_positions(self, date: datetime, price_data: Dict[str, pd.DataFrame]):
        """平仓所有持仓"""
        for symbol in list(self.positions.keys()):
            if symbol in price_data:
                df = price_data[symbol]
                if date in df.index:
                    price = df.loc[date, 'close']
                    self._close_position(symbol, date, price, 'end_of_backtest')
    
    def _generate_results(self, start_date: datetime, end_date: datetime) -> BacktestResult:
        """生成回测结果"""
        # 准备数据
        daily_pnl_series = pd.Series(self.daily_pnl)
        daily_returns_series = pd.Series(self.daily_returns)
        capital_series = pd.Series({date: capital for date, capital in self.capital_history})
        
        # 持仓历史DataFrame
        holdings_df = pd.DataFrame(self.holdings_history)
        
        # 计算基础指标
        total_return = (capital_series.iloc[-1] - self.initial_capital) / self.initial_capital
        
        # 交易统计
        total_trades = len(self.trades)
        winning_trades = len([t for t in self.trades if t.pnl > 0])
        losing_trades = total_trades - winning_trades
        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        
        # 平均盈亏
        if winning_trades > 0:
            avg_win = np.mean([t.pnl for t in self.trades if t.pnl > 0])
        else:
            avg_win = 0
        
        if losing_trades > 0:
            avg_loss = np.mean([t.pnl for t in self.trades if t.pnl < 0])
        else:
            avg_loss = 0
        
        # 总盈亏
        total_profit = sum(t.pnl for t in self.trades if t.pnl > 0)
        total_loss = abs(sum(t.pnl for t in self.trades if t.pnl < 0))
        profit_factor = total_profit / total_loss if total_loss > 0 else float('inf')
        
        avg_trade = np.mean([t.pnl for t in self.trades]) if self.trades else 0
        
        # 持仓天数
        if self.trades:
            avg_holding_days = np.mean([t.holding_days for t in self.trades])
        else:
            avg_holding_days = 0
        
        # 最大持仓数
        if holdings_df.empty:
            max_holdings = 0
        else:
            max_holdings = holdings_df['num_positions'].max()
        
        # 连续盈亏
        consecutive_wins, consecutive_losses = self._calculate_consecutive_results()
        
        # 风险指标
        risk_metrics = self._calculate_risk_metrics(daily_returns_series)
        
        # 分组统计
        sector_performance = self._calculate_sector_performance()
        market_cap_performance = self._calculate_market_cap_performance()
        
        # 创建回测结果对象
        result = BacktestResult(
            start_date=start_date,
            end_date=end_date,
            initial_capital=self.initial_capital,
            final_capital=capital_series.iloc[-1] if not capital_series.empty else self.initial_capital,
            total_return=total_return,
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            avg_trade=avg_trade,
            profit_factor=profit_factor,
            max_holdings=max_holdings,
            avg_holding_days=avg_holding_days,
            max_consecutive_wins=consecutive_wins,
            max_consecutive_losses=consecutive_losses,
            sharpe_ratio=risk_metrics['sharpe_ratio'],
            sortino_ratio=risk_metrics['sortino_ratio'],
            max_drawdown=risk_metrics['max_drawdown'],
            max_drawdown_duration=risk_metrics['max_drawdown_duration'],
            volatility=risk_metrics['volatility'],
            beta=risk_metrics['beta'],
            alpha=risk_metrics['alpha'],
            trades=self.trades,
            daily_pnl=daily_pnl_series,
            daily_returns=daily_returns_series,
            holdings_history=holdings_df,
            capital_history=capital_series,
            sector_performance=sector_performance,
            market_cap_performance=market_cap_performance
        )
        
        return result
    
    def _calculate_consecutive_results(self) -> Tuple[int, int]:
        """计算连续盈亏"""
        if not self.trades:
            return 0, 0
        
        max_wins = 0
        max_losses = 0
        current_wins = 0
        current_losses = 0
        
        for trade in self.trades:
            if trade.pnl > 0:
                current_wins += 1
                current_losses = 0
                max_wins = max(max_wins, current_wins)
            else:
                current_losses += 1
                current_wins = 0
                max_losses = max(max_losses, current_losses)
        
        return max_wins, max_losses
    
    def _calculate_risk_metrics(self, daily_returns: pd.Series) -> Dict[str, float]:
        """计算风险指标"""
        if daily_returns.empty:
            return {
                'sharpe_ratio': 0,
                'sortino_ratio': 0,
                'max_drawdown': 0,
                'max_drawdown_duration': 0,
                'volatility': 0,
                'beta': 0,
                'alpha': 0
            }
        
        # 夏普比率（假设无风险利率为0）
        sharpe_ratio = 0
        if daily_returns.std() > 0:
            sharpe_ratio = daily_returns.mean() / daily_returns.std() * np.sqrt(252)
        
        # 索提诺比率
        negative_returns = daily_returns[daily_returns < 0]
        sortino_ratio = 0
        if negative_returns.std() > 0:
            sortino_ratio = daily_returns.mean() / negative_returns.std() * np.sqrt(252)
        
        # 最大回撤
        cumulative = (1 + daily_returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # 最大回撤持续时间
        max_dd_duration = self._calculate_max_dd_duration(drawdown)
        
        # 波动率
        volatility = daily_returns.std() * np.sqrt(252)
        
        # Beta和Alpha（需要基准收益率，这里简化）
        beta = 1.0
        alpha = 0.0
        
        return {
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'max_drawdown': max_drawdown,
            'max_drawdown_duration': max_dd_duration,
            'volatility': volatility,
            'beta': beta,
            'alpha': alpha
        }
    
    def _calculate_max_dd_duration(self, drawdown: pd.Series) -> int:
        """计算最大回撤持续时间"""
        if drawdown.empty:
            return 0
        
        max_duration = 0
        current_duration = 0
        
        for dd in drawdown:
            if dd < -0.001:  # 回撤超过0.1%
                current_duration += 1
                max_duration = max(max_duration, current_duration)
            else:
                current_duration = 0
        
        return max_duration
    
    def _calculate_sector_performance(self) -> Dict[str, float]:
        """计算板块表现"""
        # 这里需要股票到板块的映射信息
        # 简化版：返回空字典
        return {}
    
    def _calculate_market_cap_performance(self) -> Dict[str, float]:
        """计算市值表现"""
        # 这里需要股票的市值信息
        # 简化版：返回空字典
        return {}
    
    def run_walk_forward_test(self, 
                             signals: pd.DataFrame,
                             price_data: Dict[str, pd.DataFrame],
                             start_date: datetime,
                             end_date: datetime,
                             window_size: int = 252,
                             step_size: int = 63) -> List[BacktestResult]:
        """
        运行滚动窗口回测
        
        Args:
            signals: 信号DataFrame
            price_data: 价格数据
            start_date: 开始日期
            end_date: 结束日期
            window_size: 窗口大小（交易日）
            step_size: 步长（交易日）
            
        Returns:
            各个窗口的回测结果列表
        """
        results = []
        
        # 获取所有交易日
        trading_dates = self._get_trading_dates(start_date, end_date, price_data)
        
        current_start = 0
        while current_start < len(trading_dates):
            current_end = min(current_start + window_size, len(trading_dates))
            
            window_start = trading_dates[current_start]
            window_end = trading_dates[current_end - 1]
            
            print(f"\n运行窗口回测: {window_start.date()} 到 {window_end.date()}")
            print(f"窗口大小: {window_end - window_start}")
            
            # 运行回测
            result = self.run_backtest(signals, price_data, window_start, window_end)
            results.append(result)
            
            current_start += step_size
        
        return results
    
    def save_results(self, result: BacktestResult, filepath: str):
        """保存回测结果"""
        with open(filepath, 'wb') as f:
            pickle.dump(result, f)
    
    def load_results(self, filepath: str) -> BacktestResult:
        """加载回测结果"""
        with open(filepath, 'rb') as f:
            return pickle.load(f)
            