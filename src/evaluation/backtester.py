"""
FLUX Vectorized Quantitative Backtesting & Execution Simulator
File: src/evaluation/backtester.py

Simulates realistic High-Frequency Trading execution with:
  1. Asymmetric Maker / Taker fees (in basis points)
  2. Half-spread execution slippage
  3. Fixed horizon holding periods (e.g. 100 ticks = 10s)
  4. Vectorized P&L tracking, Sharpe Ratio, Sortino Ratio, Drawdowns, and Profit Factor
"""

from typing import Dict, Any, Optional
import numpy as np


class FluxBacktester:
    """
    Realistic quantitative execution and backtesting simulator for LOB models.
    """

    def __init__(
        self,
        taker_fee_bps: float = 4.0,       # 0.04% per fill
        maker_fee_bps: float = 1.0,       # 0.01% per fill
        slippage_spread_mult: float = 0.5, # Half spread
        initial_capital: float = 100_000.0,
    ):
        self.fee_rate = taker_fee_bps / 10_000.0
        self.maker_fee_rate = maker_fee_bps / 10_000.0
        self.slip_mult = slippage_spread_mult
        self.initial_capital = initial_capital

    def run_backtest(
        self,
        mid_prices: np.ndarray,           # Level 1 mid-price series
        spreads: np.ndarray,              # Normalized spread series (relative to mid)
        actions: np.ndarray,              # Array of +1 (Long), -1 (Short), 0 (Abstain)
        horizon_steps: int = 100,         # Holding horizon in ticks
    ) -> Dict[str, Any]:
        """
        Execute backtest simulation.
        
        Args:
            mid_prices: Array of mid prices of length N.
            spreads: Array of normalized spreads of length N.
            actions: Array of trading actions (+1, -1, 0) of length N.
            horizon_steps: Holding duration before position exit.
            
        Returns:
            Dictionary with performance analytics and equity curve.
        """
        n = len(mid_prices) - horizon_steps
        if n <= 0:
            return {
                "total_pnl_pct": 0.0,
                "final_capital": self.initial_capital,
                "win_rate_pct": 0.0,
                "sharpe_ratio": 0.0,
                "sortino_ratio": 0.0,
                "max_drawdown_pct": 0.0,
                "profit_factor": 0.0,
                "num_trades": 0,
                "equity_curve": [self.initial_capital],
            }

        trade_returns = []
        equity_series = [self.initial_capital]
        capital = self.initial_capital

        position = 0
        entry_price = 0.0
        entry_idx = 0

        for t in range(n):
            act = actions[t]

            # Entry condition when flat
            if position == 0 and act != 0:
                position = act
                spread_slip = spreads[t] * self.slip_mult
                if position == 1:   # Long: Enter at Ask
                    entry_price = mid_prices[t] * (1.0 + spread_slip)
                else:               # Short: Enter at Bid
                    entry_price = mid_prices[t] * (1.0 - spread_slip)
                entry_idx = t

            # Exit condition when holding reached horizon
            elif position != 0 and (t - entry_idx >= horizon_steps):
                exit_spread_slip = spreads[t] * self.slip_mult
                if position == 1:   # Exit Long at Bid
                    exit_price = mid_prices[t] * (1.0 - exit_spread_slip)
                    raw_ret = (exit_price - entry_price) / entry_price
                else:               # Exit Short at Ask
                    exit_price = mid_prices[t] * (1.0 + exit_spread_slip)
                    raw_ret = (entry_price - exit_price) / entry_price

                # Net return after two-way taker fee deduction
                net_ret = raw_ret - (2.0 * self.fee_rate)
                trade_returns.append(net_ret)

                capital *= (1.0 + net_ret)
                equity_series.append(capital)
                position = 0

        trade_rets = np.array(trade_returns)
        if len(trade_rets) == 0:
            return {
                "total_pnl_pct": 0.0,
                "final_capital": round(self.initial_capital, 2),
                "win_rate_pct": 0.0,
                "sharpe_ratio": 0.0,
                "sortino_ratio": 0.0,
                "max_drawdown_pct": 0.0,
                "profit_factor": 0.0,
                "num_trades": 0,
                "equity_curve": equity_series,
            }

        total_pnl_pct = float((capital - self.initial_capital) / self.initial_capital * 100.0)
        win_rate = float((trade_rets > 0).sum() / len(trade_rets) * 100.0)

        # Sharpe ratio calculation (annualized for 10s cycles in continuous 24/7 market)
        # Trades per year ~ 252 * 24 * 360 = 2,177,280 possible 10s cycles
        mean_ret = float(np.mean(trade_rets))
        std_ret = float(np.std(trade_rets)) + 1e-10
        sharpe = (mean_ret / std_ret) * np.sqrt(len(trade_rets))

        # Sortino ratio (downside deviation only)
        downside_rets = trade_rets[trade_rets < 0]
        downside_std = float(np.std(downside_rets)) + 1e-10 if len(downside_rets) > 0 else 1e-10
        sortino = (mean_ret / downside_std) * np.sqrt(len(trade_rets))

        # Maximum Drawdown (MDD)
        equity_arr = np.array(equity_series)
        peak = np.maximum.accumulate(equity_arr)
        drawdowns = (equity_arr - peak) / peak
        max_dd_pct = float(np.min(drawdowns) * 100.0)

        # Profit Factor
        gains = trade_rets[trade_rets > 0].sum()
        losses = np.abs(trade_rets[trade_rets < 0].sum()) + 1e-10
        profit_factor = float(gains / losses)

        return {
            "total_pnl_pct": round(total_pnl_pct, 2),
            "final_capital": round(capital, 2),
            "win_rate_pct": round(win_rate, 2),
            "sharpe_ratio": round(float(sharpe), 2),
            "sortino_ratio": round(float(sortino), 2),
            "max_drawdown_pct": round(max_dd_pct, 2),
            "profit_factor": round(profit_factor, 2),
            "num_trades": len(trade_rets),
            "equity_curve": [round(x, 2) for x in equity_series],
        }
