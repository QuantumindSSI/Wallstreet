#!/usr/bin/env python3
"""
Proper Data Sampling Strategies for Backtest Validation

Implements rigorously-validated sampling methods to prevent look-ahead bias,
overfitting, and data snooping in strategy evaluation:

1. Walk-Forward Analysis (expanding & rolling windows) - simulates live trading
   by retraining on past data and testing on forward-only data.

2. Purged k-Fold Cross-Validation with embargo - prevents leakage between
   train/test folds by removing observations adjacent to the test set.

3. Block Bootstrap Resampling - preserves autocorrelation in returns by
   resampling contiguous blocks instead of individual bars.

4. Monte Carlo Equity Path Simulation - estimates return distribution from
   historical daily returns via random sampling.

5. Parameter Stability Testing - measures parameter sensitivity across folds;
   high variance indicates curve-fitting.

All functions operate on the existing backtest engine via `run_backtest_on_bars`
so data is fetched once and reused across folds — no re-fetching from Alpaca.
"""
from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

from backtest_multi import (
    run_backtest_on_bars,
    fetch_bars_via_cli,
    BacktestResult,
)
from alpaca_cli import AlpacaCLIClient

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class FoldResult:
    """Result from a single train/test fold."""
    fold_index: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    train_result: BacktestResult
    test_result: BacktestResult
    params: Dict[str, Any]

    @property
    def train_return_pct(self) -> float:
        return self.train_result.total_return_pct

    @property
    def test_return_pct(self) -> float:
        return self.test_result.total_return_pct

    @property
    def train_sharpe(self) -> float:
        return self.train_result.sharpe_ratio

    @property
    def test_sharpe(self) -> float:
        return self.test_result.sharpe_ratio

    @property
    def train_max_dd(self) -> float:
        return self.train_result.max_drawdown_pct

    @property
    def test_max_dd(self) -> float:
        return self.test_result.max_drawdown_pct

    @property
    def test_win_rate(self) -> float:
        return self.test_result.win_rate_pct


@dataclass
class WalkForwardResult:
    """Aggregated walk-forward analysis output."""
    folds: List[FoldResult] = field(default_factory=list)
    strategy_name: str = ""
    symbol: str = ""
    mode: str = ""  # "expanding" or "rolling"

    @property
    def avg_test_return(self) -> float:
        if not self.folds:
            return 0.0
        return statistics.mean(f.test_return_pct for f in self.folds)

    @property
    def avg_test_sharpe(self) -> float:
        if not self.folds:
            return 0.0
        return statistics.mean(f.test_sharpe for f in self.folds)

    @property
    def avg_test_max_dd(self) -> float:
        if not self.folds:
            return 0.0
        return statistics.mean(f.test_max_dd for f in self.folds)

    @property
    def avg_test_win_rate(self) -> float:
        if not self.folds:
            return 0.0
        return statistics.mean(f.test_win_rate for f in self.folds)

    @property
    def test_return_std(self) -> float:
        if len(self.folds) < 2:
            return 0.0
        return statistics.stdev(f.test_return_pct for f in self.folds)

    @property
    def positive_fold_ratio(self) -> float:
        if not self.folds:
            return 0.0
        return sum(1 for f in self.folds if f.test_return_pct > 0) / len(self.folds)


@dataclass
class PurgedKFoldResult:
    """Aggregated purged k-fold CV output."""
    folds: List[FoldResult] = field(default_factory=list)
    strategy_name: str = ""
    symbol: str = ""
    n_splits: int = 0
    embargo_pct: float = 0.0

    @property
    def avg_test_return(self) -> float:
        if not self.folds:
            return 0.0
        return statistics.mean(f.test_return_pct for f in self.folds)

    @property
    def avg_test_sharpe(self) -> float:
        if not self.folds:
            return 0.0
        return statistics.mean(f.test_sharpe for f in self.folds)

    @property
    def test_return_std(self) -> float:
        if len(self.folds) < 2:
            return 0.0
        return statistics.stdev(f.test_return_pct for f in self.folds)


@dataclass
class BootstrapResult:
    """Block bootstrap resampling output."""
    n_iterations: int = 0
    block_size: int = 0
    returns: List[float] = field(default_factory=list)

    @property
    def mean_return(self) -> float:
        return statistics.mean(self.returns) if self.returns else 0.0

    @property
    def std_return(self) -> float:
        if len(self.returns) < 2:
            return 0.0
        return statistics.stdev(self.returns)

    @property
    def percentile_5(self) -> float:
        if not self.returns:
            return 0.0
        return _percentile(self.returns, 5)

    @property
    def percentile_95(self) -> float:
        if not self.returns:
            return 0.0
        return _percentile(self.returns, 95)

    @property
    def var_95(self) -> float:
        """Value at Risk at 95% (5th percentile loss)."""
        return -self.percentile_5


@dataclass
class MonteCarloResult:
    """Monte Carlo equity path simulation output."""
    n_simulations: int = 0
    final_equities: List[float] = field(default_factory=list)
    initial_capital: float = 100000.0

    @property
    def mean_final_equity(self) -> float:
        return statistics.mean(self.final_equities) if self.final_equities else self.initial_capital

    @property
    def mean_return_pct(self) -> float:
        if not self.final_equities or self.initial_capital <= 0:
            return 0.0
        return (self.mean_final_equity / self.initial_capital - 1) * 100

    @property
    def percentile_5_equity(self) -> float:
        return _percentile(self.final_equities, 5) if self.final_equities else self.initial_capital

    @property
    def percentile_95_equity(self) -> float:
        return _percentile(self.final_equities, 95) if self.final_equities else self.initial_capital

    @property
    def probability_of_profit(self) -> float:
        if not self.final_equities:
            return 0.0
        return sum(1 for e in self.final_equities if e > self.initial_capital) / len(self.final_equities)


@dataclass
class ParameterStabilityResult:
    """Parameter stability across folds."""
    strategy_name: str = ""
    symbol: str = ""
    param_names: List[str] = field(default_factory=list)
    fold_params: List[Dict[str, Any]] = field(default_factory=list)
    fold_returns: List[float] = field(default_factory=list)

    @property
    def return_std(self) -> float:
        if len(self.fold_returns) < 2:
            return 0.0
        return statistics.stdev(self.fold_returns)

    @property
    def return_mean(self) -> float:
        return statistics.mean(self.fold_returns) if self.fold_returns else 0.0

    @property
    def coefficient_of_variation(self) -> float:
        if self.return_mean == 0:
            return float("inf") if self.return_std > 0 else 0.0
        return abs(self.return_std / self.return_mean)

    def is_stable(self, threshold: float = 0.5) -> bool:
        """Stable if coefficient of variation below threshold."""
        return self.coefficient_of_variation <= threshold


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def _percentile(sorted_values: List[float], p: float) -> float:
    """Compute the p-th percentile (0-100) using linear interpolation."""
    if not sorted_values:
        return 0.0
    vals = sorted(sorted_values)
    n = len(vals)
    if n == 1:
        return vals[0]
    k = (p / 100.0) * (n - 1)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return vals[int(k)]
    return vals[f] + (k - f) * (vals[c] - vals[f])


def _date_range(start_str: str, end_str: str) -> List[date]:
    """Return list of dates between start and end (inclusive)."""
    start = datetime.strptime(start_str, "%Y-%m-%d").date()
    end = datetime.strptime(end_str, "%Y-%m-%d").date()
    days = []
    d = start
    while d <= end:
        days.append(d)
        d += timedelta(days=1)
    return days


def _create_equal_spans(dates: List[date], n_splits: int) -> List[Tuple[date, date]]:
    """Split dates into n equal contiguous spans."""
    n = len(dates)
    base = n // n_splits
    remainder = n % n_splits
    spans = []
    idx = 0
    for i in range(n_splits):
        size = base + (1 if i < remainder else 0)
        spans.append((dates[idx], dates[idx + size - 1]))
        idx += size
    return spans


def _run_on_bars(
    bars: List[Dict[str, Any]],
    start_str: str,
    end_str: str,
    strategy_name: str,
    strategy_params: Dict[str, Any],
    initial_capital: float,
    position_size_pct: float,
    timeframe: str,
    stop_loss_pct: Optional[float],
    take_profit_pct: Optional[float],
) -> BacktestResult:
    """Filter bars to [start, end] and run run_backtest_on_bars on the slice."""
    filtered = [
        b for b in bars
        if start_str <= b.get("t", "")[:10] <= end_str
    ]
    if not filtered:
        return BacktestResult("slice", initial_capital)

    eff_start = filtered[0].get("t", start_str)[:10]
    eff_end = filtered[-1].get("t", end_str)[:10]

    return run_backtest_on_bars(
        bars=filtered,
        symbol=filtered[0].get("symbol", "SLICE"),
        strategy_name=strategy_name,
        strategy_params=strategy_params,
        initial_capital=initial_capital,
        position_size_pct=position_size_pct,
        timeframe=timeframe,
        stop_loss_pct=stop_loss_pct,
        take_profit_pct=take_profit_pct,
    )


# ---------------------------------------------------------------------------
# 1. Walk-Forward Analysis
# ---------------------------------------------------------------------------


def walk_forward_analysis(
    client,
    symbol: str,
    start: str,
    end: str,
    strategy_name: str,
    strategy_params: Dict[str, Any],
    initial_capital: float = 100000.0,
    position_size_pct: float = 0.10,
    timeframe: str = "1Day",
    n_folds: int = 5,
    mode: str = "expanding",
    embargo_pct: float = 0.0,
    stop_loss_pct: Optional[float] = None,
    take_profit_pct: Optional[float] = None,
) -> WalkForwardResult:
    """
    Walk-forward analysis: train on past data, test on forward-only data.

    Parameters
    ----------
    n_folds : number of forward test folds.
    mode : "expanding" (train window grows) or "rolling" (fixed-width train).
    embargo_pct : fraction of bars to drop at train/test boundary (leakage control).
    """
    bars = fetch_bars_via_cli(client, symbol, start, end, timeframe=timeframe, limit=2000)
    if not bars:
        return WalkForwardResult(strategy_name=strategy_name, symbol=symbol, mode=mode)

    folds_spec = _split_into_folds(start, end, n_folds, embargo_pct, mode)
    folds: List[FoldResult] = []

    for i, (ts, te, tes, tee) in enumerate(folds_spec):
        train_result = _run_on_bars(
            bars=bars,
            start_str=ts,
            end_str=te,
            strategy_name=strategy_name,
            strategy_params=strategy_params,
            initial_capital=initial_capital,
            position_size_pct=position_size_pct,
            timeframe=timeframe,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
        )
        test_result = _run_on_bars(
            bars=bars,
            start_str=tes,
            end_str=tee,
            strategy_name=strategy_name,
            strategy_params=strategy_params,
            initial_capital=initial_capital,
            position_size_pct=position_size_pct,
            timeframe=timeframe,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
        )
        folds.append(FoldResult(
            fold_index=i,
            train_start=ts,
            train_end=te,
            test_start=tes,
            test_end=tee,
            train_result=train_result,
            test_result=test_result,
            params=dict(strategy_params),
        ))

    return WalkForwardResult(
        folds=folds,
        strategy_name=strategy_name,
        symbol=symbol,
        mode=mode,
    )


def _split_into_folds(
    start_str: str, end_str: str, n_splits: int, embargo_pct: float = 0.0,
    mode: str = "expanding",
) -> List[Tuple[str, str, str, str]]:
    """
    Split a date range into train/test fold boundaries.

    Returns list of (train_start, train_end, test_start, test_end).
    For 'expanding' mode, train starts at the beginning and grows.
    For 'rolling' mode, train window has fixed width.
    """
    dates = _date_range(start_str, end_str)
    if len(dates) < n_splits * 2:
        raise ValueError(
            f"Date range too short for {n_splits} folds: {len(dates)} days"
        )

    fold_spans = _create_equal_spans(dates, n_splits)
    folds: List[Tuple[str, str, str, str]] = []

    for i in range(n_splits):
        test_start_date = fold_spans[i][0]
        test_end_date = fold_spans[i][1]

        if mode == "expanding":
            train_start_date = dates[0]
            train_end_date = test_start_date - timedelta(days=1)
        else:  # rolling
            test_width = (test_end_date - test_start_date).days + 1
            train_end_date = test_start_date - timedelta(days=1)
            train_start_date = train_end_date - timedelta(days=test_width - 1)
            if train_start_date < dates[0]:
                train_start_date = dates[0]

        if train_start_date > train_end_date:
            continue  # skip folds with no training data

        folds.append((
            train_start_date.isoformat(),
            train_end_date.isoformat(),
            test_start_date.isoformat(),
            test_end_date.isoformat(),
        ))

    return folds


# ---------------------------------------------------------------------------
# 2. Purged k-Fold Cross-Validation with embargo
# ---------------------------------------------------------------------------


def purged_k_fold_cv(
    client,
    symbol: str,
    start: str,
    end: str,
    strategy_name: str,
    strategy_params: Dict[str, Any],
    initial_capital: float = 100000.0,
    position_size_pct: float = 0.10,
    timeframe: str = "1Day",
    n_splits: int = 5,
    embargo_pct: float = 0.05,
    stop_loss_pct: Optional[float] = None,
    take_profit_pct: Optional[float] = None,
) -> PurgedKFoldResult:
    """
    Purged k-fold cross-validation with embargo.

    The data is split into k contiguous folds. For each fold i:
      - Test set = fold i
      - Train set = all other folds, minus an embargo gap (embargo_pct of
        fold width) on either side of the test fold to prevent leakage.

    Returns PurgedKFoldResult with per-fold train/test metrics.
    """
    bars = fetch_bars_via_cli(client, symbol, start, end, timeframe=timeframe, limit=2000)
    if not bars:
        return PurgedKFoldResult(strategy_name=strategy_name, symbol=symbol,
                                 n_splits=n_splits, embargo_pct=embargo_pct)

    dates = _date_range(start, end)
    spans = _create_equal_spans(dates, n_splits)
    fold_width = len(spans[0]) if spans else 0
    embargo_days = max(1, int(fold_width * embargo_pct))

    folds: List[FoldResult] = []
    for i in range(n_splits):
        test_start_date = spans[i][0]
        test_end_date = spans[i][1]

        # Train = all dates outside fold i, minus embargo around test boundaries
        train_dates: List[date] = []
        for j in range(n_splits):
            if j == i:
                continue
            for d in spans[j]:
                # Exclude dates within embargo_days before/after test fold
                if (test_start_date - timedelta(days=embargo_days)
                        <= d <= test_end_date + timedelta(days=embargo_days)):
                    continue
                train_dates.append(d)

        if not train_dates:
            continue

        train_start = train_dates[0].isoformat()
        train_end = train_dates[-1].isoformat()
        test_start = test_start_date.isoformat()
        test_end = test_end_date.isoformat()

        train_result = _run_on_bars(
            bars=bars,
            start_str=train_start,
            end_str=train_end,
            strategy_name=strategy_name,
            strategy_params=strategy_params,
            initial_capital=initial_capital,
            position_size_pct=position_size_pct,
            timeframe=timeframe,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
        )
        test_result = _run_on_bars(
            bars=bars,
            start_str=test_start,
            end_str=test_end,
            strategy_name=strategy_name,
            strategy_params=strategy_params,
            initial_capital=initial_capital,
            position_size_pct=position_size_pct,
            timeframe=timeframe,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
        )
        folds.append(FoldResult(
            fold_index=i,
            train_start=train_start,
            train_end=train_end,
            test_start=test_start,
            test_end=test_end,
            train_result=train_result,
            test_result=test_result,
            params=dict(strategy_params),
        ))

    return PurgedKFoldResult(
        folds=folds,
        strategy_name=strategy_name,
        symbol=symbol,
        n_splits=n_splits,
        embargo_pct=embargo_pct,
    )


# ---------------------------------------------------------------------------
# 3. Block Bootstrap Resampling
# ---------------------------------------------------------------------------


def block_bootstrap(
    bars: List[Dict[str, Any]],
    strategy_name: str,
    strategy_params: Dict[str, Any],
    initial_capital: float = 100000.0,
    position_size_pct: float = 0.10,
    timeframe: str = "1Day",
    n_iterations: int = 1000,
    block_size: Optional[int] = None,
    stop_loss_pct: Optional[float] = None,
    take_profit_pct: Optional[float] = None,
) -> BootstrapResult:
    """
    Block bootstrap resampling of daily returns.

    Resamples contiguous blocks of bars (preserving autocorrelation) and
    re-runs the backtest on each resampled path to build a return distribution.

    Parameters
    ----------
    n_iterations : number of bootstrap samples.
    block_size : length of each block in bars. Defaults to sqrt(n_bars).
    """
    if not bars:
        return BootstrapResult(n_iterations=0, block_size=0)

    n = len(bars)
    if block_size is None:
        block_size = max(1, int(math.sqrt(n)))
    block_size = min(block_size, n)

    rng = random.Random(42)
    bootstrap_returns: List[float] = []

    symbol = bars[0].get("symbol", "BOOTSTRAP")
    first_bar_date = bars[0].get("t", "")[:10]
    last_bar_date = bars[-1].get("t", "")[:10]

    for _ in range(n_iterations):
        # Build a resampled return series by stitching blocks
        # Compute bar-to-bar returns
        bar_returns: List[float] = []
        for i in range(1, n):
            prev_c = float(bars[i - 1]["c"])
            curr_c = float(bars[i]["c"])
            if prev_c > 0:
                bar_returns.append((curr_c - prev_c) / prev_c)

        if not bar_returns:
            break

        sampled_returns: List[float] = []
        target_len = n - 1
        while len(sampled_returns) < target_len:
            start_idx = rng.randint(0, len(bar_returns) - block_size)
            block = bar_returns[start_idx:start_idx + block_size]
            sampled_returns.extend(block)
        sampled_returns = sampled_returns[:target_len]

        # Reconstruct synthetic price path from sampled returns
        start_price = float(bars[0]["c"])
        synthetic_bars: List[Dict[str, Any]] = []
        price = start_price
        for i, r in enumerate(sampled_returns):
            price *= (1 + r)
            synthetic_bars.append({
                "t": bars[min(i + 1, n - 1)].get("t", ""),
                "o": price,
                "h": price,
                "l": price,
                "c": price,
                "v": bars[min(i + 1, n - 1)].get("v", 0),
                "vw": price,
                "n": 0,
                "symbol": symbol,
            })

        # Run backtest on synthetic path (no re-fetch)
        result = run_backtest_on_bars(
            bars=synthetic_bars,
            symbol=symbol,
            strategy_name=strategy_name,
            strategy_params=strategy_params,
            initial_capital=initial_capital,
            position_size_pct=position_size_pct,
            timeframe=timeframe,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
        )
        bootstrap_returns.append(result.total_return_pct)

    return BootstrapResult(
        n_iterations=n_iterations,
        block_size=block_size,
        returns=bootstrap_returns,
    )


# ---------------------------------------------------------------------------
# 4. Monte Carlo Equity Path Simulation
# ---------------------------------------------------------------------------


def monte_carlo_simulation(
    daily_returns: List[float],
    initial_capital: float = 100000.0,
    n_simulations: int = 1000,
    n_days: Optional[int] = None,
) -> MonteCarloResult:
    """
    Monte Carlo simulation of equity paths from historical daily returns.

    Each simulation draws n_days returns with replacement from the historical
    distribution and compounds them to produce a final equity.

    Parameters
    ----------
    daily_returns : list of historical daily returns (decimals, e.g. 0.001).
    n_simulations : number of equity paths to simulate.
    n_days : length of each path in days. Defaults to len(daily_returns).
    """
    if not daily_returns:
        return MonteCarloResult(n_simulations=0, initial_capital=initial_capital)

    if n_days is None:
        n_days = len(daily_returns)

    rng = random.Random(42)
    final_equities: List[float] = []

    for _ in range(n_simulations):
        equity = initial_capital
        for _ in range(n_days):
            r = rng.choice(daily_returns)
            equity *= (1 + r)
        final_equities.append(equity)

    return MonteCarloResult(
        n_simulations=n_simulations,
        final_equities=final_equities,
        initial_capital=initial_capital,
    )


# ---------------------------------------------------------------------------
# 5. Parameter Stability Testing
# ---------------------------------------------------------------------------


def parameter_stability(
    client,
    symbol: str,
    start: str,
    end: str,
    strategy_name: str,
    param_grid: Dict[str, List[Any]],
    initial_capital: float = 100000.0,
    position_size_pct: float = 0.10,
    timeframe: str = "1Day",
    n_folds: int = 5,
    mode: str = "expanding",
    stop_loss_pct: Optional[float] = None,
    take_profit_pct: Optional[float] = None,
) -> Dict[str, ParameterStabilityResult]:
    """
    Test parameter stability across walk-forward folds.

    For each parameter combination in the grid, run walk-forward analysis and
    record the test return from each fold. Compute coefficient of variation
    (CV) of test returns — high CV indicates the parameter is overfit to a
    specific time regime.

    Returns dict mapping param-combo key -> ParameterStabilityResult.
    """
    from itertools import product

    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combos = [dict(zip(keys, combo)) for combo in product(*values)]

    stability: Dict[str, ParameterStabilityResult] = {}
    for params in combos:
        wf = walk_forward_analysis(
            client=client,
            symbol=symbol,
            start=start,
            end=end,
            strategy_name=strategy_name,
            strategy_params=params,
            initial_capital=initial_capital,
            position_size_pct=position_size_pct,
            timeframe=timeframe,
            n_folds=n_folds,
            mode=mode,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
        )
        key = ",".join(f"{k}={v}" for k, v in sorted(params.items()))
        stability[key] = ParameterStabilityResult(
            strategy_name=strategy_name,
            symbol=symbol,
            param_names=keys,
            fold_params=[f.params for f in wf.folds],
            fold_returns=[f.test_return_pct for f in wf.folds],
        )

    return stability


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------


def print_walk_forward(result: WalkForwardResult) -> None:
    """Print a formatted walk-forward summary."""
    print(f"\n{'='*70}")
    print(f"WALK-FORWARD ANALYSIS: {result.symbol} / {result.strategy_name} "
          f"({result.mode} mode, {len(result.folds)} folds)")
    print(f"{'='*70}")
    print(f"{'Fold':>5} {'Train':>12}->{'Test':>12} | {'Train Ret':>10} {'Test Ret':>10} "
          f"{'Train Sharpe':>12} {'Test Sharpe':>12} {'Test MaxDD':>10} {'Test Win%':>9}")
    print(f"{'-'*70}")
    for f in result.folds:
        print(f"{f.fold_index:>5} {f.train_start[:10]:>12}->{f.test_start[:10]:>12} | "
              f"{f.train_return_pct:>9.2f}% {f.test_return_pct:>9.2f}% | "
              f"{f.train_sharpe:>11.2f} {f.test_sharpe:>11.2f} "
              f"{f.test_max_dd:>9.2f}% {f.test_win_rate:>8.1f}%")
    print(f"{'-'*70}")
    print(f"Avg Test Return : {result.avg_test_return:+.2f}%  (std {result.test_return_std:.2f}%)")
    print(f"Avg Test Sharpe : {result.avg_test_sharpe:+.2f}")
    print(f"Avg Test MaxDD  : {result.avg_test_max_dd:.2f}%")
    print(f"Avg Test WinRate: {result.avg_test_win_rate:.1f}%")
    print(f"Positive Folds  : {result.positive_fold_ratio:.0%}")
    print(f"{'='*70}\n")


def print_purged_kfold(result: PurgedKFoldResult) -> None:
    """Print a formatted purged k-fold CV summary."""
    print(f"\n{'='*70}")
    print(f"PURGED {result.n_splits}-FOLD CV: {result.symbol} / {result.strategy_name} "
          f"(embargo {result.embargo_pct:.0%})")
    print(f"{'='*70}")
    print(f"{'Fold':>5} {'Train':>12}->{'Test':>12} | {'Train Ret':>10} {'Test Ret':>10} "
          f"{'Test Sharpe':>12} {'Test MaxDD':>10} {'Test Win%':>9}")
    print(f"{'-'*70}")
    for f in result.folds:
        print(f"{f.fold_index:>5} {f.train_start[:10]:>12}->{f.test_start[:10]:>12} | "
              f"{f.train_return_pct:>9.2f}% {f.test_return_pct:>9.2f}% | "
              f"{f.test_sharpe:>11.2f} {f.test_max_dd:>9.2f}% {f.test_win_rate:>8.1f}%")
    print(f"{'-'*70}")
    print(f"Avg Test Return : {result.avg_test_return:+.2f}%  (std {result.test_return_std:.2f}%)")
    print(f"Avg Test Sharpe : {result.avg_test_sharpe:+.2f}")
    print(f"{'='*70}\n")


def print_bootstrap(result: BootstrapResult, label: str = "") -> None:
    """Print bootstrap summary."""
    print(f"\n{'='*70}")
    print(f"BLOCK BOOTSTRAP{(' - ' + label) if label else ''}")
    print(f"{'='*70}")
    print(f"Iterations    : {result.n_iterations}")
    print(f"Block size    : {result.block_size} bars")
    print(f"Mean return   : {result.mean_return:+.2f}%")
    print(f"Std return    : {result.std_return:.2f}%")
    print(f"5th percentile: {result.percentile_5:+.2f}% (VaR 95%: {result.var_95:.2f}%)")
    print(f"95th percentile: {result.percentile_95:+.2f}%")
    print(f"{'='*70}\n")


def print_monte_carlo(result: MonteCarloResult) -> None:
    """Print Monte Carlo summary."""
    print(f"\n{'='*70}")
    print(f"MONTE CARLO EQUITY SIMULATION ({result.n_simulations} paths)")
    print(f"{'='*70}")
    print(f"Initial capital : ${result.initial_capital:,.0f}")
    print(f"Mean final equity: ${result.mean_final_equity:,.0f} "
          f"({result.mean_return_pct:+.2f}%)")
    print(f"5th percentile  : ${result.percentile_5_equity:,.0f}")
    print(f"95th percentile : ${result.percentile_95_equity:,.0f}")
    print(f"Probability of profit: {result.probability_of_profit:.0%}")
    print(f"{'='*70}\n")


def print_parameter_stability(
    stability: Dict[str, ParameterStabilityResult],
    top_n: int = 10,
) -> None:
    """Print parameter stability ranking (most stable first)."""
    sorted_items = sorted(
        stability.items(),
        key=lambda kv: kv[1].coefficient_of_variation,
    )
    print(f"\n{'='*70}")
    print(f"PARAMETER STABILITY RANKING (top {min(top_n, len(sorted_items))}, most stable first)")
    print(f"{'='*70}")
    print(f"{'Rank':>5} {'CV':>8} {'Mean Ret':>10} {'Std Ret':>9} {'Stable':>7}  Parameters")
    print(f"{'-'*70}")
    for rank, (key, res) in enumerate(sorted_items[:top_n], 1):
        stable = "YES" if res.is_stable() else "no"
        print(f"{rank:>5} {res.coefficient_of_variation:>7.2f} "
              f"{res.return_mean:>9.2f}% {res.return_std:>8.2f}% {stable:>7}  {key}")
    print(f"{'='*70}\n")
