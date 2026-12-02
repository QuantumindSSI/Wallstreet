#!/usr/bin/env python3
"""
Nine-Pass Iterative Backtest Validation Harness

Runs all 5 strategies across all symbols with all sampling methods,
iteratively refining parameter grids and validating out-of-sample.

Passes:
  1. Baseline sweep: all 5 strategies × all symbols × full param grid
  2. Walk-forward analysis on top strategies
  3. Purged k-fold CV on top strategies
  4. Block bootstrap robustness on top strategies
  5. Monte Carlo simulation on top strategies
  6. Parameter stability across folds
  7. Expanded parameter grids refinement
  8. Out-of-sample validation on different time window
  9. Final consolidated portfolio + CLI smoke test

Data is fetched ONCE per symbol and reused across all passes.
"""
from __future__ import annotations

import os
import sys
from itertools import product
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backtest_multi import (
    run_backtest_on_bars,
    fetch_bars_via_cli,
    STRATEGY_MAP,
    STRATEGY_PARAM_GRIDS,
    BacktestResult,
    aggregate_results,
)
from sampling import (
    walk_forward_analysis,
    purged_k_fold_cv,
    block_bootstrap,
    monte_carlo_simulation,
    parameter_stability,
    print_walk_forward,
    print_purged_kfold,
    print_bootstrap,
    print_monte_carlo,
    print_parameter_stability,
)
from alpaca_cli import AlpacaCLIClient

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SYMBOLS = ["SPY", "QLD", "TLT", "GLD", "QQQ", "IWM", "EEM", "EFA", "XLU", "XLE", "XLF"]
INITIAL_CAPITAL = 100000.0
POSITION_SIZE_PCT = 0.10
TIMEFRAME = "1Day"

# Primary validation window (recent, out-of-sample for most strategies)
PRIMARY_START = "2025-12-01"
PRIMARY_END = "2026-07-31"

# Secondary out-of-sample window (earlier, different regime)
OOS_START = "2025-06-01"
OOS_END = "2025-11-30"

RESULTS_DIR = "nine_pass_results"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ensure_dir() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)


def fetch_all_bars(client: AlpacaCLIClient,
                   symbols: List[str],
                   start: str, end: str,
                   timeframe: str = TIMEFRAME) -> Dict[str, List[Dict[str, Any]]]:
    """Fetch bars for all symbols once, return dict symbol->bars."""
    all_bars: Dict[str, List[Dict[str, Any]]] = {}
    for sym in symbols:
        try:
            bars = fetch_bars_via_cli(client, sym, start, end, timeframe=timeframe, limit=2000)
            if bars:
                all_bars[sym.upper()] = bars
                print(f"  Fetched {len(bars)} bars for {sym} [{start} to {end}]")
            else:
                print(f"  WARNING: No bars for {sym}")
        except Exception as e:
            print(f"  ERROR fetching {sym}: {e}")
    return all_bars


# ---------------------------------------------------------------------------
# Pass 1 — Baseline sweep
# ---------------------------------------------------------------------------

def run_pass1(client: AlpacaCLIClient,
              bars_dict: Dict[str, List[Dict[str, Any]]],
              start: str, end: str,
              top_n_per_symbol: int = 5) -> Tuple[
                  Dict[str, List[Tuple[str, Dict[str, Any], BacktestResult]]],
                  List[Tuple[str, str, Dict[str, Any], float]],
              ]:
    """Execute Pass 1: baseline sweep all strategies × all symbols.

    Returns per-symbol top results and a globally sorted flat list of
    (symbol, strategy_name, params, return_pct) sorted by return desc.
    """
    print("\n" + "=" * 70)
    print("PASS 1: BASELINE SWEEP — All strategies × all symbols")
    print("=" * 70)

    per_symbol_top: Dict[str, List[Tuple[str, Dict[str, Any], BacktestResult]]] = {}
    flat_all: List[Tuple[str, str, Dict[str, Any], float]] = []

    for symbol, bars in bars_dict.items():
        symbol_results: List[Tuple[str, Dict[str, Any], BacktestResult]] = []
        for strategy_name in STRATEGY_MAP:
            grid = STRATEGY_PARAM_GRIDS.get(strategy_name)
            if grid is None:
                continue
            keys = list(grid.keys())
            values = list(grid.values())
            combos = [dict(zip(keys, combo)) for combo in product(*values)]
            for params in combos:
                try:
                    result = run_backtest_on_bars(
                        bars=bars,
                        symbol=symbol,
                        strategy_name=strategy_name,
                        strategy_params=params,
                        initial_capital=INITIAL_CAPITAL / len(SYMBOLS),
                        position_size_pct=POSITION_SIZE_PCT,
                        timeframe=TIMEFRAME,
                    )
                    symbol_results.append((strategy_name, params, result))
                    flat_all.append((symbol, strategy_name, params, result.total_return_pct))
                except Exception as e:
                    print(f"    {symbol}/{strategy_name}{params}: ERROR {e}")
        symbol_results.sort(key=lambda x: x[2].total_return_pct, reverse=True)
        per_symbol_top[symbol] = symbol_results[:top_n_per_symbol]
        print(f"\n  {symbol} — top {top_n_per_symbol}:")
        for sname, params, res in symbol_results[:top_n_per_symbol]:
            print(f"    {sname} {params}: ret={res.total_return_pct:+.2f}% "
                  f"sharpe={res.sharpe_ratio:+.2f} dd={res.max_drawdown_pct:.2f}% "
                  f"trades={res.num_trades} wr={res.win_rate_pct:.0f}%")

    flat_all.sort(key=lambda x: x[3], reverse=True)
    return per_symbol_top, flat_all


# ---------------------------------------------------------------------------
# Pass 2 — Walk-forward
# ---------------------------------------------------------------------------

def run_pass2(client: AlpacaCLIClient,
              bars_dict: Dict[str, List[Dict[str, Any]]],
              start: str, end: str,
              top_strategies: List[Tuple[str, str, Dict[str, Any]]]) -> None:
    """Pass 2: Walk-forward analysis on top strategies."""
    print("\n" + "=" * 70)
    print("PASS 2: WALK-FORWARD ANALYSIS on top strategies")
    print("=" * 70)

    for symbol, strategy_name, params in top_strategies:
        bars = bars_dict[symbol]
        try:
            wf = walk_forward_analysis(
                client=client, symbol=symbol, start=start, end=end,
                strategy_name=strategy_name, strategy_params=params,
                initial_capital=INITIAL_CAPITAL / len(SYMBOLS),
                position_size_pct=POSITION_SIZE_PCT,
                timeframe=TIMEFRAME, n_folds=5, mode="expanding",
            )
            print_walk_forward(wf)
        except Exception as e:
            print(f"  {symbol}/{strategy_name} walk-forward ERROR: {e}")


# ---------------------------------------------------------------------------
# Pass 3 — Purged k-fold CV
# ---------------------------------------------------------------------------

def run_pass3(client: AlpacaCLIClient,
              bars_dict: Dict[str, List[Dict[str, Any]]],
              start: str, end: str,
              top_strategies: List[Tuple[str, str, Dict[str, Any]]]) -> None:
    """Pass 3: Purged k-fold CV on top strategies."""
    print("\n" + "=" * 70)
    print("PASS 3: PURGED K-FOLD CV on top strategies")
    print("=" * 70)

    for symbol, strategy_name, params in top_strategies:
        try:
            pk = purged_k_fold_cv(
                client=client, symbol=symbol, start=start, end=end,
                strategy_name=strategy_name, strategy_params=params,
                initial_capital=INITIAL_CAPITAL / len(SYMBOLS),
                position_size_pct=POSITION_SIZE_PCT,
                timeframe=TIMEFRAME, n_splits=5, embargo_pct=0.05,
            )
            print_purged_kfold(pk)
        except Exception as e:
            print(f"  {symbol}/{strategy_name} purged k-fold ERROR: {e}")


# ---------------------------------------------------------------------------
# Pass 4 — Block bootstrap
# ---------------------------------------------------------------------------

def run_pass4(client: AlpacaCLIClient,
              bars_dict: Dict[str, List[Dict[str, Any]]],
              start: str, end: str,
              top_strategies: List[Tuple[str, str, Dict[str, Any]]]) -> None:
    """Pass 4: Block bootstrap on top strategies."""
    print("\n" + "=" * 70)
    print("PASS 4: BLOCK BOOTSTRAP on top strategies")
    print("=" * 70)

    for symbol, strategy_name, params in top_strategies:
        bars = bars_dict[symbol]
        try:
            bs = block_bootstrap(
                bars=bars, strategy_name=strategy_name, strategy_params=params,
                initial_capital=INITIAL_CAPITAL / len(SYMBOLS),
                position_size_pct=POSITION_SIZE_PCT,
                timeframe=TIMEFRAME, n_iterations=200,
            )
            print_bootstrap(bs, f"{symbol} {strategy_name}")
        except Exception as e:
            print(f"  {symbol}/{strategy_name} bootstrap ERROR: {e}")


# ---------------------------------------------------------------------------
# Pass 5 — Monte Carlo
# ---------------------------------------------------------------------------

def run_pass5(client: AlpacaCLIClient,
              bars_dict: Dict[str, List[Dict[str, Any]]],
              start: str, end: str,
              top_strategies: List[Tuple[str, str, Dict[str, Any]]]) -> None:
    """Pass 5: Monte Carlo simulation on top strategies."""
    print("\n" + "=" * 70)
    print("PASS 5: MONTE CARLO SIMULATION on top strategies")
    print("=" * 70)

    for symbol, strategy_name, params in top_strategies:
        bars = bars_dict[symbol]
        try:
            base = run_backtest_on_bars(
                bars=bars, symbol=symbol, strategy_name=strategy_name,
                strategy_params=params, initial_capital=INITIAL_CAPITAL / len(SYMBOLS),
                position_size_pct=POSITION_SIZE_PCT, timeframe=TIMEFRAME,
            )
            mc = monte_carlo_simulation(
                base.daily_returns, initial_capital=INITIAL_CAPITAL / len(SYMBOLS),
                n_simulations=1000,
            )
            print_monte_carlo(mc)
        except Exception as e:
            print(f"  {symbol}/{strategy_name} Monte Carlo ERROR: {e}")


# ---------------------------------------------------------------------------
# Pass 6 — Parameter stability
# ---------------------------------------------------------------------------

def run_pass6(client: AlpacaCLIClient,
              bars_dict: Dict[str, List[Dict[str, Any]]],
              start: str, end: str,
              top_strategies: List[Tuple[str, str, Dict[str, Any]]]) -> None:
    """Pass 6: Parameter stability across folds."""
    print("\n" + "=" * 70)
    print("PASS 6: PARAMETER STABILITY across folds")
    print("=" * 70)

    for symbol, strategy_name, params in top_strategies[:5]:
        refined_grid: Dict[str, List[Any]] = {}
        for k, v in params.items():
            if isinstance(v, int):
                refined_grid[k] = [max(1, v - 5), v, v + 5]
            elif isinstance(v, float):
                refined_grid[k] = [round(max(0.001, v - 0.005), 4), v, round(v + 0.005, 4)]
            else:
                refined_grid[k] = [v]

        try:
            stab = parameter_stability(
                client=client, symbol=symbol, start=start, end=end,
                strategy_name=strategy_name, param_grid=refined_grid,
                initial_capital=INITIAL_CAPITAL / len(SYMBOLS),
                position_size_pct=POSITION_SIZE_PCT,
                timeframe=TIMEFRAME, n_folds=3, mode="expanding",
            )
            print_parameter_stability(stab, top_n=5)
        except Exception as e:
            print(f"  {symbol}/{strategy_name} stability ERROR: {e}")


# ---------------------------------------------------------------------------
# Pass 7 — Expanded parameter grids
# ---------------------------------------------------------------------------

def run_pass7(client: AlpacaCLIClient,
              bars_dict: Dict[str, List[Dict[str, Any]]],
              start: str, end: str,
              top_strategies: List[Tuple[str, str, Dict[str, Any]]]) -> None:
    """Pass 7: Expanded parameter grids refinement."""
    print("\n" + "=" * 70)
    print("PASS 7: EXPANDED PARAMETER GRIDS refinement")
    print("=" * 70)

    expanded_grids = {
        "sma_momentum": {
            "lookback": [5, 10, 15, 20, 30, 50],
            "threshold_pct": [0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04],
        },
        "mean_reversion": {
            "lookback": [10, 20, 30, 50, 75],
            "entry_z": [1.0, 1.5, 2.0, 2.5, 3.0],
            "exit_z": [0.0, 0.25, 0.5, 0.75, 1.0],
        },
        "rsi": {
            "period": [7, 10, 14, 21, 28],
            "oversold": [20.0, 25.0, 30.0, 35.0, 40.0],
            "overbought": [60.0, 65.0, 70.0, 75.0, 80.0],
        },
        "dual_ma": {
            "fast": [5, 10, 15, 20, 25],
            "slow": [20, 30, 50, 75, 100],
        },
        "bollinger": {
            "lookback": [10, 15, 20, 30, 50],
            "num_std": [1.5, 1.75, 2.0, 2.25, 2.5],
        },
    }

    for symbol, strategy_name, _base_params in top_strategies[:3]:
        if strategy_name not in expanded_grids:
            continue
        grid = expanded_grids[strategy_name]
        bars = bars_dict[symbol]
        keys = list(grid.keys())
        values = list(grid.values())
        combos = [dict(zip(keys, combo)) for combo in product(*values)]

        results = []
        for params in combos:
            try:
                result = run_backtest_on_bars(
                    bars=bars, symbol=symbol, strategy_name=strategy_name,
                    strategy_params=params, initial_capital=INITIAL_CAPITAL / len(SYMBOLS),
                    position_size_pct=POSITION_SIZE_PCT, timeframe=TIMEFRAME,
                )
                results.append((params, result))
            except Exception:
                pass
        results.sort(key=lambda x: x[1].total_return_pct, reverse=True)
        print(f"\n  {symbol} / {strategy_name} — expanded sweep top 5:")
        for params, res in results[:5]:
            print(f"    {params}: ret={res.total_return_pct:+.2f}% "
                  f"sharpe={res.sharpe_ratio:+.2f} dd={res.max_drawdown_pct:.2f}% "
                  f"trades={res.num_trades} wr={res.win_rate_pct:.0f}%")


# ---------------------------------------------------------------------------
# Pass 8 — Out-of-sample validation
# ---------------------------------------------------------------------------

def run_pass8(client: AlpacaCLIClient,
              bars_dict_oos: Dict[str, List[Dict[str, Any]]],
              oos_start: str, oos_end: str,
              top_strategies: List[Tuple[str, str, Dict[str, Any]]]) -> None:
    """Pass 8: Out-of-sample validation on different time window."""
    print("\n" + "=" * 70)
    print("PASS 8: OUT-OF-SAMPLE validation (different time window)")
    print("=" * 70)

    for symbol, strategy_name, params in top_strategies[:5]:
        bars = bars_dict_oos.get(symbol)
        if not bars:
            print(f"  {symbol}: no OOS data, skipping")
            continue
        try:
            result = run_backtest_on_bars(
                bars=bars, symbol=symbol, strategy_name=strategy_name,
                strategy_params=params, initial_capital=INITIAL_CAPITAL / len(SYMBOLS),
                position_size_pct=POSITION_SIZE_PCT, timeframe=TIMEFRAME,
            )
            print(f"  {symbol} / {strategy_name} {params}: "
                  f"OOS ret={result.total_return_pct:+.2f}% "
                  f"sharpe={result.sharpe_ratio:+.2f} dd={result.max_drawdown_pct:.2f}% "
                  f"trades={result.num_trades} wr={result.win_rate_pct:.0f}%")
        except Exception as e:
            print(f"  {symbol}/{strategy_name} OOS ERROR: {e}")


# ---------------------------------------------------------------------------
# Pass 9 — Final consolidated portfolio + CLI smoke test
# ---------------------------------------------------------------------------

def run_pass9(client: AlpacaCLIClient,
              bars_dict: Dict[str, List[Dict[str, Any]]],
              start: str, end: str,
              top_strategies: List[Tuple[str, str, Dict[str, Any]]]) -> None:
    """Pass 9: Final consolidated portfolio + CLI smoke test."""
    print("\n" + "=" * 70)
    print("PASS 9: FINAL CONSOLIDATED PORTFOLIO")
    print("=" * 70)

    results: Dict[str, BacktestResult] = {}
    total_invested = 0.0
    n = len(top_strategies[:10]) or 1
    per_strat_capital = INITIAL_CAPITAL / n
    for symbol, strategy_name, params in top_strategies[:10]:
        bars = bars_dict[symbol]
        try:
            result = run_backtest_on_bars(
                bars=bars, symbol=symbol, strategy_name=strategy_name,
                strategy_params=params, initial_capital=per_strat_capital,
                position_size_pct=POSITION_SIZE_PCT, timeframe=TIMEFRAME,
            )
            results[f"{symbol}:{strategy_name}"] = result
            total_invested += per_strat_capital
        except Exception as e:
            print(f"  {symbol}/{strategy_name} portfolio ERROR: {e}")

    if results:
        agg = aggregate_results(results, total_invested)
        print(f"\n  Consolidated portfolio ({len(results)} strategies):")
        print(f"    Initial capital: ${agg['initial_capital']:,.2f}")
        print(f"    Final capital:   ${agg['final_capital']:,.2f}")
        print(f"    Total return:    {agg['total_return_pct']:+.2f}% (${agg['total_return_dollars']:+,.2f})")
        print(f"    Avg Sharpe:      {agg['avg_sharpe_ratio']:+.2f}")
        print(f"    Max Drawdown:    {agg['max_drawdown_pct']:.2f}%")
        print(f"    Total trades:    {agg['total_trades']}")
        print(f"    Win rate:        {agg['overall_win_rate_pct']:.1f}%")

    # CLI smoke test
    print(f"\n  CLI smoke test: backtest run XLE --start {start} --end {end}")
    try:
        from cli import cli
        from click.testing import CliRunner
        runner = CliRunner()
        result = runner.invoke(cli, [
            "backtest", "run", "XLE",
            "--start", start, "--end", end,
            "--capital", "100000", "--timeframe", "1d",
        ])
        print(f"  CLI exit code: {result.exit_code}")
        if result.output:
            for line in result.output.splitlines()[-8:]:
                print(f"    {line}")
    except Exception as e:
        print(f"  CLI smoke test ERROR: {e}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ensure_dir()
    client = AlpacaCLIClient(paper=True)

    print(f"\n{'='*70}")
    print("NINE-PASS ITERATIVE BACKTEST VALIDATION")
    print(f"{'='*70}")
    print(f"Symbols: {SYMBOLS}")
    print(f"Primary window: {PRIMARY_START} to {PRIMARY_END}")
    print(f"OOS window:     {OOS_START} to {OOS_END}")
    print(f"Strategies: {list(STRATEGY_MAP.keys())}")
    print(f"Initial capital: ${INITIAL_CAPITAL:,.0f}")

    # Fetch data once for primary window
    print("\nFetching primary window data (once, reused across all passes)...")
    bars_primary = fetch_all_bars(client, SYMBOLS, PRIMARY_START, PRIMARY_END)

    # Fetch data once for OOS window
    print("\nFetching OOS window data (once)...")
    bars_oos = fetch_all_bars(client, SYMBOLS, OOS_START, OOS_END)

    # Pass 1: Baseline sweep
    per_symbol_top, flat_all = run_pass1(client, bars_primary, PRIMARY_START, PRIMARY_END)

    # Build global top strategies list from flat_all (already sorted by return desc)
    all_top_sorted = [(s, sn, p) for s, sn, p, _ret in flat_all[:10]]

    print(f"\n  Global top {len(all_top_sorted)} strategies selected for passes 2-8.")
    for s, sn, p in all_top_sorted:
        print(f"    {s} / {sn} {p}")

    # Passes 2-8 on top strategies
    run_pass2(client, bars_primary, PRIMARY_START, PRIMARY_END, all_top_sorted)
    run_pass3(client, bars_primary, PRIMARY_START, PRIMARY_END, all_top_sorted)
    run_pass4(client, bars_primary, PRIMARY_START, PRIMARY_END, all_top_sorted)
    run_pass5(client, bars_primary, PRIMARY_START, PRIMARY_END, all_top_sorted)
    run_pass6(client, bars_primary, PRIMARY_START, PRIMARY_END, all_top_sorted)
    run_pass7(client, bars_primary, PRIMARY_START, PRIMARY_END, all_top_sorted)
    run_pass8(client, bars_oos, OOS_START, OOS_END, all_top_sorted)

    # Pass 9
    run_pass9(client, bars_primary, PRIMARY_START, PRIMARY_END, all_top_sorted)

    print(f"\n{'='*70}")
    print("NINE-PASS VALIDATION COMPLETE")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
