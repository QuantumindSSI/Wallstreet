#!/usr/bin/env python3
"""
Technical Analysis Strategies - OpenBB Revenue Strategies v2

Adds rule-based technical strategies to the systematic execution pipeline.
Each strategy fetches daily OHLCV via OpenBB (nasdaq.equity.historical /
nasdaq.etf.historical), computes indicators, and returns:

    {'strategy': NAME, 'positions': {symbol: weight}, 'data_sources': [...], ...}
from datetime import datetime
import json

from openbb import obb
gross exposure to max_gross_exposure, so cross-strategy allocation is controlled
by STRATEGY_WEIGHTS_* env vars and intra-strategy allocation by relative weight.

All tickers are Alpaca-available ETFs (no futures, no delisted symbols).
"""
from datetime import datetime

from openbb import obb
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Universe — Alpaca-available liquid ETFs across asset classes
# ---------------------------------------------------------------------------
TECH_UNIVERSE: List[str] = [
    # US equity
    'SPY', 'QQQ', 'IWM', 'DIA',
    # International
    'EFA', 'EEM', 'VXUS',
    # Bonds / credit
    'TLT', 'IEF', 'SHY', 'BIL', 'LQD', 'HYG',
    # Commodities
    'GLD', 'SLV', 'USO', 'UNG',
    # Sectors
    'XLE', 'XLF', 'XLK', 'XLV', 'XLI', 'XLB', 'XLU', 'XLP', 'XLC', 'XLRE', 'XLY',
    # Real estate / crypto proxies
    'IYR', 'IBIT', 'FBTC',
]

# Risk budget per position (fraction of portfolio per 1-ATR move).  ATR-based
# equal-risk sizing keeps position risk consistent across volatile / quiet names.
RISK_PCT: float = 0.01      # 1% of portfolio per ATR stop
MAX_POSITION_WEIGHT: float = 0.10   # hard cap per name



# Cache OHLCV so all 4 strategies share fetched data (avoids 120 OpenBB calls)
_OHLCV_CACHE: Dict[str, pd.DataFrame] = {}


# Data helpers
# ---------------------------------------------------------------------------

def safe_fetch(func, *args, **kwargs) -> pd.DataFrame:
    """Safely fetch data, return empty DataFrame on error."""
    try:
        result = func(*args, **kwargs)
        return result.to_dataframe()
    except Exception:
        return pd.DataFrame()

def _fetch_daily(symbol: str, limit: int = 252) -> pd.DataFrame:
    """Fetch daily OHLCV for a symbol (cached across strategies)."""
    if symbol in _OHLCV_CACHE:
        return _OHLCV_CACHE[symbol]
    df = safe_fetch(obb.nasdaq.equity.historical, symbol, limit=limit)
    if df.empty:
        df = safe_fetch(obb.nasdaq.etf.historical, symbol, limit=limit)
    if df.empty:
        return pd.DataFrame()
    df = df.rename(columns=str.lower)
    required = {'open', 'high', 'low', 'close', 'volume'}
    if not required.issubset(set(df.columns)):
        return pd.DataFrame()
    _OHLCV_CACHE[symbol] = df.sort_index()
    return _OHLCV_CACHE[symbol]



def _indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the technical indicator set used by all strategies."""
    df = df.copy()
    close = df['close']
    high = df['high']
    low = df['low']
    vol = df['volume']

    # Returns
    df['ret_1d'] = close.pct_change()
    df['ret_20d'] = close.pct_change(20)
    df['ret_60d'] = close.pct_change(60)

    # SMAs
    for w in (10, 20, 50, 200):
        df[f'sma_{w}'] = close.rolling(w).mean()

    # RSI(14)
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df['rsi_14'] = 100 - (100 / (1 + rs))

    # MACD(12,26,9)
    exp1 = close.ewm(span=12, adjust=False).mean()
    exp2 = close.ewm(span=26, adjust=False).mean()
    df['macd'] = exp1 - exp2
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']

    # Bollinger Bands(20, 2)
    df['bb_mid'] = close.rolling(20).mean()
    df['bb_std'] = close.rolling(20).std()
    df['bb_upper'] = df['bb_mid'] + 2 * df['bb_std']
    df['bb_lower'] = df['bb_mid'] - 2 * df['bb_std']
    df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_mid'].replace(0, np.nan)

    # ATR(14)
    tr = np.maximum(
        high - low,
        np.maximum(abs(high - close.shift(1)), abs(low - close.shift(1))),
    )
    df['atr_14'] = tr.rolling(14).mean()

    # Donchian(20)
    df['donch_high'] = high.rolling(20).max()
    df['donch_low'] = low.rolling(20).min()

    # Volume
    df['vol_ma20'] = vol.rolling(20).mean()
    df['vol_ratio'] = vol / df['vol_ma20'].replace(0, np.nan)

    return df


def _atr_weight(price: float, atr: float) -> float:
    """Equal-risk weight: 1-ATR move = RISK_PCT of portfolio. Capped."""
    if atr <= 0 or price <= 0:
        return 0.0
    w = RISK_PCT * price / atr
    return min(w, MAX_POSITION_WEIGHT)


def _normalize(positions: Dict[str, float], target_gross: float = 1.0) -> Dict[str, float]:
    """Scale positions so sum(|weight|) = target_gross."""
    gross = sum(abs(v) for v in positions.values())
    if gross <= 0:
        return positions
    scale = target_gross / gross
    return {k: round(v * scale, 4) for k, v in positions.items()}


# ---------------------------------------------------------------------------
# Strategy 1 — Mean Reversion (RSI + Bollinger Bands)
# Long: RSI < 30 AND close below lower BB (oversold snapback)
# Short: RSI > 70 AND close above upper BB (overbought fade)
# ---------------------------------------------------------------------------
def strategy_technical_mean_reversion() -> Dict:
    """Mean reversion: buy oversold, sell overbought (RSI + Bollinger Bands)."""
    positions: Dict[str, float] = {}
    for symbol in TECH_UNIVERSE:
        df = _fetch_daily(symbol)
        if len(df) < 60:
            continue
        df = _indicators(df)
        cur = df.iloc[-1]
        prev = df.iloc[-2]

        price = float(cur['close'])
        rsi = float(cur['rsi_14'])
        atr = float(cur['atr_14'])

        signal = 0.0
        # Long: RSI oversold AND price below lower band, confirm with prior close still below band
        if (rsi < 30 and float(cur['close']) < float(cur['bb_lower'])
                and float(prev['close']) < float(prev['bb_lower'])):
            signal = 1.0
        # Short: RSI overbought AND price above upper band
        elif (rsi > 70 and float(cur['close']) > float(cur['bb_upper'])
              and float(prev['close']) > float(prev['bb_upper'])):
            signal = -1.0

        if signal != 0.0:
            positions[symbol] = signal * _atr_weight(price, atr)

    return {
        'strategy': 'TECHNICAL_MEAN_REVERSION',
        'positions': _normalize(positions),
        'signal_type': 'mean_reversion',
        'data_sources': ['OpenBB NASDAQ equity/etf daily'],
        'rebalance': 'Daily',
        'horizon': '1-10 days',
        'universe': TECH_UNIVERSE,
    }


# ---------------------------------------------------------------------------
# Strategy 2 — Trend Following (Dual SMA + MACD)
# Long: close > SMA50 > SMA200 AND MACD hist > 0 (bullish alignment)
# Short: close < SMA50 < SMA200 AND MACD hist < 0 (bearish alignment)
# ---------------------------------------------------------------------------
def strategy_technical_trend_follow() -> Dict:
    """Trend following: trade in direction of SMA/MACD alignment."""
    positions: Dict[str, float] = {}
    for symbol in TECH_UNIVERSE:
        df = _fetch_daily(symbol)
        if len(df) < 210:
            continue
        df = _indicators(df)
        cur = df.iloc[-1]
        prev = df.iloc[-2]

        price = float(cur['close'])
        atr = float(cur['atr_14'])
        sma50 = float(cur['sma_50'])
        sma200 = float(cur['sma_200'])
        macd_hist = float(cur['macd_hist'])

        signal = 0.0
        # Long: price above rising SMA stack, MACD histogram positive
        if (price > sma50 > sma200 and macd_hist > 0
                and float(prev['macd_hist']) < macd_hist):
            signal = 1.0
        # Short: price below falling SMA stack, MACD histogram negative
        elif (price < sma50 < sma200 and macd_hist < 0
              and float(prev['macd_hist']) > macd_hist):
            signal = -1.0

        if signal != 0.0:
            positions[symbol] = signal * _atr_weight(price, atr)

    return {
        'strategy': 'TECHNICAL_TREND_FOLLOW',
        'positions': _normalize(positions),
        'signal_type': 'trend_follow',
        'data_sources': ['OpenBB NASDAQ equity/etf daily'],
        'rebalance': 'Daily',
        'horizon': '2-6 weeks',
        'universe': TECH_UNIVERSE,
    }


# ---------------------------------------------------------------------------
# Strategy 3 — Breakout (Donchian Channel + Volume)
# Long: close breaks above 20-day high on volume > 1.5x avg
# Short: close breaks below 20-day low on volume > 1.5x avg
# ---------------------------------------------------------------------------
def strategy_technical_breakout() -> Dict:
    """Donchian breakout: buy new 20-day highs, sell new 20-day lows (volume-confirmed)."""
    positions: Dict[str, float] = {}
    for symbol in TECH_UNIVERSE:
        df = _fetch_daily(symbol)
        if len(df) < 40:
            continue
        df = _indicators(df)
        cur = df.iloc[-1]
        prev = df.iloc[-2]

        price = float(cur['close'])
        atr = float(cur['atr_14'])
        vol_ratio = float(cur['vol_ratio'])

        signal = 0.0
        # Long breakout: close above prior Donchian high, volume confirmed
        if (price > float(prev['donch_high']) and vol_ratio > 1.5):
            signal = 1.0
        # Short breakdown: close below prior Donchian low, volume confirmed
        elif (price < float(prev['donch_low']) and vol_ratio > 1.5):
            signal = -1.0

        if signal != 0.0:
            positions[symbol] = signal * _atr_weight(price, atr)

    return {
        'strategy': 'TECHNICAL_BREAKOUT',
        'positions': _normalize(positions),
        'signal_type': 'breakout',
        'data_sources': ['OpenBB NASDAQ equity/etf daily'],
        'rebalance': 'Daily',
        'horizon': '3-15 days',
        'universe': TECH_UNIVERSE,
    }


# ---------------------------------------------------------------------------
# Strategy 4 — Momentum (Rate of Change + RSI filter)
# Long: 60-day ROC > 0 AND RSI in [50, 70] (strong but not extended)
# Short: 60-day ROC < 0 AND RSI in [30, 50] (weak but not oversold)
# ---------------------------------------------------------------------------
def strategy_technical_momentum() -> Dict:
    """Momentum: trade the persistent trend, filtered by RSI zone."""
    positions: Dict[str, float] = {}
    for symbol in TECH_UNIVERSE:
        df = _fetch_daily(symbol)
        if len(df) < 70:
            continue
        df = _indicators(df)
        cur = df.iloc[-1]

        price = float(cur['close'])
        atr = float(cur['atr_14'])
        roc60 = float(cur['ret_60d'])
        rsi = float(cur['rsi_14'])

        signal = 0.0
        # Long momentum: positive 60d ROC, RSI in healthy long zone
        if roc60 > 0 and 50 <= rsi <= 70:
            signal = 1.0
        # Short momentum: negative 60d ROC, RSI in weak zone
        elif roc60 < 0 and 30 <= rsi <= 50:
            signal = -1.0

        if signal != 0.0:
            positions[symbol] = signal * _atr_weight(price, atr)

    return {
        'strategy': 'TECHNICAL_MOMENTUM',
        'positions': _normalize(positions),
        'signal_type': 'momentum',
        'data_sources': ['OpenBB NASDAQ equity/etf daily'],
        'rebalance': 'Daily',
        'horizon': '1-4 weeks',
        'universe': TECH_UNIVERSE,
    }


# ---------------------------------------------------------------------------
# Master runner — all technical strategies
# ---------------------------------------------------------------------------
def run_technical_strategies() -> Dict:
    """Run all technical strategies and return combined results."""
    strategies = {
        'TECHNICAL_MEAN_REVERSION': strategy_technical_mean_reversion,
        'TECHNICAL_TREND_FOLLOW': strategy_technical_trend_follow,
        'TECHNICAL_BREAKOUT': strategy_technical_breakout,
        'TECHNICAL_MOMENTUM': strategy_technical_momentum,
    }

    all_results: Dict = {}
    combined: Dict[str, float] = {}

    print('=' * 80)
    print('TECHNICAL ANALYSIS STRATEGIES - SYSTEMATIC EXECUTION')
    print('=' * 80)
    print(f'Timestamp: {datetime.now().isoformat()}')
    print('=' * 80)

    for name, func in strategies.items():
        print(f'\n📊 {name}...')
        try:
            result = func()
            all_results[name] = result
            positions = result.get('positions', {})
            for k, v in positions.items():
                combined[k] = combined.get(k, 0) + v
            print(f'   ✅ Done — {len(positions)} positions')
        except Exception as e:
            all_results[name] = {'error': str(e)[:200]}
            print(f'   ❌ Error: {e[:100]}')

    if combined:
        total = sum(abs(v) for v in combined.values())
        if total > 0:
            combined = {k: round(v / total, 4) for k, v in combined.items()}

    all_results['COMBINED_PORTFOLIO'] = combined
    all_results['META'] = {
        'timestamp': datetime.now().isoformat(),
        'strategies': len([k for k in all_results if k not in ('COMBINED_PORTFOLIO', 'META')]),
        'positions': len(combined),
        'universe_size': len(TECH_UNIVERSE),
        'top_10': dict(sorted(combined.items(), key=lambda x: abs(x[1]), reverse=True)[:10]),
    }
    return all_results


def print_summary(results: Dict):
    """Print formatted technical strategy summary."""
    print("\n" + "=" * 80)
    print("TECHNICAL STRATEGIES - COMBINED PORTFOLIO (Normalized)")
    print("=" * 80)
    portfolio = results.get('COMBINED_PORTFOLIO', {})
    if portfolio:
        for ticker, wt in sorted(portfolio.items(), key=lambda x: abs(x[1]), reverse=True):
            print(f"  {ticker:8s} | {'LONG' if wt > 0 else 'SHORT':5s} | {abs(wt) * 100:6.2f}%")
    else:
        print("  No positions")

    print("\n" + "=" * 80)
    print("STRATEGY SUMMARY")
    print("=" * 80)
    for name, result in results.items():
        if name in ('COMBINED_PORTFOLIO', 'META'):
            continue
        if isinstance(result, dict) and 'error' not in result:
            n_pos = len(result.get('positions', {}))
            print(f"  ✅ {name} ({n_pos} positions)")
        else:
            err = result.get('error', 'OK') if isinstance(result, dict) else 'OK'
            print(f"  ❌ {name}: {str(err)[:60]}")


if __name__ == '__main__':
    results = run_technical_strategies()
    print_summary(results)
    outfile = f"logs/technical_strategies_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    import os
    os.makedirs('logs', exist_ok=True)
    import json
    with open(outfile, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n💾 Saved: {outfile}")
