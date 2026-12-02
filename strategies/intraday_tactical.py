#!/usr/bin/env python3
"""
Intraday Tactical Trading Module
Scans for volatile trading opportunities during market hours.
Runs every 5 minutes during market hours (9:30 AM - 4:00 PM ET / 1:30 PM - 9:00 PM GMT).
"""

import os
import sys
import json
import logging
import asyncio
from datetime import datetime, timedelta, time as dt_time
import time
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from enum import Enum
import warnings
warnings.filterwarnings('ignore')
from alpaca.data import DataFeed
import numpy as np
import pandas as pd
import requests

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockQuotesRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.live import StockDataStream
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading import Order
from alpaca.common.exceptions import APIError

# Add parent directory for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    handlers=[
        logging.FileHandler(f'logs/intraday_tactical_{datetime.now().strftime("%Y%m%d")}.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class IntradayConfig:
    """Configuration for intraday tactical trading."""
    market_open: dt_time = dt_time(9, 30)      # 9:30 AM ET
    market_close: dt_time = dt_time(16, 0)     # 4:00 PM ET
    pre_market_start: dt_time = dt_time(9, 0)  # Pre-market scanning

    
    # Scanning
    scan_interval_minutes: int = 5       # Scan every 5 minutes
    watchlist: List[str] = None          # Symbols to watch
    
    # Risk management
    max_position_size_pct: float = 0.02  # 2% per trade
    max_daily_loss_pct: float = 0.03     # 3% daily loss limit
    max_concurrent_positions: int = 5    # Max concurrent tactical positions
    atr_stop_multiple: float = 1.5       # ATR stop multiple
    atr_target_multiple: float = 3.0     # ATR target multiple
    min_volume_ratio: float = 2.0        # Min volume vs 20-day avg
    
    # Alerting
    min_signal_score: int = 70           # Min signal score to alert
    alert_channels: List[str] = None     # ['telegram', 'discord', 'email']
    
    # Execution
    dry_run: bool = True                 # Set False for live
    use_limit_orders: bool = True        # Use limit orders
    limit_offset_bps: int = 5            # Limit price offset in bps
    
    def __post_init__(self):
        if self.watchlist is None:
            self.watchlist = [
                'SPY', 'QQQ', 'IWM', 'GLD', 'TLT', 'XLE', 'XLF', 'XLK', 'XLV', 'XLI',
                'NVDA', 'AAPL', 'MSFT', 'AMZN', 'META', 'TSLA', 'GLD', 'GDX', 'TLT',
                'XOP', 'XME', 'XBI', 'ARKK', 'ARKG', 'SMH', 'SOXX', 'IBIT', 'MSTR'
            ]
        if self.alert_channels is None:
            self.alert_channels = ['log']


# =============================================================================
# DATA STRUCTURES
# =============================================================================

class SignalType(Enum):
    ORB_LONG = "ORB_LONG"
    ORB_SHORT = "ORB_SHORT"
    VWAP_RECLAIM = "VWAP_RECLAIM"
    VWAP_REJECT = "VWAP_REJECT"
    VOLUME_SPIKE_LONG = "VOLUME_SPIKE_LONG"
    VOLUME_SPIKE_SHORT = "VOLUME_SPIKE_SHORT"
    VWAP_BAND_TOUCH = "VWAP_BAND_TOUCH"
    VWAP_SLOPE_SHIFT = "VWAP_SLOPE_SHIFT"
    VOLATILITY_BREAKOUT = "VOLATILITY_BREAKOUT"
    RSI_DIVERGENCE = "RSI_DIVERGENCE"
    MACD_CROSSOVER = "MACD_CROSSOVER"
    BOLLINGER_SQUEEZE = "BOLLINGER_SQUEEZE"


@dataclass
class Signal:
    """Intraday trading signal."""
    symbol: str
    signal_type: SignalType
    direction: str          # LONG / SHORT
    score: int              # 0-100
    price: float
    timestamp: datetime
    
    # Entry/Exit
    entry_price: float
    stop_price: float
    target_price: float
    
    # Risk
    position_size_pct: float
    risk_reward_ratio: float
    atr: float
    
    # Metadata
    reasoning: List[str]
    indicators: Dict[str, float]
    timeframe: str
    expires_at: datetime
    
    # Execution
    executed: bool = False
    order_id: Optional[str] = None
    filled_price: Optional[float] = None


@dataclass
class MarketData:
    """Container for market data."""
    symbol: str
    bars_1m: pd.DataFrame
    bars_5m: pd.DataFrame
    bars_15m: pd.DataFrame
    current_price: float
    current_volume: int
    vwap: float
    atr: float


# =============================================================================
# TECHNICAL ANALYSIS ENGINE
# =============================================================================

class TechnicalAnalyzer:
    """Technical analysis for intraday signals."""
    
    def __init__(self, config: IntradayConfig):
        self.config = config
    
    def compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute all technical indicators."""
        df = df.copy()
        
        # Basic
        df['typical'] = (df['high'] + df['low'] + df['close']) / 3
        df['hlc3'] = (df['high'] + df['low'] + df['close']) / 3
        
        # VWAP
        df['vwap'] = (df['typical'] * df['volume']).cumsum() / df['volume'].cumsum().replace(0, np.nan)
        
        # VWAP Bands (1σ, 2σ)
        df['vwap_std'] = df['close'].rolling(20).std()
        df['vwap_upper_1'] = df['vwap'] + df['vwap_std']
        df['vwap_lower_1'] = df['vwap'] - df['vwap_std']
        df['vwap_upper_2'] = df['vwap'] + 2 * df['vwap_std']
        df['vwap_lower_2'] = df['vwap'] - 2 * df['vwap_std']
        
        # VWAP Slope
        df['vwap_slope'] = df['vwap'].diff(5)
        
        # ATR
        df['tr'] = np.maximum(
            df['high'] - df['low'],
            np.maximum(
                abs(df['high'] - df['close'].shift(1)),
                abs(df['low'] - df['close'].shift(1))
            )
        )
        df['atr'] = df['tr'].rolling(14).mean()
        
        # RSI
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # MACD
        exp1 = df['close'].ewm(span=12, adjust=False).mean()
        exp2 = df['close'].ewm(span=26, adjust=False).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # Bollinger Bands
        df['bb_mid'] = df['close'].rolling(20).mean()
        df['bb_std'] = df['close'].rolling(20).std()
        df['bb_upper'] = df['bb_mid'] + 2 * df['bb_std']
        df['bb_lower'] = df['bb_mid'] - 2 * df['bb_std']
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_mid']
        
        # Volume
        df['vol_avg_20'] = df['volume'].rolling(20).mean()
        df['vol_ratio'] = df['volume'] / df['vol_avg_20'].replace(0, np.nan)
        
        # ORB levels (9:30-9:45 AM ET = first 3 5-min bars)
        df['orb_high'] = df['high'].rolling(3).max().shift(1)
        df['orb_low'] = df['low'].rolling(3).min().shift(1)
        
        # RSI Divergence
        df['rsi_div_bull'] = (df['close'] < df['close'].shift(1)) & (df['rsi'] > df['rsi'].shift(1))
        df['rsi_div_bear'] = (df['close'] > df['close'].shift(1)) & (df['rsi'] < df['rsi'].shift(1))
        
        return df
    
    def detect_signals(self, symbol: str, market_data: MarketData) -> List[Signal]:
        """Detect all signals for a symbol."""
        signals = []
        df_5m = market_data.bars_5m
        df_15m = market_data.bars_15m
        
        if len(df_5m) < 50:
            return signals
        
        # Compute indicators
        df_5m = self.compute_indicators(df_5m)
        df_15m = self.compute_indicators(df_15m)
        
        current = df_5m.iloc[-1]
        prev = df_5m.iloc[-2]
        current_price = market_data.current_price
        current_volume = market_data.current_volume
        atr = market_data.atr
        
        if atr <= 0 or np.isnan(atr):
            return signals
        
        # ============================================================
        # 1. OPENING RANGE BREAKOUT (ORB) - 9:30-9:45 AM ET
        # ============================================================
        if not pd.isna(current.get('orb_high')) and not pd.isna(current.get('orb_low')):
            orb_high = current['orb_high']
            orb_low = current['orb_low']
            vol_ratio = current.get('vol_ratio', 1)
            
            # Long breakout
            if current_price > orb_high and current_volume > self.config.min_volume_ratio * current.get('vol_avg_20', current_volume):
                signals.append(self._create_signal(
                    symbol, SignalType.ORB_LONG, 'LONG', current_price,
                    atr, f"ORB Long: {current_price:.2f} > ORB High {orb_high:.2f}, Vol ratio: {vol_ratio:.1f}x",
                    {'orb_high': orb_high, 'orb_low': orb_low, 'vol_ratio': vol_ratio}
                ))
            
            # Short breakdown
            if current_price < orb_low and current_volume > self.config.min_volume_ratio * current.get('vol_avg_20', current_volume):
                signals.append(self._create_signal(
                    symbol, SignalType.ORB_SHORT, 'SHORT', current_price,
                    atr, f"ORB Short: {current_price:.2f} < ORB Low {orb_low:.2f}, Vol ratio: {vol_ratio:.1f}x",
                    {'orb_high': orb_high, 'orb_low': orb_low, 'vol_ratio': vol_ratio}
                ))
        
        # ============================================================
        # 2. VWAP RECLAIM / REJECT
        # ============================================================
        if not pd.isna(current.get('vwap')):
            vwap = current['vwap']
            vwap_upper_1 = current.get('vwap_upper_1', vwap)
            vwap_lower_1 = current.get('vwap_lower_1', vwap)
            vwap_upper_2 = current.get('vwap_upper_2', vwap)
            vwap_lower_2 = current.get('vwap_lower_2', vwap)
            vwap_slope = current.get('vwap_slope', 0)
            
            # VWAP Reclaim (was below, now above with volume)
            if prev['close'] < prev['vwap'] and current_price > vwap and current.get('vol_ratio', 1) > 1.5:
                signals.append(self._create_signal(
                    symbol, SignalType.VWAP_RECLAIM, 'LONG', current_price,
                    atr, f"VWAP Reclaim: {current_price:.2f} > VWAP {vwap:.2f}, Vol {current.get('vol_ratio', 1):.1f}x",
                    {'vwap': vwap, 'vol_ratio': current.get('vol_ratio', 1), 'vwap_slope': vwap_slope}
                ))
            
            # VWAP Reject (was above, now below with volume)
            if prev['close'] > prev['vwap'] and current_price < vwap and current.get('vol_ratio', 1) > 1.5:
                signals.append(self._create_signal(
                    symbol, SignalType.VWAP_REJECT, 'SHORT', current_price,
                    atr, f"VWAP Reject: {current_price:.2f} < VWAP {vwap:.2f}, Vol {current.get('vol_ratio', 1):.1f}x",
                    {'vwap': vwap, 'vol_ratio': current.get('vol_ratio', 1), 'vwap_slope': vwap_slope}
                ))
            
            # VWAP Band Touch (mean reversion)
            if not pd.isna(vwap_upper_2) and not pd.isna(vwap_lower_2):
                # Touch upper 2σ band - short
                if current['high'] >= vwap_upper_2 and current.get('vol_ratio', 1) > 1.2:
                    signals.append(self._create_signal(
                        symbol, SignalType.VWAP_BAND_TOUCH, 'SHORT', current_price,
                        atr, f"VWAP Upper 2σ Touch: {current_price:.2f} >= {vwap_upper_2:.2f}",
                        {'vwap': vwap, 'band': 'upper_2', 'vwap_slope': vwap_slope}
                    ))
                # Touch lower 2σ band - long
                if current['low'] <= vwap_lower_2 and current.get('vol_ratio', 1) > 1.2:
                    signals.append(self._create_signal(
                        symbol, SignalType.VWAP_BAND_TOUCH, 'LONG', current_price,
                        atr, f"VWAP Lower 2σ Touch: {current_price:.2f} <= {vwap_lower_2:.2f}",
                        {'vwap': vwap, 'band': 'lower_2', 'vwap_slope': vwap_slope}
                    ))
        
        # ============================================================
        # 3. VWAP SLOPE SHIFT
        # ============================================================
        if not pd.isna(current.get('vwap_slope')) and not pd.isna(prev.get('vwap_slope')):
            vwap_slope = current['vwap_slope']
            prev_slope = prev['vwap_slope']
            
            # Slope turning positive (bullish)
            if prev_slope < 0 and vwap_slope > 0 and current_price > current.get('vwap', current_price):
                signals.append(self._create_signal(
                    symbol, SignalType.VWAP_SLOPE_SHIFT, 'LONG', current_price,
                    atr, f"VWAP Slope Turn Positive: {vwap_slope:.4f}",
                    {'vwap_slope': vwap_slope, 'prev_slope': prev_slope}
                ))
            
            # Slope turning negative (bearish)
            if prev_slope > 0 and vwap_slope < 0 and current_price < current.get('vwap', current_price):
                signals.append(self._create_signal(
                    symbol, SignalType.VWAP_SLOPE_SHIFT, 'SHORT', current_price,
                    atr, f"VWAP Slope Turn Negative: {vwap_slope:.4f}",
                    {'vwap_slope': vwap_slope, 'prev_slope': prev_slope}
                ))
        
        # ============================================================
        # 4. VOLUME SPIKE
        # ============================================================
        vol_ratio = current.get('vol_ratio', 1)
        if vol_ratio > 3.0 and not pd.isna(current.get('close')):
            if current_price > prev['close']:
                signals.append(self._create_signal(
                    symbol, SignalType.VOLUME_SPIKE_LONG, 'LONG', current_price,
                    atr, f"Volume Spike Long: {vol_ratio:.1f}x avg vol, Price up",
                    {'vol_ratio': vol_ratio}
                ))
            elif current_price < prev['close']:
                signals.append(self._create_signal(
                    symbol, SignalType.VOLUME_SPIKE_SHORT, 'SHORT', current_price,
                    atr, f"Volume Spike Short: {vol_ratio:.1f}x avg vol, Price down",
                    {'vol_ratio': vol_ratio}
                ))
        
        # ============================================================
        # 5. BOLLINGER BAND SQUEEZE / BREAKOUT
        # ============================================================
        if not pd.isna(current.get('bb_width')) and not pd.isna(prev.get('bb_width')):
            bb_width = current['bb_width']
            prev_bb_width = prev['bb_width']
            
            # Squeeze (width < 10% of 20-period avg)
            bb_width_avg = df_5m['bb_width'].rolling(20).mean().iloc[-1]
            if bb_width < 0.1 * bb_width_avg:
                # Squeeze - watch for breakout
                pass
            
            # Breakout from squeeze
            if prev_bb_width < 0.1 * bb_width_avg and bb_width > prev_bb_width * 1.5:
                if current_price > df_5m['bb_upper'].iloc[-1]:
                    signals.append(self._create_signal(
                        symbol, SignalType.BOLLINGER_SQUEEZE, 'LONG', current_price,
                        atr, f"Bollinger Squeeze Breakout Long",
                        {'bb_width': bb_width, 'bb_width_avg': bb_width_avg}
                    ))
                elif current_price < df_5m['bb_lower'].iloc[-1]:
                    signals.append(self._create_signal(
                        symbol, SignalType.BOLLINGER_SQUEEZE, 'SHORT', current_price,
                        atr, f"Bollinger Squeeze Breakout Short",
                        {'bb_width': bb_width, 'bb_width_avg': bb_width_avg}
                    ))
        
        # ============================================================
        # 6. RSI DIVERGENCE
        # ============================================================
        if not pd.isna(current.get('rsi')):
            if current.get('rsi_div_bull', False) and current.get('rsi', 50) < 40:
                signals.append(self._create_signal(
                    symbol, SignalType.RSI_DIVERGENCE, 'LONG', current_price,
                    atr, f"Bullish RSI Divergence: RSI {current['rsi']:.1f}",
                    {'rsi': current['rsi']}
                ))
            if current.get('rsi_div_bear', False) and current.get('rsi', 50) > 60:
                signals.append(self._create_signal(
                    symbol, SignalType.RSI_DIVERGENCE, 'SHORT', current_price,
                    atr, f"Bearish RSI Divergence: RSI {current['rsi']:.1f}",
                    {'rsi': current['rsi']}
                ))
        
        # ============================================================
        # 7. MACD CROSSOVER
        # ============================================================
        if not pd.isna(current.get('macd')) and not pd.isna(current.get('macd_signal')):
            macd = current['macd']
            signal = current['macd_signal']
            prev_macd = prev['macd']
            prev_signal = prev['macd_signal']
            
            # Bullish crossover
            if prev_macd < prev_signal and macd > signal:
                signals.append(self._create_signal(
                    symbol, SignalType.MACD_CROSSOVER, 'LONG', current_price,
                    atr, f"MACD Bullish Crossover: {macd:.4f} > {signal:.4f}",
                    {'macd': macd, 'macd_signal': signal}
                ))
            # Bearish crossover
            elif prev_macd > prev_signal and macd < signal:
                signals.append(self._create_signal(
                    symbol, SignalType.MACD_CROSSOVER, 'SHORT', current_price,
                    atr, f"MACD Bearish Crossover: {macd:.4f} < {signal:.4f}",
                    {'macd': macd, 'macd_signal': signal}
                ))
        
        # Filter and score signals
        filtered = []
        for sig in signals:
            score = self._score_signal(sig, market_data)
            if score >= self.config.min_signal_score:
                sig.score = score
                filtered.append(sig)
        
        return filtered
    
    def _create_signal(self, symbol: str, signal_type: SignalType, direction: str,
                       price: float, atr: float, reasoning: str, indicators: Dict) -> Signal:
        """Create a signal with entry/stop/target."""
        if direction == 'LONG':
            stop = price - self.config.atr_stop_multiple * atr
            target = price + self.config.atr_target_multiple * atr
        else:
            stop = price + self.config.atr_stop_multiple * atr
            target = price - self.config.atr_target_multiple * atr
        
        risk = abs(price - stop)
        reward = abs(target - price)
        rr = reward / risk if risk > 0 else 0
        
        return Signal(
            symbol=symbol,
            signal_type=signal_type,
            direction=direction,
            score=0,  # Will be set by _score_signal
            price=price,
            timestamp=datetime.now(),
            entry_price=price,
            stop_price=stop,
            target_price=target,
            position_size_pct=0,  # Will be set by risk manager
            risk_reward_ratio=rr,
            atr=atr,
            reasoning=[reasoning],
            indicators={k: float(v) for k, v in indicators.items() if not pd.isna(v)},
            timeframe='5m',
            expires_at=datetime.now() + timedelta(minutes=30)
        )
    
    def _score_signal(self, signal: Signal, market_data: MarketData) -> int:
        """Score signal 0-100."""
        score = 50  # Base
        
        # Risk/Reward
        if signal.risk_reward_ratio >= 2.5:
            score += 15
        elif signal.risk_reward_ratio >= 2.0:
            score += 10
        elif signal.risk_reward_ratio >= 1.5:
            score += 5
        
        # Volume confirmation
        vol_ratio = market_data.bars_5m.iloc[-1].get('vol_ratio', 1)
        if vol_ratio > 3.0:
            score += 15
        elif vol_ratio > 2.0:
            score += 10
        elif vol_ratio > 1.5:
            score += 5
        
        # Trend alignment (15m trend)
        df_15m = market_data.bars_15m
        if len(df_15m) > 20:
            ma20 = df_15m['close'].rolling(20).mean().iloc[-1]
            current_price = market_data.current_price
            if signal.direction == 'LONG' and current_price > ma20:
                score += 10
            elif signal.direction == 'SHORT' and current_price < ma20:
                score += 10
        
        # Volatility regime
        if market_data.atr / market_data.current_price > 0.02:  # High vol
            score += 5
        
        return min(100, max(0, score))


# =============================================================================
# RISK MANAGER
# =============================================================================

class RiskManager:
    """Risk management for intraday tactical positions."""
    
    def __init__(self, config: IntradayConfig):
        self.config = config
        self.daily_pnl = 0.0
        self.open_positions = {}
        self.daily_trades = 0
    
    def can_open_position(self, signal: Signal, current_positions: Dict) -> bool:
        """Check if we can open a new position."""
        # Daily loss limit
        if self.daily_pnl <= -self.config.max_daily_loss_pct:
            return False
        
        # Max concurrent positions
        if len(current_positions) >= self.config.max_concurrent_positions:
            return False
        
        # Already have position in this symbol
        if signal.symbol in current_positions:
            return False
        
        # Daily trade limit
        if self.daily_trades >= 20:
            return False
        
        return True
    
    def size_position(self, signal: Signal, equity: float) -> float:
        """Calculate position size in shares."""
        # Risk per trade = equity * max_position_size_pct
        risk_per_trade = equity * self.config.max_position_size_pct
        risk_per_share = abs(signal.entry_price - signal.stop_price)
        
        if risk_per_share <= 0:
            return 0
        
        shares = risk_per_trade / risk_per_share
        
        # Cap at max position value
        max_shares = (equity * 0.10) / signal.entry_price  # Max 10% per position
        shares = min(shares, max_shares)
        
        return max(0, int(shares))
    
    def update_pnl(self, pnl: float):
        self.daily_pnl += pnl
    
    def record_trade(self, signal: Signal, filled_price: float):
        self.daily_trades += 1
        self.open_positions[signal.symbol] = {
            'signal': signal,
            'entry': filled_price,
            'stop': signal.stop_price,
            'target': signal.target_price,
            'entry_time': datetime.now()
        }
    
    def check_exits(self, current_prices: Dict[str, float]) -> List[Dict]:
        """Check for stop/target hits."""
        exits = []
        for symbol, pos in list(self.open_positions.items()):
            if symbol not in current_prices:
                continue
            
            current = current_prices[symbol]
            signal = pos['signal']
            
            if signal.direction == 'LONG':
                if current <= signal.stop_price:
                    exits.append({'symbol': symbol, 'reason': 'STOP_LOSS', 'price': current})
                elif current >= signal.target_price:
                    exits.append({'symbol': symbol, 'reason': 'TARGET_HIT', 'price': current})
            else:
                if current >= signal.stop_price:
                    exits.append({'symbol': symbol, 'reason': 'STOP_LOSS', 'price': current})
                elif current <= signal.target_price:
                    exits.append({'symbol': symbol, 'reason': 'TARGET_HIT', 'price': current})
        
        return exits


# =============================================================================
# MARKET DATA PROVIDER
# =============================================================================

class MarketDataProvider:
    """Fetches and manages market data."""
    
    def __init__(self, config: IntradayConfig):
        self.config = config
        self.historical_client = None
        self.stream = None
        self._init_clients()
    
    def _init_clients(self):
        """Initialize data clients."""
        api_key = os.getenv('ALPACA_API_KEY')
        secret_key = os.getenv('ALPACA_SECRET_KEY')
        
        if api_key and secret_key:
            self.historical_client = StockHistoricalDataClient(api_key, secret_key)
            logger.info("Market data clients initialized")
        else:
            logger.warning("Alpaca credentials not found")
    
    def _get_market_data_alpaca(self, symbol: str) -> Optional[MarketData]:
        """Get market data from Alpaca using IEX feed (works on paper/free accounts)."""
        end = datetime.now()
        start_5m = end - timedelta(hours=3)
        start_15m = end - timedelta(hours=6)
        start_1m = end - timedelta(minutes=60)

        # 5-minute bars
        bars_5m = self.historical_client.get_stock_bars(
            StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                start=start_5m,
                end=end,
                limit=200,
                feed=DataFeed.IEX,
            )
        ).df

        # 15-minute bars
        bars_15m = self.historical_client.get_stock_bars(
            StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame(15, TimeFrameUnit.Minute),
                start=start_15m,
                end=end,
                limit=100,
                feed=DataFeed.IEX,
            )
        ).df

        # 1-minute bars for current price
        bars_1m = self.historical_client.get_stock_bars(
            StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Minute,
                start=start_1m,
                end=end,
                limit=60,
                feed=DataFeed.IEX,
            )
        ).df

        # Handle multi-symbol dataframe
        for df in [bars_5m, bars_15m, bars_1m]:
            if isinstance(df.index, pd.MultiIndex):
                df = df.xs(symbol, level=0)

        if any(df.empty for df in [bars_5m, bars_15m, bars_1m]):
            return None

        return self._build_market_data(symbol, bars_1m, bars_5m, bars_15m)

    def _build_market_data(self, symbol: str, bars_1m, bars_5m, bars_15m) -> MarketData:
        """Build MarketData object from bar dataframes (Alpaca or Yahoo)."""
        current_price = float(bars_1m["close"].iloc[-1])
        current_volume = int(bars_1m["volume"].iloc[-1])

        # Compute VWAP from 5m bars
        df_5m = bars_5m.copy()
        df_5m["typical"] = (df_5m["high"] + df_5m["low"] + df_5m["close"]) / 3
        df_5m["vwap"] = (df_5m["typical"] * df_5m["volume"]).cumsum() / df_5m["volume"].cumsum()
        vwap = float(df_5m["vwap"].iloc[-1])

        # ATR
        df_5m["tr"] = np.maximum(
            df_5m["high"] - df_5m["low"],
            np.maximum(
                abs(df_5m["high"] - df_5m["close"].shift(1)),
                abs(df_5m["low"] - df_5m["close"].shift(1))
            )
        )
        atr = float(df_5m["tr"].rolling(14).mean().iloc[-1])

        return MarketData(
            symbol=symbol,
            bars_1m=bars_1m,
            bars_5m=bars_5m,
            bars_15m=bars_15m,
            current_price=current_price,
            current_volume=current_volume,
            vwap=vwap,
            atr=atr if not np.isnan(atr) else 0,
        )

    def _fetch_yahoo_market_data(self, symbol: str) -> Optional[MarketData]:
        """Fallback market data from Yahoo Finance (free, no API key)."""
        try:
            frames = {}
            for tf, range_, label in [
                ("5m", "7d", "5m"),
                ("15m", "60d", "15m"),
                ("1m", "1d", "1m"),
            ]:
                url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
                r = requests.get(
                    url,
                    params={"range": range_, "interval": tf},
                    timeout=15,
                    headers={"User-Agent": "Mozilla/5.0"},
                )
                if r.status_code != 200:
                    continue
                result = r.json().get("chart", {}).get("result")
                if not result:
                    continue
                res = result[0]
                ts = res.get("timestamp") or []
                quotes = res.get("indicators", {}).get("quote", [{}])[0]
                if not ts or "close" not in quotes:
                    continue
                idx = pd.to_datetime(ts, unit="s", utc=True).tz_convert("America/New_York")
                df = pd.DataFrame(
                    {
                        "open": quotes.get("open", []),
                        "high": quotes.get("high", []),
                        "low": quotes.get("low", []),
                        "close": quotes.get("close", []),
                        "volume": quotes.get("volume", []),
                    },
                    index=idx,
                )
                df = df.dropna(subset=["close"])
                if df.empty:
                    continue
                frames[label] = df

            if len(frames) < 3:
                logger.warning(f"Yahoo fallback incomplete for {symbol}: got {list(frames.keys())}")
                return None

            return self._build_market_data(
                symbol, frames["1m"], frames["5m"], frames["15m"]
            )
        except Exception as e:
            logger.error(f"Yahoo fallback failed for {symbol}: {e}")
            return None

    def get_market_data(self, symbol: str) -> Optional[MarketData]:
        """Get comprehensive market data for a symbol (Alpaca IEX primary, Yahoo fallback)."""
        # Primary: Alpaca IEX feed
        if self.historical_client:
            try:
                md = self._get_market_data_alpaca(symbol)
                if md is not None:
                    return md
            except Exception as e:
                logger.warning(f"Alpaca market data failed for {symbol}: {e}")
        # Fallback: Yahoo Finance
        return self._fetch_yahoo_market_data(symbol)

    def _get_current_prices_alpaca(self, symbols: List[str]) -> Dict[str, float]:
        """Get current prices from Alpaca IEX feed."""
        quotes = self.historical_client.get_stock_latest_quote(
            StockQuotesRequest(symbol_or_symbols=symbols, feed=DataFeed.IEX)
        )
        return {sym: float(q.ask_price + q.bid_price) / 2 for sym, q in quotes.items()}

    def _fetch_yahoo_quotes(self, symbols: List[str]) -> Dict[str, float]:
        """Fallback current prices from Yahoo Finance."""
        prices: Dict[str, float] = {}
        for sym in symbols:
            try:
                url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
                r = requests.get(
                    url,
                    params={"range": "1d", "interval": "1m"},
                    timeout=10,
                    headers={"User-Agent": "Mozilla/5.0"},
                )
                if r.status_code != 200:
                    continue
                result = r.json().get("chart", {}).get("result")
                if not result:
                    continue
                meta = result[0].get("meta", {})
                price = meta.get("regularMarketPrice") or meta.get("previousClose")
                if price:
                    prices[sym] = float(price)
            except Exception:
                continue
        return prices

    def get_current_prices(self, symbols: List[str]) -> Dict[str, float]:
        """Get current prices for multiple symbols (Alpaca IEX primary, Yahoo fallback)."""
        # Primary: Alpaca IEX feed
        if self.historical_client:
            try:
                return self._get_current_prices_alpaca(symbols)
            except Exception as e:
                logger.warning(f"Alpaca quotes failed: {e}")
        # Fallback: Yahoo Finance
        return self._fetch_yahoo_quotes(symbols)



# =============================================================================
# ALERT SYSTEM
# =============================================================================

class AlertSystem:
    """Handles alerting for signals."""
    
    def __init__(self, config: IntradayConfig):
        self.config = config
    
    def send_alert(self, signal: Signal):
        """Send alert for a signal."""
        msg = self._format_alert(signal)
        
        if 'log' in self.config.alert_channels:
            logger.info(f"🚨 ALERT: {msg}")
        
        # TODO: Add Telegram/Discord/Email integrations
        # if 'telegram' in self.config.alert_channels:
        #     self._send_telegram(msg)
        # if 'discord' in self.config.alert_channels:
        #     self._send_discord(msg)
    
    def _format_alert(self, signal: Signal) -> str:
        return (f"{signal.signal_type.value} | {signal.symbol} {signal.direction} "
                f"@ {signal.entry_price:.2f} | SL: {signal.stop_price:.2f} "
                f"TP: {signal.target_price:.2f} | Score: {signal.score}/100 | "
                f"RR: {signal.risk_reward_ratio:.1f}")


# =============================================================================
# EXECUTION ENGINE
# =============================================================================

class ExecutionEngine:
    """Handles order execution."""
    
    def __init__(self, config: IntradayConfig):
        self.config = config
        self.trading_client = None
        self._init_client()
    
    def _init_client(self):
        api_key = os.getenv('ALPACA_API_KEY')
        secret_key = os.getenv('ALPACA_SECRET_KEY')
        
        if api_key and secret_key:
            self.trading_client = TradingClient(
                api_key=api_key,
                secret_key=secret_key,
                paper=not self.config.dry_run
            )
    
    def execute_signal(self, signal: Signal, qty: int) -> Optional[Order]:
        """Execute a signal."""
        if qty <= 0:
            return None
        
        side = OrderSide.BUY if signal.direction == 'LONG' else OrderSide.SELL
        
        if self.config.use_limit_orders:
            # Limit order slightly better than market
            offset = signal.entry_price * (self.config.limit_offset_bps / 10000)
            limit_price = signal.entry_price - offset if signal.direction == 'LONG' else signal.entry_price + offset
            
            request = LimitOrderRequest(
                symbol=signal.symbol,
                qty=qty,
                side=side,
                limit_price=round(limit_price, 2),
                time_in_force=TimeInForce.DAY
            )
        else:
            request = MarketOrderRequest(
                symbol=signal.symbol,
                qty=qty,
                side=side,
                time_in_force=TimeInForce.DAY
            )
        
        if self.config.dry_run:
            logger.info(f"[DRY RUN] Would place {side.value} {qty} {signal.symbol} @ {signal.entry_price:.2f}")
            return None
        
        try:
            order = self.trading_client.submit_order(request)
            logger.info(f"Order placed: {order.id} {side.value} {qty} {signal.symbol} @ {signal.entry_price:.2f}")
            return order
        except APIError as e:
            logger.error(f"Order failed: {e}")
            return None
    
    def cancel_order(self, order_id: str) -> bool:
        try:
            self.trading_client.cancel_order_by_id(order_id)
            return True
        except Exception as e:
            logger.error(f"Cancel failed: {e}")
            return False


# =============================================================================
# MAIN INTRADAY TACTICAL ENGINE
# =============================================================================

class IntradayTacticalEngine:
    """Main engine for intraday tactical trading."""
    
    def __init__(self, config: Optional[IntradayConfig] = None):
        self.config = config or IntradayConfig()
        
        # Load credentials
        from dotenv import load_dotenv
        load_dotenv()
        
        # Components
        self.market_data = MarketDataProvider(self.config)
        self.analyzer = TechnicalAnalyzer(self.config)
        self.risk_manager = RiskManager(self.config)
        self.alert_system = AlertSystem(self.config)
        self.execution = ExecutionEngine(self.config)
        
        # State
        self.signals_generated = []
        self.signals_executed = []
        self.is_running = False
        self.market_open = False
        
        logger.info("Intraday Tactical Engine initialized")
    
    def is_market_open(self) -> bool:
        """Check if market is open (ET timezone)."""
        et_now = datetime.now().astimezone().replace(tzinfo=None)  # Simplified - assume ET
        current_time = et_now.time()
        is_weekday = datetime.now().weekday() < 5
        return is_weekday and self.config.market_open <= current_time <= self.config.market_close
    
    def is_pre_market(self) -> bool:
        """Check if pre-market."""
        et_now = datetime.now().astimezone().replace(tzinfo=None)
        current_time = et_now.time()
        is_weekday = datetime.now().weekday() < 5
        return is_weekday and self.config.pre_market_start <= current_time < self.config.market_open
    
    def run_scan(self) -> List[Signal]:
        """Run a single scan cycle."""
        logger.info(f"Running intraday scan at {datetime.now().strftime('%H:%M:%S')}")
        
        all_signals = []
        
        for symbol in self.config.watchlist:
            try:
                market_data = self.market_data.get_market_data(symbol)
                if not market_data:
                    continue
                
                signals = self.analyzer.detect_signals(symbol, market_data)
                for signal in signals:
                    signal.timestamp = datetime.now()
                    if signal.score >= self.config.min_signal_score:
                        all_signals.append(signal)
                        
            except Exception as e:
                logger.error(f"Error scanning {symbol}: {e}")
        
        # Filter by risk manager
        current_positions = {}  # Would get from Alpaca in live
        executable_signals = []
        for signal in all_signals:
            if self.risk_manager.can_open_position(signal, {}):
                executable_signals.append(signal)
            else:
                logger.debug(f"Signal filtered by risk: {signal.symbol} {signal.signal_type.value}")
        
        # Sort by score descending
        executable_signals.sort(key=lambda s: s.score, reverse=True)
        
        # Limit concurrent positions
        executable_signals = executable_signals[:self.config.max_concurrent_positions]
        
        logger.info(f"Scan complete: {len(all_signals)} raw signals, {len(executable_signals)} executable")
        
        # Alert on high-score signals
        for signal in executable_signals:
            self.alert_system.send_alert(signal)
        
        self.signals_generated.extend(executable_signals)
        return executable_signals
    
    def execute_signals(self, signals: List[Signal]):
        """Execute signals."""
        if self.config.dry_run:
            logger.info(f"[DRY RUN] Would execute {len(signals)} signals")
            for signal in signals:
                logger.info(f"  {signal.symbol} {signal.direction} @ {signal.entry_price:.2f} "
                           f"SL: {signal.stop_price:.2f} TP: {signal.target_price:.2f} "
                           f"Score: {signal.score}")
            return
        
        # Get current equity
        try:
            account = self.execution.trading_client.get_account()
            equity = float(account.equity)
        except Exception as e:
            logger.error(f"Failed to get account: {e}")
            return
        
        for signal in signals:
            qty = self.risk_manager.size_position(signal, equity)
            if qty <= 0:
                continue
            
            order = self.execution.execute_signal(signal, qty)
            if order:
                signal.executed = True
                signal.order_id = order.id
                self.risk_manager.record_trade(signal, signal.entry_price)
                self.signals_executed.append(signal)
                logger.info(f"Executed: {signal.symbol} {signal.direction} {qty} shares")
    
    def run_monitoring_cycle(self):
        """Run monitoring cycle - check exits, update positions."""
        if self.config.dry_run:
            return
        
        # Get current prices for open positions
        symbols = list(self.risk_manager.open_positions.keys())
        if not symbols:
            return
        
        current_prices = self.market_data.get_current_prices(symbols)
        exits = self.risk_manager.check_exits(current_prices)
        
        for exit_info in exits:
            symbol = exit_info['symbol']
            reason = exit_info['reason']
            price = exit_info['price']
            
            logger.info(f"Exit triggered: {symbol} {reason} @ {price:.2f}")
            
            # Close position
            pos = self.risk_manager.open_positions.pop(symbol, None)
            if pos:
                # Place closing order
                signal = pos['signal']
                close_signal = Signal(
                    symbol=symbol,
                    signal_type=SignalType.VOLUME_SPIKE_LONG,  # dummy
                    direction='SHORT' if signal.direction == 'LONG' else 'LONG',
                    score=0,
                    price=exit_info['price'],
                    timestamp=datetime.now(),
                    entry_price=exit_info['price'],
                    stop_price=0,
                    target_price=0,
                    position_size_pct=0,
                    risk_reward_ratio=0,
                    atr=0,
                    reasoning=[reason],
                    indicators={},
                    timeframe='5m',
                    expires_at=datetime.now()
                )
                
                # Close position (opposite direction)
                # In real implementation, would close the specific position
                logger.info(f"Closed {symbol} at {price:.2f} ({reason})")
    
    def run(self):
        """Main run loop."""
        self.is_running = True
        logger.info("Starting Intraday Tactical Engine")
        
        while self.is_running:
            try:
                now = datetime.now()
                
                # Check market hours
                if not self.is_market_open() and not self.is_pre_market():
                    logger.info("Market closed, sleeping...")
                    time.sleep(60)
                    continue
                
                # Run scan
                signals = self.run_scan()
                
                # Execute signals (if not dry run)
                if not self.config.dry_run:
                    self.execute_signals(signals)
                
                # Monitor positions
                self.run_monitoring_cycle()
                
                # Sleep until next scan
                sleep_seconds = self.config.scan_interval_minutes * 60
                logger.info(f"Sleeping {self.config.scan_interval_minutes} minutes...")
                time.sleep(sleep_seconds)
                
            except KeyboardInterrupt:
                logger.info("Shutdown requested")
                break
            except Exception as e:
                logger.error(f"Error in main loop: {e}")
                time.sleep(60)
        
        logger.info("Intraday Tactical Engine stopped")


# =============================================================================
# CLI ENTRY POINT
# =============================================================================

def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Intraday Tactical Trading')
    parser.add_argument('--dry-run', action='store_true', default=True, help='Dry run mode')
    parser.add_argument('--live', action='store_true', help='Live trading (not dry run)')
    parser.add_argument('--scan-once', action='store_true', help='Run single scan and exit')
    parser.add_argument('--config', type=str, help='Config file path')
    parser.add_argument('--watchlist', type=str, help='Comma-separated watchlist')
    parser.add_argument('--interval', type=int, default=5, help='Scan interval minutes')
    args = parser.parse_args()
    
    # Build config
    config = IntradayConfig(
        dry_run=not args.live,
        scan_interval_minutes=args.interval,
        watchlist=args.watchlist.split(',') if args.watchlist else None
    )
    
    # Load config file if provided
    if args.config and os.path.exists(args.config):
        with open(args.config) as f:
            config_data = json.load(f)
            for k, v in config_data.items():
                if hasattr(config, k):
                    setattr(config, k, v)
    
    engine = IntradayTacticalEngine(config)
    
    if args.scan_once:
        logger.info("Running single scan...")
        signals = engine.run_scan()
        print(f"\nFound {len(signals)} signals:")
        for s in signals:
            print(f"  {s.symbol} {s.direction} {s.signal_type.value} "
                  f"@ {s.entry_price:.2f} SL:{s.stop_price:.2f} TP:{s.target_price:.2f} "
                  f"Score:{s.score} RR:{s.risk_reward_ratio:.1f}")
    else:
        engine.run()


if __name__ == '__main__':
    main()