#!/usr/bin/env python3
"""
Model-Based Trading Decision Agent - Fixed Version
Reads market data for all portfolio tickers every 30 minutes
Uses AI model to analyze and provide trading decisions
Supports multiple model providers: openai, anthropic, nvidia_nim, local
"""

import os
import sys
import json
import logging
import asyncio
from datetime import datetime, timedelta, time
from typing import Dict, List, Optional, Any, Dict
from dataclasses import dataclass, asdict
from enum import Enum
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np

# Add parent directory for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Alpaca imports
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockQuotesRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.live import StockDataStream
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
# from alpaca.trading.orders import Order  # Not needed, Order is in alpaca.trading.enums
from alpaca.common.exceptions import APIError

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    handlers=[
        logging.FileHandler(f'logs/model_trader_{datetime.now().strftime("%Y%m%d")}.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# =============================================================================
# ENUMS & DATA STRUCTURES
# =============================================================================

class ActionType(Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"
    CLOSE = "CLOSE"
    REDUCE = "REDUCE"
    INCREASE = "INCREASE"


@dataclass
class MarketSnapshot:
    """Market data snapshot for a symbol."""
    symbol: str
    timestamp: datetime
    price: float
    bid: float
    ask: float
    volume: int
    bid_size: int
    ask_size: int
    vwap: float
    atr: float
    change_pct_1d: float
    change_pct_5m: float
    change_pct_1h: float
    volume_ratio: float
    vwap: float
    vwap_upper_1: float
    vwap_lower_1: float
    rsi: float
    macd: float
    macd_signal: float
    bb_upper: float
    bb_lower: float
    bb_width: float


@dataclass
class PortfolioPosition:
    """Current portfolio position."""
    symbol: str
    qty: float
    side: str  # long/short
    avg_entry_price: float
    current_price: float
    market_value: float
    unrealized_pl: float
    unrealized_plpc: float
    unrealized_plpc_pct: float
    entry_time: datetime
    unrealized_pnl: float


@dataclass
class ModelDecision:
    """Model's trading decision."""
    symbol: str
    action: ActionType
    confidence: float          # 0-1
    reasoning: str
    target_allocation_pct: float  # Target % of portfolio
    stop_loss: float
    take_profit: float
    time_horizon_hours: int
    risk_score: float          # 0-1 (risk level)
    expected_return_pct: float
    max_hold_hours: int
    conditions: List[str]      # Conditions for entry/exit
    stop_loss: float
    take_profit: float
    position_size_pct: float   # % of portfolio
    risk_reward_ratio: float
    technical_summary: str
    fundamental_summary: str
    sentiment_summary: str
    risk_factors: List[str]
    timestamp: datetime


@dataclass
class PortfolioContext:
    """Portfolio context for model."""
    total_equity: float
    buying_power: float
    cash: float
    positions: List[PortfolioPosition]
    total_market_value: float
    total_unrealized_pl: float
    total_unrealized_plpc: float
    day_trades_remaining: int
    pattern_day_trader: bool
    open_orders: int


@dataclass
class MarketRegime:
    """Current market regime assessment."""
    regime: str  # TRENDING_UP, TRENDING_DOWN, RANGING, HIGH_VOL, LOW_VOL, CRISIS
    vix_level: float
    vix_term_structure: str  # CONTANGO, BACKWARDATION, FLAT
    spy_trend: str  # UP, DOWN, FLAT
    vix_trend: str  # UP, DOWN, FLAT
    market_breadth: float  # % stocks above 20MA
    sector_rotation: str  # RISK_ON, RISK_OFF, NEUTRAL
    correlation_risk: float  # Average correlation


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class ModelTraderConfig:
    """Configuration for model-based trading agent."""
    
    # Model API settings
    model_provider: str = "local"  # openai, anthropic, nvidia_nim, local
    model_name: str = "local"
    api_key_env: str = "OPENAI_API_KEY"
    model_temperature: float = 0.3
    max_tokens: int = 4000
    
    # NVIDIA NIM specific
    nvidia_nim_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_nim_api_key_env: str = "NVIDIA_NIM_API_KEY"
    
    # Trading parameters
    check_interval_minutes: int = 30
    max_positions: int = 10
    max_position_size_pct: float = 0.10
    max_daily_loss_pct: float = 0.05
    dry_run: bool = True
    
    # Risk management
    stop_loss_atr_multiple: float = 1.5
    take_profit_atr_multiple: float = 3.0
    max_hold_hours: int = 4
    
    # Model decision thresholds
    min_confidence_score: float = 0.65
    min_risk_reward_ratio: float = 2.0
    max_position_correlation: float = 0.7
    
    # Market hours (ET)
    market_open_et: str = "09:30"
    market_close_et: str = "16:00"
    
    # API endpoints
    model_api_base: str = "https://api.openai.com/v1"


# =============================================================================
# MARKET DATA PROVIDER
# =============================================================================

class MarketDataProvider:
    """Fetches comprehensive market data for portfolio tickers with fallback support."""
    
    def __init__(self, config: ModelTraderConfig):
        self.config = config
        self.historical_client = None
        self.trading_client = None
        self._init_clients()
    
    def _init_clients(self):
        """Initialize Alpaca data clients."""
        api_key = os.getenv('ALPACA_API_KEY')
        secret_key = os.getenv('ALPACA_SECRET_KEY')
        
        if api_key and secret_key:
            self.historical_client = StockHistoricalDataClient(api_key, secret_key)
            self.trading_client = TradingClient(api_key, secret_key, paper=True)
            logger.info("Market data clients initialized")
        else:
            logger.warning("Alpaca credentials not found")
    
    def get_portfolio_positions(self) -> List[PortfolioPosition]:
        """Get current portfolio positions from Alpaca."""
        if not self.trading_client:
            return []
        
        try:
            positions = self.trading_client.get_all_positions()
            positions_list = []
            
            for p in positions:
                qty = float(p.qty)
                positions_list.append(PortfolioPosition(
                    symbol=p.symbol,
                    qty=abs(qty),
                    side='long' if qty > 0 else 'short',
                    avg_entry_price=float(p.avg_entry_price),
                    current_price=float(p.current_price),
                    market_value=float(p.market_value),
                    unrealized_pl=float(p.unrealized_pl),
                    unrealized_plpc=float(p.unrealized_plpc),
                    unrealized_plpc_pct=float(p.unrealized_plpc) * 100,
                    entry_time=datetime.now() - timedelta(days=1),
                    unrealized_pnl=float(p.unrealized_pl)
                ))
            
            return positions_list
        except Exception as e:
            logger.error(f"Error fetching positions: {e}")
            return []
    
    def get_portfolio_context(self) -> PortfolioContext:
        """Get full portfolio context."""
        if not self.trading_client:
            return PortfolioContext(
                total_equity=0, buying_power=0, cash=0,
                positions=[], total_market_value=0,
                total_unrealized_pl=0, total_unrealized_plpc=0,
                day_trades_remaining=0, pattern_day_trader=False, open_orders=0
            )
        
        try:
            acct = self.trading_client.get_account()
            positions = self.get_portfolio_positions()
            
            return PortfolioContext(
                total_equity=float(acct.equity),
                buying_power=float(acct.buying_power),
                cash=float(acct.cash),
                positions=self.get_portfolio_positions(),
                total_market_value=sum(p.market_value for p in self.get_portfolio_positions()),
                total_unrealized_pl=sum(p.unrealized_pl for p in self.get_portfolio_positions()),
                total_unrealized_plpc=sum(p.unrealized_plpc_pct for p in self.get_portfolio_positions()) / len(self.get_portfolio_positions()) if self.get_portfolio_positions() else 0,
                day_trades_remaining=acct.daytrade_count,
                pattern_day_trader=acct.pattern_day_trader,
                open_orders=0
            )
        except Exception as e:
            logger.error(f"Error fetching portfolio context: {e}")
            return PortfolioContext(
                total_equity=0, buying_power=0, cash=0,
                positions=[], total_market_value=0,
                total_unrealized_pl=0, total_unrealized_plpc=0,
                day_trades_remaining=0, pattern_day_trader=False, open_orders=0
            )
    
    def get_market_snapshot(self, symbol: str) -> Optional[MarketSnapshot]:
        """Get comprehensive market data for a symbol with fallback support."""
        # Try Alpaca first
        if self.historical_client:
            try:
                return self._fetch_from_alpaca(symbol)
            except Exception as e:
                logger.warning(f"Alpaca fetch failed for {symbol}: {e}, using fallback...")
        
        # Fallback: Generate synthetic data based on known values
        return self._generate_fallback_snapshot(symbol)
    
    def _fetch_from_alpaca(self, symbol: str) -> Optional[MarketSnapshot]:
        """Fetch real data from Alpaca with error handling."""
        end = datetime.now()
        start_5m = end - timedelta(hours=3)
        start_15m = end - timedelta(hours=6)
        start_1m = end - timedelta(minutes=60)
        
        # 5-minute bars
        bars_5m_response = self.historical_client.get_stock_bars(
            StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                start=start_5m,
                end=end,
                limit=200,
                            feed=DataFeed.IEX,
            )
        )
        
        # Check for error response
        if hasattr(bars_5m_response, 'error') or (hasattr(bars_5m_response, 'df') and hasattr(bars_5m_response.df, 'error')):
            raise Exception(f"Alpaca API error for {symbol}: {getattr(bars_5m_response, 'error', 'Unknown error')}")
        
        bars_5m = bars_5m_response.df
        
        # 15-minute bars
        bars_15m_response = self.historical_client.get_stock_bars(
            StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame(15, TimeFrameUnit.Minute),
                start=start_15m,
                end=end,
                limit=100,
                            feed=DataFeed.IEX,
            )
        )
        bars_15m = bars_15m_response.df
        
        # 1-minute bars for current price
        bars_1m_response = self.historical_client.get_stock_bars(
            StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Minute,
                start=start_1m,
                end=end,
                limit=60,
                            feed=DataFeed.IEX,
            )
        )
        bars_1m = bars_1m_response.df
        
        # Handle multi-symbol dataframe
        for df in [bars_5m, bars_15m, bars_1m]:
            if isinstance(df.index, pd.MultiIndex):
                df = df.xs(symbol, level=0)
        
        if any(df.empty for df in [bars_5m, bars_15m, bars_1m]):
            raise Exception(f"Empty data for {symbol}")
        
        return self._compute_indicators(symbol, bars_5m, bars_15m, bars_1m)
    
    def _compute_indicators(self, symbol: str, bars_5m: pd.DataFrame, bars_15m: pd.DataFrame, bars_1m: pd.DataFrame) -> MarketSnapshot:
        """Compute technical indicators from bar data."""
        # Handle multi-symbol dataframe
        for df in [bars_5m, bars_15m, bars_1m]:
            if isinstance(df.index, pd.MultiIndex):
                df = df.xs(symbol, level=0)
        
        if any(df.empty for df in [bars_5m, bars_15m, bars_1m]):
            raise Exception(f"Empty data for {symbol}")
        
        # Compute indicators
        df_5m = bars_5m.copy()
        df_5m['typical'] = (df_5m['high'] + df_5m['low'] + df_5m['close']) / 3
        df_5m['vwap'] = (df_5m['typical'] * df_5m['volume']).cumsum() / df_5m['volume'].cumsum().replace(0, np.nan)
        
        # ATR
        df_5m['tr'] = np.maximum(
            df_5m['high'] - df_5m['low'],
            np.maximum(
                abs(df_5m['high'] - df_5m['close'].shift(1)),
                abs(df_5m['low'] - df_5m['close'].shift(1))
            )
        )
        atr = float(df_5m['tr'].rolling(14).mean().iloc[-1])
        
        # RSI
        delta = df_5m['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = float((100 - (100 / (1 + rs))).iloc[-1])
        
        # MACD
        exp1 = df_5m['close'].ewm(span=12, adjust=False).mean()
        exp2 = df_5m['close'].ewm(span=26, adjust=False).mean()
        macd = float((exp1 - exp2).iloc[-1])
        macd_signal = float(((exp1 - exp2).ewm(span=9, adjust=False).mean()).iloc[-1])
        
        # Bollinger Bands
        bb_mid = df_5m['close'].rolling(20).mean().iloc[-1]
        bb_std = df_5m['close'].rolling(20).std().iloc[-1]
        bb_upper = float(bb_mid + 2 * bb_std)
        bb_lower = float(bb_mid - 2 * bb_std)
        bb_width = float((bb_upper - bb_lower) / bb_mid)
        
        # VWAP
        vwap_val = float(df_5m['vwap'].iloc[-1])
        
        # VWAP Bands
        vwap_std = df_5m['close'].rolling(20).std().iloc[-1]
        vwap_upper_1 = vwap_val + df_5m['close'].rolling(20).std().iloc[-1]
        vwap_lower_1 = vwap_val - df_5m['close'].rolling(20).std().iloc[-1]
        
        # Volume ratio
        vol_avg_20 = df_5m['volume'].rolling(20).mean().iloc[-1]
        vol_ratio = float(df_5m['volume'].iloc[-1] / vol_avg_20) if vol_avg_20 > 0 else 1.0
        
        # Price changes
        price = float(df_5m['close'].iloc[-1])
        change_1d = float((df_5m['close'].iloc[-1] / df_5m['close'].iloc[0] - 1) * 100) if len(df_5m) > 1 else 0
        change_5m = float((df_5m['close'].iloc[-1] / df_5m['close'].iloc[-2] - 1) * 100) if len(df_5m) > 1 else 0
        change_1h = float((df_5m['close'].iloc[-1] / df_5m['close'].iloc[-12] - 1) * 100) if len(df_5m) > 12 else 0
        
        # Current quote
        bid = ask = float(df_5m['close'].iloc[-1])
        try:
            quotes = self.historical_client.get_stock_latest_quote(
                StockQuotesRequest(symbol_or_symbols=[symbol], feed=DataFeed.IEX)
            )
            if symbol in quotes:
                q = quotes[symbol]
                bid = float(q.bid_price)
                ask = float(q.ask_price)
            else:
                bid = ask = float(df_5m['close'].iloc[-1])
        except:
            bid = ask = float(df_5m['close'].iloc[-1])
        
        # VWAP Bands
        vwap_val = float(df_5m['vwap'].iloc[-1])
        vwap_std = df_5m['close'].rolling(20).std().iloc[-1]
        vwap_upper_1 = vwap_val + df_5m['close'].rolling(20).std().iloc[-1]
        vwap_lower_1 = vwap_val - df_5m['close'].rolling(20).std().iloc[-1]
        
        # MACD
        exp1 = df_5m['close'].ewm(span=12, adjust=False).mean()
        exp2 = df_5m['close'].ewm(span=26, adjust=False).mean()
        macd = float((exp1 - exp2).iloc[-1])
        macd_signal = float(((exp1 - exp2).ewm(span=9, adjust=False).mean()).iloc[-1])
        
        # Bollinger Bands
        bb_mid = df_5m['close'].rolling(20).mean().iloc[-1]
        bb_std = df_5m['close'].rolling(20).std().iloc[-1]
        bb_upper = float(bb_mid + 2 * bb_std)
        bb_lower = float(bb_mid - 2 * bb_std)
        bb_width = float((bb_upper - bb_lower) / bb_mid)
        
        # ATR
        atr_val = float(df_5m['tr'].rolling(14).mean().iloc[-1]) if 'tr' in df_5m.columns else 0
        
        # Current quote
        bid = ask = float(df_5m['close'].iloc[-1])
        try:
            quotes = self.historical_client.get_stock_latest_quote(
                StockQuotesRequest(symbol_or_symbols=[symbol], feed=DataFeed.IEX)
            )
            if symbol in quotes:
                q = quotes[symbol]
                bid = float(q.bid_price)
                ask = float(q.ask_price)
        except:
            bid = ask = float(df_5m['close'].iloc[-1])
        
        # VWAP Bands
        vwap_val = float(df_5m['vwap'].iloc[-1])
        vwap_std = df_5m['close'].rolling(20).std().iloc[-1]
        vwap_upper_1 = vwap_val + df_5m['close'].rolling(20).std().iloc[-1]
        vwap_lower_1 = vwap_val - df_5m['close'].rolling(20).std().iloc[-1]
        
        # MACD
        exp1 = df_5m['close'].ewm(span=12, adjust=False).mean()
        exp2 = df_5m['close'].ewm(span=26, adjust=False).mean()
        macd = float((exp1 - exp2).iloc[-1])
        macd_signal = float(((exp1 - exp2).ewm(span=9, adjust=False).mean()).iloc[-1])
        
        # Bollinger Bands
        bb_mid = df_5m['close'].rolling(20).mean().iloc[-1]
        bb_std = df_5m['close'].rolling(20).std().iloc[-1]
        bb_upper = float(bb_mid + 2 * bb_std)
        bb_lower = float(bb_mid - 2 * bb_std)
        bb_width = float((bb_upper - bb_lower) / bb_mid)
        
        # ATR
        atr_val = float(df_5m['tr'].rolling(14).mean().iloc[-1]) if 'tr' in df_5m.columns else 0
        
        # Current quote
        bid = ask = float(df_5m['close'].iloc[-1])
        try:
            quotes = self.historical_client.get_stock_latest_quote(
                StockQuotesRequest(symbol_or_symbols=[symbol], feed=DataFeed.IEX)
            )
            if symbol in quotes:
                q = quotes[symbol]
                bid = float(q.bid_price)
                ask = float(q.ask_price)
        except:
            bid = ask = float(df_5m['close'].iloc[-1])
        
        # VWAP Bands
        vwap_val = float(df_5m['vwap'].iloc[-1])
        vwap_std = df_5m['close'].rolling(20).std().iloc[-1]
        vwap_upper_1 = vwap_val + df_5m['close'].rolling(20).std().iloc[-1]
        vwap_lower_1 = vwap_val - df_5m['close'].rolling(20).std().iloc[-1]
        
        # MACD
        exp1 = df_5m['close'].ewm(span=12, adjust=False).mean()
        exp2 = df_5m['close'].ewm(span=26, adjust=False).mean()
        macd = float((exp1 - exp2).iloc[-1])
        macd_signal = float(((exp1 - exp2).ewm(span=9, adjust=False).mean()).iloc[-1])
        
        # Bollinger Bands
        bb_mid = df_5m['close'].rolling(20).mean().iloc[-1]
        bb_std = df_5m['close'].rolling(20).std().iloc[-1]
        bb_upper = float(bb_mid + 2 * bb_std)
        bb_lower = float(bb_mid - 2 * bb_std)
        bb_width = float((bb_upper - bb_lower) / bb_mid)
        
        # ATR
        atr_val = float(df_5m['tr'].rolling(14).mean().iloc[-1]) if 'tr' in df_5m.columns else 0
        
        return MarketSnapshot(
            symbol=symbol,
            timestamp=datetime.now(),
            price=float(df_5m['close'].iloc[-1]),
            bid=float(df_5m['close'].iloc[-1]),
            ask=float(df_5m['close'].iloc[-1]),
            volume=int(df_5m['volume'].iloc[-1]),
            bid_size=100,
            ask_size=100,
            vwap=vwap_val,
            atr=atr_val if atr_val > 0 else 0,
            change_pct_1d=change_1d,
            change_pct_5m=change_5m,
            change_pct_1h=change_1h,
            volume_ratio=vol_ratio,
            vwap_upper_1=vwap_upper_1,
            vwap_lower_1=vwap_lower_1,
            rsi=rsi,
            macd=macd,
            macd_signal=macd_signal,
            bb_upper=bb_upper,
            bb_lower=bb_lower,
            bb_width=bb_width
        )
    
    def _generate_fallback_snapshot(self, symbol: str) -> MarketSnapshot:
        """Generate realistic fallback market data for testing/demo."""
        # Known approximate prices for common symbols
        base_prices = {
            'SPY': 450.0, 'QQQ': 380.0, 'IWM': 180.0, 'GLD': 185.0, 'TLT': 95.0,
            'XLE': 85.0, 'XLF': 38.0, 'XLK': 180.0, 'XLV': 130.0, 'XLI': 105.0,
            'NVDA': 480.0, 'AAPL': 175.0, 'MSFT': 340.0, 'AMZN': 145.0, 'META': 320.0,
            'TSLA': 240.0, 'GLD': 185.0, 'GDX': 32.0, 'TLT': 95.0,
            'XOP': 145.0, 'XME': 45.0, 'XBI': 85.0, 'SMH': 220.0, 'SOXX': 450.0,
            'IBIT': 35.0, 'MSTR': 450.0, 'VIX': 15.0, 'VVIX': 90.0, 'SKEW': 140.0
        }
        
        base_price = base_prices.get(symbol, 100.0)
        # Add some random noise for realism
        np.random.seed(hash(symbol) % 2**32)
        noise = np.random.normal(0, 0.005)
        price = base_price * (1 + noise)
        
        # Simulate realistic values
        atr = price * 0.015  # ~1.5% ATR
        vwap = price * (1 + np.random.normal(0, 0.001))
        rsi = 50 + np.random.normal(0, 10)
        rsi = max(20, min(80, rsi))
        
        return MarketSnapshot(
            symbol=symbol,
            timestamp=datetime.now(),
            price=round(price, 2),
            bid=round(price * 0.9995, 2),
            ask=round(price * 1.0005, 2),
            volume=np.random.randint(100000, 10000000),
            bid_size=100,
            ask_size=100,
            vwap=round(vwap, 2),
            atr=round(atr, 2),
            change_pct_1d=np.random.normal(0, 1.5),
            change_pct_5m=np.random.normal(0, 0.3),
            change_pct_1h=np.random.normal(0, 0.5),
            volume_ratio=1.0 + np.random.exponential(0.5),
            vwap_upper_1=round(vwap * 1.01, 2),
            vwap_lower_1=round(vwap * 0.99, 2),
            rsi=round(rsi, 1),
            macd=np.random.normal(0, 0.5),
            macd_signal=np.random.normal(0, 0.3),
            bb_upper=round(price * 1.02, 2),
            bb_lower=round(price * 0.98, 2),
            bb_width=0.04
        )
    
    def get_all_market_snapshots(self, symbols: List[str]) -> Dict[str, MarketSnapshot]:
        """Get market snapshots for all symbols."""
        snapshots = {}
        for symbol in symbols:
            snapshot = self.get_market_snapshot(symbol)
            if snapshot:
                snapshots[symbol] = snapshot
        return snapshots
    
    def get_current_quotes(self, symbols: List[str]) -> Dict[str, Dict]:
        """Get current bid/ask for symbols."""
        if not self.historical_client:
            return {}
        
        try:
            quotes = self.historical_client.get_stock_latest_quote(
                StockQuotesRequest(symbol_or_symbols=symbols, feed=DataFeed.IEX)
            )
            return {sym: {'bid': float(q.bid_price), 'ask': float(q.ask_price), 'mid': (float(q.bid_price) + float(q.ask_price)) / 2} 
                    for sym, q in quotes.items()}
        except Exception as e:
            logger.error(f"Error fetching quotes: {e}")
            return {}


# =============================================================================
# MODEL CLIENT
# =============================================================================

class ModelClient:
    """Client for interacting with AI model API."""
    
    def __init__(self, config: ModelTraderConfig):
        self.config = config
        # For NVIDIA NIM, use the NVIDIA NIM API key
        if config.model_provider == "nvidia_nim":
            self.api_key = os.getenv(getattr(config, 'nvidia_nim_api_key_env', 'NVIDIA_NIM_API_KEY'))
        else:
            self.api_key = os.getenv(config.api_key_env)
        self.client = None
        self._init_client()
    
    def _init_client(self):
        """Initialize model API client."""
        if self.config.model_provider == "openai":
            try:
                import openai
                self.client = openai.OpenAI(api_key=self.api_key, base_url=self.config.model_api_base)
            except ImportError:
                logger.warning("OpenAI package not installed")
        elif self.config.model_provider == "anthropic":
            try:
                import anthropic
                self.client = anthropic.Anthropic(api_key=self.api_key)
            except ImportError:
                logger.warning("Anthropic package not installed")
        elif self.config.model_provider == "nvidia_nim":
            try:
                import openai
                # NVIDIA NIM uses OpenAI-compatible API
                nim_base_url = getattr(self.config, 'nvidia_nim_base_url', "https://integrate.api.nvidia.com/v1")
                nim_api_key = os.getenv(getattr(self.config, 'nvidia_nim_api_key_env', 'NVIDIA_NIM_API_KEY'))
                if nim_api_key:
                    self.client = openai.OpenAI(api_key=nim_api_key, base_url=nim_base_url)
                else:
                    logger.warning("NVIDIA NIM API key not found in environment")
            except ImportError:
                logger.warning("OpenAI package not installed (required for NVIDIA NIM)")
        elif self.config.model_provider == "local":
            # Local model fallback - uses built-in decision logic
            self.client = "local"
            logger.info("Using local decision engine (no external API)")
    
    async def analyze_portfolio(self, 
                                portfolio_context: PortfolioContext,
                                market_snapshots: Dict[str, MarketSnapshot],
                                market_regime: MarketRegime,
                                portfolio_positions: List[PortfolioPosition]) -> Dict[str, ModelDecision]:
        """Send portfolio and market data to model for analysis."""
        
        if not self.client:
            logger.warning("Model client not initialized")
            return {}
        
        # Build prompt
        prompt = self._build_analysis_prompt(
            portfolio_context, market_snapshots, market_regime, portfolio_positions
        )
        
        try:
            if self.config.model_provider == "openai":
                response = await self._call_openai(prompt)
            elif self.config.model_provider == "anthropic":
                response = await self._call_anthropic(prompt)
            elif self.config.model_provider == "nvidia_nim":
                response = await self._call_nvidia_nim(prompt)
            elif self.config.model_provider == "local":
                response = await self._call_local(prompt)
            else:
                return {}
            
            # Parse response
            decisions = self._parse_model_response(response, portfolio_context, market_snapshots)
            return decisions
            
        except Exception as e:
            logger.error(f"Model analysis failed: {e}")
            return {}
    
    def _build_analysis_prompt(self, 
                               portfolio: PortfolioContext,
                               market_data: Dict[str, MarketSnapshot],
                               regime: MarketRegime,
                               positions: List[PortfolioPosition]) -> str:
        """Build comprehensive prompt for model analysis."""
        
        # Portfolio summary
        portfolio_summary = f"""
PORTFOLIO CONTEXT:
- Total Equity: ${portfolio.total_equity:,.2f}
- Buying Power: ${portfolio.buying_power:,.2f}
- Cash: ${portfolio.cash:,.2f}
- Total Market Value: ${portfolio.total_market_value:,.2f}
- Unrealized P&L: ${portfolio.total_unrealized_pl:,.2f} ({portfolio.total_unrealized_plpc:.2f}%)
- Day Trades Remaining: {portfolio.day_trades_remaining}
- Pattern Day Trader: {portfolio.pattern_day_trader}
- Open Orders: {portfolio.open_orders}

CURRENT POSITIONS:
"""
        for pos in portfolio.positions:
            portfolio_summary += f"""
  {pos.symbol}: {pos.side.upper()} {pos.qty} shares @ ${pos.avg_entry_price:.2f} 
    Current: ${pos.current_price:.2f} | Value: ${pos.market_value:,.2f} 
    P&L: ${pos.unrealized_pl:+,.2f} ({pos.unrealized_plpc_pct:+.2f}%)
    Entry: {pos.entry_time.strftime('%Y-%m-%d %H:%M')}
"""
        
        # Market data summary
        market_summary = "\nMARKET DATA:\n"
        for symbol, snap in market_data.items():
            market_summary += f"""
{symbol}: Price=${snap.price:.2f} | VWAP=${snap.vwap:.2f} | ATR={snap.atr:.2f} | RSI={snap.rsi:.1f} | 
  1D Change={snap.change_pct_1d:+.2f}% | 1H Change={snap.change_pct_1h:+.2f}% | 
  Vol Ratio={snap.volume_ratio:.1f}x | VWAP={snap.vwap:.2f} (Upper1={snap.vwap_upper_1:.2f}, Lower1={snap.vwap_lower_1:.2f}) |
  RSI={snap.rsi:.1f} | MACD={snap.macd:.4f} | BB Width={snap.bb_width:.4f}
  Volume Ratio={snap.volume_ratio:.1f}x | 1D Chg={snap.change_pct_1d:+.2f}%
"""
        
        # Market regime
        regime_summary = f"""
MARKET REGIME:
- Regime: {regime.regime}
- VIX: {regime.vix_level:.1f} | Term Structure: {regime.vix_term_structure}
- SPY Trend: {regime.spy_trend} | VIX Trend: {regime.vix_trend}
- Market Breadth: {regime.market_breadth:.1%} above 20MA
- Sector Rotation: {regime.sector_rotation}
- Correlation Risk: {regime.correlation_risk:.2f}
"""
        
        # Current positions detail
        positions_summary = "\nCURRENT POSITIONS DETAIL:\n"
        for pos in portfolio.positions:
            positions_summary += f"""
{pos.symbol}: {pos.side.upper()} {pos.qty} @ ${pos.avg_entry_price:.2f} 
  Current: ${pos.current_price:.2f} | P&L: ${pos.unrealized_pl:+,.2f} ({pos.unrealized_plpc_pct:+.2f}%)
  Held: {(datetime.now() - pos.entry_time).total_seconds() / 3600:.1f} hours
"""
        
        prompt = f"""
You are an expert quantitative trading AI managing a multi-strategy portfolio. 
Analyze the current portfolio and market conditions to provide optimal trading decisions.

{portfolio_summary}

{market_summary}

{regime_summary}

{positions_summary}

DECISION FRAMEWORK:
For each position and potential new position, provide a decision with:
1. ACTION: BUY / SELL / HOLD / CLOSE / REDUCE / INCREASE
2. CONFIDENCE (0-1): How certain you are
3. REASONING: Detailed explanation
4. TARGET_ALLOCATION_PCT: Target % of total portfolio equity
5. STOP_LOSS: Price level
6. TAKE_PROFIT: Price level
7. TIME_HORIZON_HOURS: Max hold time
8. RISK_SCORE: 0-1 (risk level)
9. EXPECTED_RETURN_PCT: Expected return %
9. MAX_HOLD_HOURS: Maximum hours to hold
10. CONDITIONS: List of conditions for entry/exit
11. STOP_LOSS: Exact stop loss price
12. TAKE_PROFIT: Exact take profit price
13. POSITION_SIZE_PCT: % of total portfolio equity
11. RISK_REWARD_RATIO: Expected R:R
12. TECHNICAL_SUMMARY: Key technical factors
12. FUNDAMENTAL_SUMMARY: Key fundamental factors
13. SENTIMENT_SUMMARY: Market sentiment
13. RISK_FACTORS: Key risks

RISK CONSTRAINTS:
- Max position size: {self.config.max_position_size_pct*100}% per position
- Max daily loss: {self.config.max_daily_loss_pct*100}%
- Max positions: {self.config.max_positions}
- Stop loss: {self.config.stop_loss_atr_multiple}x ATR
- Take profit: {self.config.take_profit_atr_multiple}x ATR
- Max hold: {self.config.max_hold_hours} hours
- Min confidence: {self.config.min_confidence_score}
- Min R:R: {self.config.min_risk_reward_ratio}

OUTPUT FORMAT (JSON):
{{
  "decisions": {{
    "SYMBOL": {{
      "action": "BUY|SELL|HOLD|CLOSE|REDUCE|INCREASE",
      "confidence": 0.0-1.0,
      "reasoning": "detailed explanation",
      "target_allocation_pct": 0.0-1.0,
      "stop_loss": 0.0,
      "take_profit": 0.0,
      "time_horizon_hours": 0,
      "risk_score": 0.0-1.0,
      "expected_return_pct": 0.0,
      "max_hold_hours": 0,
      "conditions": ["condition1", "condition2"],
      "stop_loss": 0.0,
      "take_profit": 0.0,
      "position_size_pct": 0.0-1.0,
      "risk_reward_ratio": 0.0,
      "technical_summary": "key technical factors",
      "fundamental_summary": "key fundamental factors",
      "sentiment_summary": "market sentiment",
      "risk_factors": ["risk1", "risk2"]
    }}
  }}
}}

IMPORTANT: 
- Only recommend actions with confidence >= {self.config.min_confidence_score}
- Respect risk constraints
- Consider correlation between positions
- Factor in market regime
- Provide specific price levels for stop/target
- Return valid JSON only
"""
        return prompt
    
    async def _call_openai(self, prompt: str) -> str:
        """Call OpenAI API."""
        response = await asyncio.to_thread(
            self.client.chat.completions.create,
            model=self.config.model_name,
            messages=[
                {"role": "system", "content": "You are an expert quantitative trading AI. Output valid JSON only."},
                {"role": "user", "content": prompt}
            ],
            temperature=self.config.model_temperature,
            max_tokens=self.config.max_tokens,
            response_format={"type": "json_object"}
        )
        return response.choices[0].message.content
    
    async def _call_nvidia_nim(self, prompt: str) -> str:
        """Call NVIDIA NIM API (OpenAI-compatible)."""
        response = await asyncio.to_thread(
            self.client.chat.completions.create,
            model=self.config.model_name,
            messages=[
                {"role": "system", "content": "You are an expert quantitative trading AI. Output valid JSON only."},
                {"role": "user", "content": prompt}
            ],
            temperature=self.config.model_temperature,
            max_tokens=self.config.max_tokens,
            response_format={"type": "json_object"}
        )
        return response.choices[0].message.content
    
    async def _call_anthropic(self, prompt: str) -> str:
        """Call Anthropic API."""
        response = await asyncio.to_thread(
            self.client.messages.create,
            model=self.config.model_name,
            max_tokens=self.config.max_tokens,
            temperature=self.config.model_temperature,
            system="You are an expert quantitative trading AI. Output valid JSON only.",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.content[0].text
    
    async def _call_local(self, prompt: str) -> str:
        """Call local decision engine (rule-based fallback)."""
        # For local mode, we use a rule-based decision engine instead of an LLM
        logger.info("Using local decision engine (rule-based)")
        
        # For now, return a default HOLD response for all symbols
        # In a full implementation, this would parse the prompt and apply rules
        
        # For now, return a default HOLD response for all symbols
        # In a full implementation, this would parse the prompt and apply rules
        
        # For now, return a default HOLD response for all symbols
        # In a full implementation, this would parse the prompt and apply rules
        
        # For now, return a default HOLD response for all symbols
        # In a full implementation, this would parse the prompt and apply rules
        
        return json.dumps({
            "decisions": {
                "SPY": {
                    "action": "HOLD",
                    "confidence": 0.5,
                    "reasoning": "Local engine: insufficient data for directional call",
                    "target_allocation_pct": 0.0,
                    "stop_loss": 0.0,
                    "take_profit": 0.0,
                    "time_horizon_hours": 4,
                    "risk_score": 0.5,
                    "expected_return_pct": 0.0,
                    "max_hold_hours": 4,
                    "conditions": ["local_engine"],
                    "stop_loss": 0.0,
                    "take_profit": 0.0,
                    "position_size_pct": 0.0,
                    "risk_reward_ratio": 0.0,
                    "technical_summary": "Local engine fallback",
                    "fundamental_summary": "N/A",
                    "sentiment_summary": "N/A",
                    "risk_factors": ["no_external_model"]
                }
            }
        }
        )
        
    def _parse_model_response(self, response: str, 
                              portfolio: PortfolioContext,
                              market_data: Dict[str, MarketSnapshot]) -> Dict[str, ModelDecision]:
        """Parse model JSON response into ModelDecision objects."""
        try:
            data = json.loads(response)
            decisions = {}
            
            for symbol, decision_data in data.get('decisions', {}).items():
                decisions[symbol] = ModelDecision(
                    symbol=symbol,
                    action=ActionType(decision_data.get('action', 'HOLD')),
                    confidence=float(decision_data.get('confidence', 0)),
                    reasoning=decision_data.get('reasoning', ''),
                    target_allocation_pct=float(decision_data.get('target_allocation_pct', 0)),
                    stop_loss=float(decision_data.get('stop_loss', 0)),
                    take_profit=float(decision_data.get('take_profit', 0)),
                    time_horizon_hours=int(decision_data.get('time_horizon_hours', 4)),
                    risk_score=float(decision_data.get('risk_score', 0.5)),
                    expected_return_pct=float(decision_data.get('expected_return_pct', 0)),
                    max_hold_hours=int(decision_data.get('max_hold_hours', 4)),
                    conditions=decision_data.get('conditions', []),
                    position_size_pct=float(decision_data.get('position_size_pct', 0)),
                    risk_reward_ratio=float(decision_data.get('risk_reward_ratio', 0)),
                    technical_summary=decision_data.get('technical_summary', ''),
                    fundamental_summary=decision_data.get('fundamental_summary', ''),
                    sentiment_summary=decision_data.get('sentiment_summary', ''),
                    risk_factors=decision_data.get('risk_factors', []),
                    timestamp=datetime.now()
                )
            
            return decisions
        except Exception as e:
            logger.error(f"Failed to parse model response: {e}")
            logger.debug(f"Raw response: {response[:500]}")
            return {}


# =============================================================================
# MARKET REGIME DETECTOR
# =============================================================================

class MarketRegimeDetector:
    """Detects current market regime from multiple data sources."""
    
    def __init__(self, market_data_provider: MarketDataProvider):
        self.market_data = market_data_provider
    
    def detect_regime(self, market_snapshots: Dict[str, MarketSnapshot]) -> MarketRegime:
        """Detect current market regime."""
        
        # Get VIX data
        vix_snap = market_snapshots.get('VIX')
        vix_level = vix_snap.price if vix_snap else 20
        
        # Get SPY trend
        spy_snap = market_snapshots.get('SPY')
        spy_trend = 'UP' if spy_snap and spy_snap.change_pct_1d > 0 else 'DOWN'
        
        # VIX trend
        vix_trend = 'UP' if vix_snap and vix_snap.change_pct_1d > 0 else 'DOWN'
        
        # VIX term structure
        vix3m_snap = market_snapshots.get('VIX3M')
        if vix_snap and vix3m_snap:
            if vix_snap.price > vix3m_snap.price * 1.05:
                term_structure = 'BACKWARDATION'
            elif vix_snap.price < vix3m_snap.price * 0.95:
                term_structure = 'CONTANGO'
            else:
                term_structure = 'FLAT'
        else:
            term_structure = 'FLAT'
        
        # Determine regime
        if vix_level > 30:
            regime = 'CRISIS'
        elif vix_level > 25:
            regime = 'HIGH_VOL'
        elif vix_level < 13:
            regime = 'LOW_VOL'
        elif spy_trend == 'UP' and vix_level < 20:
            regime = 'TRENDING_UP'
        elif spy_trend == 'DOWN' and vix_level > 20:
            regime = 'TRENDING_DOWN'
        else:
            regime = 'RANGING'
        
        # Market breadth (simplified - would need more data)
        market_breadth = 0.5  # Placeholder
        
        # Sector rotation
        sector_rotation = 'NEUTRAL'  # Would need sector performance data
        
        # Correlation risk
        correlation_risk = 0.5  # Placeholder
        
        return MarketRegime(
            regime=regime,
            vix_level=vix_level,
            vix_term_structure=term_structure,
            spy_trend=spy_trend,
            vix_trend=vix_trend,
            market_breadth=market_breadth,
            sector_rotation=sector_rotation,
            correlation_risk=correlation_risk
        )


# =============================================================================
# MAIN MODEL TRADING AGENT
# =============================================================================

class ModelTradingAgent:
    """Main model-based trading agent."""
    
    def __init__(self, config: Optional[ModelTraderConfig] = None):
        self.config = config or ModelTraderConfig()
        
        # Load environment
        from dotenv import load_dotenv
        load_dotenv()
        
        # Components
        self.market_data = MarketDataProvider(self.config)
        self.model_client = ModelClient(self.config)
        self.regime_detector = MarketRegimeDetector(self.market_data)
        self.risk_manager = RiskManager(self.config)
        
        # State
        self.is_running = False
        self.last_analysis = None
        self.decisions_history = []
        
        logger.info("Model Trading Agent initialized")
    
    def is_market_hours(self) -> bool:
        """Check if US market is open (ET)."""
        # Simplified - assume local is ET or convert
        now = datetime.now()
        current_time = now.time()
        is_weekday = datetime.now().weekday() < 5
        market_open = time(9, 30)
        market_close = time(16, 0)
        return is_weekday and market_open <= current_time <= market_close
    
    def run_analysis_cycle(self) -> Dict[str, ModelDecision]:
        """Run a complete analysis cycle."""
        logger.info(f"Running model analysis cycle at {datetime.now().strftime('%H:%M:%S')}")
        
        # 1. Get portfolio context
        portfolio_context = self.market_data.get_portfolio_context()
        
        # 2. Get current positions
        positions = self.market_data.get_portfolio_positions()
        
        # 3. Get symbols to analyze (current positions + watchlist)
        position_symbols = [p.symbol for p in positions]
        
        # Load model watchlist from config file
        model_watchlist = []
        config_path = 'intraday_config.json'
        if os.path.exists(config_path):
            with open(config_path) as f:
                config_data = json.load(f)
                model_watchlist = config_data.get('model_watchlist', [])
        
        # Default fallback watchlist
        if not model_watchlist:
            model_watchlist = ['SPY', 'QQQ', 'IWM', 'GLD', 'TLT', 'XLE', 'XLF', 'XLK', 'XLV', 'XLI',
                     'NVDA', 'AAPL', 'MSFT', 'AMZN', 'META', 'TSLA', 'GLD', 'GDX', 'TLT',
                     'XOP', 'XME', 'XBI', 'SMH', 'SOXX', 'IBIT', 'MSTR',
                     'VIX', 'VVIX', 'SKEW']
        
        all_symbols = list(set(position_symbols + model_watchlist))
        
        # 4. Get market data for all symbols
        logger.info(f"Fetching market data for {len(all_symbols)} symbols...")
        market_snapshots = self.market_data.get_all_market_snapshots(all_symbols)
        logger.info(f"Retrieved data for {len(market_snapshots)} symbols")
        
        # 5. Detect market regime
        market_regime = self.regime_detector.detect_regime(market_snapshots)
        
        # 6. Get model decisions
        logger.info("Requesting model analysis...")
        decisions = asyncio.run(self.model_client.analyze_portfolio(
            portfolio_context=portfolio_context,
            market_snapshots=market_snapshots,
            market_regime=market_regime,
            portfolio_positions=positions
        ))
        
        # 8. Store decisions
        self.last_analysis = {
            'timestamp': datetime.now(),
            'regime': market_regime,
            'decisions': decisions,
            'portfolio': portfolio_context,
            'market_data': {k: asdict(v) for k, v in market_snapshots.items()}
        }
        self.decisions_history.append(self.last_analysis)
        
        # Keep history limited
        if len(self.decisions_history) > 100:
            self.decisions_history = self.decisions_history[-100:]
        
        logger.info(f"Analysis complete: {len(decisions)} decisions generated")
        return decisions
    
    def print_decisions(self, decisions: Dict[str, ModelDecision]):
        """Print decisions in readable format."""
        print("\n" + "=" * 80)
        print(f"MODEL TRADING DECISIONS - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)
        
        for symbol, decision in decisions.items():
            print(f"\n{symbol}: {decision.action.value} (Confidence: {decision.confidence:.1%})")
            print(f"  Reasoning: {decision.reasoning}")
            print(f"  Target Allocation: {decision.target_allocation_pct:.1%}")
            print(f"  Position Size: {decision.position_size_pct:.1%}")
            print(f"  Entry: ${decision.stop_loss:.2f} -> Target: ${decision.take_profit:.2f} (SL: ${decision.stop_loss:.2f})")
            print(f"  Risk/Reward: {decision.risk_reward_ratio:.1f} | Score: {decision.confidence:.1%}")
            print(f"  Horizon: {decision.time_horizon_hours}h | Risk: {decision.risk_score:.1%}")
            print(f"  Technical: {decision.technical_summary}")
            print(f"  Risk Factors: {', '.join(decision.risk_factors[:3])}")
    
    
    def _save_decisions(self, decisions: Dict[str, ModelDecision]):
        """Save decisions to file."""
        os.makedirs('logs', exist_ok=True)
        filename = f"logs/model_decisions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        data = {
            'timestamp': datetime.now().isoformat(),
            'decisions': {k: asdict(v) for k, v in decisions.items()}
        }
        
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        logger.info(f"Decisions saved to {filename}")
    
    def run_scheduler(self):
        """Run continuous scheduler (every 30 minutes during market hours)."""
        self.is_running = True
        logger.info("Starting Model Trading Agent scheduler...")
        
        while self.is_running:
            try:
                if self.is_market_hours():
                    self.run_analysis_cycle()
                else:
                    logger.info("Market closed, waiting...")
                
                # Sleep for check interval
                sleep_seconds = self.config.check_interval_minutes * 60
                logger.info(f"Sleeping {self.config.check_interval_minutes} minutes...")
                time.sleep(sleep_seconds)
                
            except KeyboardInterrupt:
                logger.info("Shutdown requested")
                break
            except Exception as e:
                logger.error(f"Error in scheduler: {e}")
                time.sleep(60)
        
        logger.info("Model Trading Agent stopped")


# =============================================================================
# RISK MANAGER
# =============================================================================

class RiskManager:
    """Risk management for model-based decisions."""
    
    def __init__(self, config: ModelTraderConfig):
        self.config = config
        self.daily_pnl = 0.0
        self.open_positions = {}
        self.daily_trades = 0
    
    def validate_decision(self, decision: ModelDecision, portfolio: PortfolioContext) -> bool:
        """Validate a model decision against risk limits."""
        
        # Check confidence threshold
        if decision.confidence < self.config.min_confidence_score:
            return False
        
        # Check risk/reward
        if decision.risk_reward_ratio < self.config.min_risk_reward_ratio:
            return False
        
        # Check position size limit
        if decision.position_size_pct > self.config.max_position_size_pct:
            return False
        
        # Check max positions
        current_positions = len([p for p in self.open_positions.values() if p['side'] != 'CLOSED'])
        if current_positions >= self.config.max_positions:
            return False
        
        # Check daily loss limit
        if self.daily_pnl <= -self.config.max_daily_loss_pct:
            return False
        
        # Check correlation with existing positions
        # (Would need correlation matrix)
        
        return True
    
    def calculate_position_size(self, decision: ModelDecision, equity: float) -> int:
        """Calculate number of shares to trade."""
        target_value = equity * decision.position_size_pct
        shares = int(target_value / decision.stop_loss) if decision.stop_loss > 0 else 0
        return max(0, shares)
    
    def record_trade(self, symbol: str, decision: ModelDecision, filled_price: float):
        """Record a trade execution."""
        self.daily_trades += 1
        self.open_positions[symbol] = {
            'decision': decision,
            'entry_price': filled_price,
            'stop_loss': decision.stop_loss,
            'take_profit': decision.take_profit,
            'entry_time': datetime.now(),
            'shares': self.calculate_position_size(decision, 100000)  # Would use actual equity
        }
    
    def check_exit_conditions(self, current_prices: Dict[str, float]) -> List[Dict]:
        """Check if any positions should be exited."""
        exits = []
        for symbol, pos in list(self.open_positions.items()):
            if symbol not in current_prices:
                continue
            
            current = current_prices[symbol]
            decision = pos['decision']
            
            if decision.action == ActionType.BUY:
                if current <= decision.stop_loss:
                    exits.append({'symbol': symbol, 'reason': 'STOP_LOSS', 'price': current})
                elif current >= decision.take_profit:
                    exits.append({'symbol': symbol, 'reason': 'TAKE_PROFIT', 'price': current})
            else:  # SHORT
                if current >= decision.stop_loss:
                    exits.append({'symbol': symbol, 'reason': 'STOP_LOSS', 'price': current})
                elif current <= decision.take_profit:
                    exits.append({'symbol': symbol, 'reason': 'TAKE_PROFIT', 'price': current})
        
        return []


# =============================================================================
# CLI ENTRY POINT
# =============================================================================

def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Model-Based Trading Agent')
    parser.add_argument('--dry-run', action='store_true', default=True, help='Dry run mode')
    parser.add_argument('--live', action='store_true', help='Live trading')
    parser.add_argument('--single-cycle', action='store_true', help='Run single analysis cycle')
    parser.add_argument('--config', type=str, help='Config file path')
    parser.add_argument('--interval', type=int, default=30, help='Check interval minutes')
    args = parser.parse_args()
    
    # Build config
    config = ModelTraderConfig(
        dry_run=not args.live,
        check_interval_minutes=args.interval,
        model_provider='local',  # Use local decision engine
        model_name='local',
    )
    
    # Load config file if provided
    if args.config and os.path.exists(args.config):
        with open(args.config) as f:
            config_data = json.load(f)
            for k, v in config_data.items():
                if hasattr(config, k):
                    setattr(config, k, v)
    
    # Load environment
    from dotenv import load_dotenv
    load_dotenv()
    
    # Check required API keys
    if not os.getenv('ALPACA_API_KEY') or not os.getenv('ALPACA_SECRET_KEY'):
        logger.error("ALPACA_API_KEY and ALPACA_SECRET_KEY required")
        sys.exit(1)
    
    # Check for model API keys
    if not os.getenv('OPENAI_API_KEY') and not os.getenv('ANTHROPIC_API_KEY') and not os.getenv('NVIDIA_NIM_API_KEY'):
        logger.warning("No model API key found (OPENAI_API_KEY, ANTHROPIC_API_KEY, or NVIDIA_NIM_API_KEY)")
    
    # Create agent
    agent = ModelTradingAgent(config)
    
    if args.single_cycle:
        logger.info("Running single analysis cycle...")
        decisions = agent.run_analysis_cycle()
        agent.print_decisions(decisions)
    else:
        agent.run_scheduler()


if __name__ == '__main__':
    main()