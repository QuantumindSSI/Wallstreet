#!/usr/bin/env python3
"""
Daily Premarket Checklist - Runs at 6:30 AM London / 1:30 AM ET
Generates comprehensive premarket briefing for intraday trading.
"""

import os
import sys
import json
import logging
from datetime import datetime, time
from typing import Dict, List, Any
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np

# Add parent directory for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from openbb import obb
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockQuotesRequest
from alpaca.data.timeframe import TimeFrame

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    handlers=[
        logging.FileHandler(f'logs/premarket_checklist_{datetime.now().strftime("%Y%m%d")}.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class PremarketChecklist:
    """Comprehensive premarket checklist for intraday trading."""
    
    def __init__(self):
        self.report = {
            'timestamp': datetime.now().isoformat(),
            'timezone': 'GMT',
            'checks': {},
            'alerts': [],
            'watchlist_updates': [],
            'risk_notes': []
        }
        
        # Load config
        self.config_path = 'intraday_config.json'
        if os.path.exists(self.config_path):
            with open(self.config_path) as f:
                self.config = json.load(f)
        else:
            self.config = {}
        
        # Initialize data client
        self.data_client = None
        self._init_data_client()
    
    def _init_data_client(self):
        """Initialize data clients."""
        api_key = os.getenv('ALPACA_API_KEY')
        secret_key = os.getenv('ALPACA_SECRET_KEY')
        
        if api_key and secret_key:
            self.data_client = StockHistoricalDataClient(
                api_key=api_key,
                secret_key=secret_key
            )
            logger.info("Data clients initialized")
        else:
            logger.warning("Alpaca credentials not found")
    
    def safe_fetch(self, func, *args, **kwargs):
        """Safely fetch data with error handling."""
        try:
            result = func(*args, **kwargs)
            df = result.to_dataframe()
            return df if not df.empty else pd.DataFrame()
        except Exception as e:
            logger.warning(f"Fetch error: {str(e)[:100]}")
            return pd.DataFrame()
    
    # ============================================================
    # CHECKLIST ITEMS
    # ============================================================
    
    def check_overnight_futures(self) -> Dict:
        """Check overnight futures (ES, NQ, RTY, YM)."""
        logger.info("Checking overnight futures...")
        
        futures = {}
        symbols = ['ES', 'NQ', 'RTY', 'YM']  # Note: May need specific futures symbols
        
        # Use ETF proxies for futures
        proxies = {
            'ES': 'SPY',   # S&P 500
            'NQ': 'QQQ',   # Nasdaq 100
            'RTY': 'IWM',  # Russell 2000
            'YM': 'DIA'    # Dow Jones
        }
        
        for name, proxy in proxies.items():
            try:
                from openbb import obb
                result = obb.nasdaq.equity.historical(proxy, limit=2)
                df = result.to_dataframe()
                if not df.empty:
                    last_close = df['close'].iloc[-1]
                    prev_close = df['close'].iloc[-2] if len(df) > 1 else last_close
                    change_pct = (last_close - prev_close) / prev_close * 100
                    futures[name] = {
                        'proxy': proxy,
                        'last': round(last_close, 2),
                        'change_pct': round(change_pct, 2),
                        'direction': 'UP' if change_pct > 0 else 'DOWN'
                    }
            except Exception as e:
                futures[name] = {'error': str(e)[:50]}

        self.report['checks']['overnight_futures'] = futures
        
        # Alert on significant gaps
        for name, data in futures.items():
            if isinstance(data, dict) and 'change_pct' in data:
                if abs(data['change_pct']) > 1.0:
                    self.report['alerts'].append(
                        f"⚠️ {name} ({data.get('proxy', '')}) gapped {data['change_pct']:+.2f}% overnight"
                    )
        
        return futures
    
    def check_economic_calendar(self) -> Dict:
        """Review economic calendar for high-impact events."""
        logger.info("Checking economic calendar...")
        
        # Use OpenBB for economic calendar
        events = {}
        try:
            from openbb import obb
            result = obb.economy.calendar(limit=20)
            df = result.to_dataframe()
            
            if not df.empty:
                # Filter for today's high-impact events
                today = datetime.now().date()
                df['date'] = pd.to_datetime(df['date']).dt.date
                today_events = df[df['date'] == today]
                
                high_impact = today_events[today_events['importance'].str.upper().isin(['HIGH', 'MEDIUM'])] if 'importance' in today_events.columns else today_events
                
                for _, event in high_impact.iterrows():
                    events[event.get('event', 'Unknown')] = {
                        'time': str(event.get('time', 'TBD')),
                        'importance': event.get('importance', 'UNKNOWN'),
                        'actual': event.get('actual', 'TBD'),
                        'forecast': event.get('forecast', 'TBD'),
                        'previous': event.get('previous', 'TBD')
                    }
                    
                    # Alert on high impact
                    if event.get('importance', '').upper() == 'HIGH':
                        self.report['alerts'].append(
                            f"🔴 HIGH IMPACT: {event.get('event', 'Unknown')} at {event.get('time', 'TBD')} ET"
                        )
        except Exception as e:
            logger.warning(f"Economic calendar error: {e}")
            events = {'error': str(e)[:100]}
        
        self.report['checks']['economic_calendar'] = events
        return events
    
    def check_premarket_gappers(self) -> Dict:
        """Scan pre-market gappers >2%."""
        logger.info("Scanning pre-market gappers...")
        
        # Use sector ETFs and major stocks as proxy
        watchlist = self.config.get('watchlist', [
            'SPY', 'QQQ', 'IWM', 'GLD', 'TLT', 'XLE', 'XLF', 'XLK', 'XLV', 'XLI',
            'NVDA', 'AAPL', 'MSFT', 'AMZN', 'META', 'TSLA', 'GDX', 'TLT',
            'XOP', 'XME', 'XBI', 'ARKK', 'ARKG', 'SMH', 'SOXX', 'IBIT', 'MSTR'
        ])
        
        gappers = {}
        
        for symbol in watchlist[:30]:  # Limit API calls
            try:
                from openbb import obb
                result = obb.nasdaq.equity.historical(symbol, limit=2)
                df = result.to_dataframe()
                if len(df) >= 2:
                    last_close = df['close'].iloc[-1]
                    prev_close = df['close'].iloc[-2]
                    gap_pct = (last_close - prev_close) / prev_close * 100
                    
                    if abs(gap_pct) >= 2.0:  # Gap >= 2%
                        gappers[symbol] = {
                            'last_close': round(last_close, 2),
                            'prev_close': round(prev_close, 2),
                            'gap_pct': round(gap_pct, 2),
                            'direction': 'GAP UP' if gap_pct > 0 else 'GAP DOWN'
                        }
                        
                        if abs(gap_pct) > 5.0:
                            self.report['alerts'].append(
                                f"🚨 LARGE GAP: {symbol} {gap_pct:+.2f}% ({'UP' if gap_pct > 0 else 'DOWN'})"
                            )
            except Exception as e:
                pass
        
        self.report['checks']['premarket_gappers'] = gappers
        return gappers
    
    def check_vix_term_structure(self) -> Dict:
        """Check VIX term structure (spot vs 3M)."""
        logger.info("Checking VIX term structure...")
        
        vix_data = {}
        try:
            from openbb import obb
            
            for idx in ['VIX', 'VIX9D', 'VIX3M', 'VIX6M', 'VVIX', 'SKEW']:
                result = obb.cboe.index.historical(idx, limit=2)
                df = result.to_dataframe()
                if not df.empty and 'close' in df.columns:
                    vix_data[idx] = {
                        'last': round(df['close'].iloc[-1], 2),
                        'prev': round(df['close'].iloc[-2], 2) if len(df) > 1 else None
                    }
            
            # Analyze term structure
            if 'vix' in vix_data and 'vix3m' in vix_data:
                spot = vix_data['vix']['last']
                vix3m = vix_data['vix3m']['last']
                
                if spot and vix3m:
                    if spot > vix3m * 1.05:
                        structure = 'BACKWARDATION'
                        self.report['alerts'].append(f"⚠️ VIX Backwardation: Spot {spot:.1f} > 3M {vix3m:.1f}")
                    elif spot < vix3m * 0.95:
                        structure = 'CONTANGO'
                    else:
                        structure = 'FLAT'
                    
                    vix_data['term_structure'] = structure
                    vix_data['spot_vs_3m'] = round(spot - vix3m, 2) if spot and vix3m else None
            
            self.report['checks']['vix_term_structure'] = vix_data
            
        except Exception as e:
            logger.warning(f"VIX term structure error: {e}")
            vix_data = {'error': str(e)[:100]}
        
        return vix_data
    
    def check_sector_etf_gaps(self) -> Dict:
        """Review sector ETF pre-market gaps."""
        logger.info("Checking sector ETF gaps...")
        
        sector_etfs = {
            'XLK': 'Technology',
            'XLF': 'Financials',
            'XLV': 'Healthcare',
            'XLE': 'Energy',
            'XLI': 'Industrials',
            'XLP': 'Consumer Staples',
            'XLY': 'Consumer Discretionary',
            'XLB': 'Materials',
            'XLU': 'Utilities',
            'XLRE': 'Real Estate',
            'XLC': 'Communication',
            'XOP': 'Oil & Gas Exploration',
            'XME': 'Metals & Mining',
            'XBI': 'Biotech',
            'KRE': 'Regional Banks',
            'SMH': 'Semiconductors',
            'XOP': 'Oil & Gas',
            'XME': 'Metals & Mining',
            'XLB': 'Materials',
            'XLU': 'Utilities',
            'XLC': 'Communications',
            'ARKK': 'Innovation',
            'IBIT': 'Bitcoin ETF'
        }
        
        sector_gaps = {}
        
        for symbol, name in sector_etfs.items():
            try:
                from openbb import obb
                result = obb.nasdaq.equity.historical(symbol, limit=2)
                df = result.to_dataframe()
                if len(df) >= 2:
                    last = df['close'].iloc[-1]
                    prev = df['close'].iloc[-2]
                    gap = (last - prev) / prev * 100
                    
                    if abs(gap) >= 1.0:  # Gap >= 1%
                        sector_gaps[symbol] = {
                            'sector': name,
                            'gap_pct': round(gap, 2),
                            'direction': 'UP' if gap > 0 else 'DOWN',
                            'last': round(df['close'].iloc[-1], 2)
                        }
                        
                        if abs(gap) > 2.0:
                            self.report['alerts'].append(
                                f"📊 Sector Gap: {symbol} ({name}) {gap:+.2f}%"
                            )
            except Exception as e:
                pass
        
        self.report['checks']['sector_etf_gaps'] = sector_gaps
        return sector_gaps
    
    def check_vix_term_structure_detailed(self) -> Dict:
        """Detailed VIX term structure analysis."""
        # Already covered in check_vix_term_structure
        return self.report['checks'].get('vix_term_structure', {})
    
    def check_sector_etf_premarket(self) -> Dict:
        """Review sector ETF pre-market levels."""
        logger.info("Checking sector ETF pre-market levels...")
        
        # This overlaps with check_sector_etf_gaps
        return self.report['checks'].get('sector_etf_gaps', {})
    
    def set_orb_levels(self) -> Dict:
        """Set ORB levels for watchlist (9:30-9:45 AM ET = 1:30-1:45 PM GMT)."""
        logger.info("Setting ORB levels for watchlist...")
        
        watchlist = self.config.get('watchlist', [
            'SPY', 'QQQ', 'IWM', 'GLD', 'TLT', 'XLE', 'XLF', 'XLK', 'XLV', 'XLI',
            'NVDA', 'AAPL', 'MSFT', 'AMZN', 'META', 'TSLA', 'GDX', 'TLT',
            'XOP', 'XME', 'XBI', 'ARKK', 'ARKG', 'SMH', 'SOXX', 'IBIT', 'MSTR'
        ])
        
        orb_levels = {}
        
        for symbol in watchlist[:20]:  # Limit API calls
            try:
                from openbb import obb
                # Get recent 5-min bars to calculate ORB
                # For now, use daily data as proxy
                result = obb.nasdaq.equity.historical(symbol, limit=5)
                df = result.to_dataframe()
                
                if len(df) >= 2:
                    # Use yesterday's range as proxy for ORB
                    high = df['high'].iloc[-1]
                    low = df['low'].iloc[-1]
                    open_price = df['open'].iloc[-1]
                    
                    orb_levels[symbol] = {
                        'orb_high': round(high, 2),
                        'orb_low': round(low, 2),
                        'open': round(open_price, 2),
                        'range': round(high - low, 2),
                        'range_pct': round((high - low) / open_price * 100, 2)
                    }
            except Exception as e:
                pass
        
        self.report['watchlist_updates'] = {'orb_levels': orb_levels}
        return orb_levels
    
    def set_vwap_levels(self) -> Dict:
        """Set VWAP and VWAP bands for key symbols."""
        logger.info("Setting VWAP levels...")
        
        symbols = ['SPY', 'QQQ', 'IWM', 'GLD', 'TLT', 'XLE', 'XLK', 'XLV', 'XLF']
        vwap_data = {}
        
        for symbol in symbols:
            try:
                from openbb import obb
                result = obb.nasdaq.equity.historical(symbol, limit=1)
                df = result.to_dataframe()
                
                if not df.empty:
                    # Use recent data as VWAP proxy
                    typical = (df['high'] + df['low'] + df['close']) / 3
                    vwap = (typical * df['volume']).sum() / df['volume'].sum()
                    
                    # Estimate bands (simplified)
                    atr_pct = (df['high'] - df['low']).iloc[-1] / df['close'].iloc[-1]
                    
                    vwap_data[symbol] = {
                        'vwap': round(vwap, 2),
                        'upper_1sd': round(vwap * (1 + 0.01), 2),  # Approx 1%
                        'lower_1sd': round(vwap * (1 - 0.01), 2),
                        'upper_2sd': round(vwap * (1 + 0.02), 2),
                        'lower_2sd': round(vwap * (1 - 0.02), 2)
                    }
            except Exception as e:
                pass
        
        self.report['watchlist_updates']['vwap_levels'] = vwap_data
        return vwap_data
    
    def run_all_checks(self) -> Dict:
        """Run all premarket checks."""
        logger.info("=" * 60)
        logger.info("RUNNING DAILY PREMARKET CHECKLIST")
        logger.info("=" * 60)
        
        checks = [
            ("Overnight Futures", self.check_overnight_futures),
            ("Economic Calendar", self.check_economic_calendar),
            ("Pre-market Gappers", self.check_premarket_gappers),
            ("VIX Term Structure", self.check_vix_term_structure),
            ("Sector ETF Gaps", self.check_sector_etf_gaps),
            ("ORB Levels", self.set_orb_levels),
            ("VWAP Levels", self.set_vwap_levels),
        ]
        
        for name, check_func in checks:
            try:
                logger.info(f"Running: {name}...")
                check_func()
            except Exception as e:
                logger.error(f"Error in {name}: {e}")
                self.report['checks'][name.lower().replace(' ', '_')] = {'error': str(e)[:100]}
        
        # Generate summary
        self._generate_summary()
        
        # Save report
        self._save_report()
        
        return self.report
    
    def _generate_summary(self):
        """Generate executive summary."""
        total_alerts = len(self.report['alerts'])
        total_checks = len(self.report['checks'])
        
        self.report['summary'] = {
            'total_checks': total_checks,
            'total_alerts': total_alerts,
            'high_priority_alerts': len([a for a in self.report['alerts'] if '🔴' in a or '🚨' in a]),
            'medium_priority_alerts': len([a for a in self.report['alerts'] if '⚠️' in a or '📊' in a]),
            'low_priority_alerts': len([a for a in self.report['alerts'] if '📊' not in a and '⚠️' not in a and '🔴' not in a and '🚨' not in a]),
        }
        
        logger.info(f"Premarket checklist complete: {total_checks} checks, {total_alerts} alerts")
    
    def _save_report(self):
        """Save report to file."""
        os.makedirs('logs', exist_ok=True)
        filename = f"logs/premarket_briefing_{datetime.now().strftime('%Y%m%d')}.json"
        
        with open(filename, 'w') as f:
            json.dump(self.report, f, indent=2, default=str)
        
        logger.info(f"Premarket briefing saved to {filename}")
        
        # Also save as human-readable text
        txt_filename = f"logs/premarket_briefing_{datetime.now().strftime('%Y%m%d')}.txt"
        with open(txt_filename, 'w') as f:
            f.write(self._format_text_report())
        logger.info(f"Text briefing saved to {txt_filename}")
    
    def _format_text_report(self) -> str:
        """Format report as human-readable text."""
        lines = [
            "=" * 60,
            "DAILY PREMARKET BRIEFING",
            f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} GMT",
            "=" * 60,
            ""
        ]
        
        # Alerts
        if self.report['alerts']:
            lines.append("🚨 ALERTS:")
            for alert in self.report['alerts'][:20]:
                lines.append(f"  {alert}")
            lines.append("")
        
        # Summary
        summary = self.report.get('summary', {})
        lines.append("📊 SUMMARY:")
        lines.append(f"  Total Checks: {summary.get('total_checks', 0)}")
        lines.append(f"  Total Alerts: {summary.get('total_alerts', 0)}")
        lines.append(f"  High Priority: {summary.get('high_priority_alerts', 0)}")
        lines.append(f"  Medium Priority: {summary.get('medium_priority_alerts', 0)}")
        lines.append("")
        
        # Key checks
        checks = self.report.get('checks', {})
        for name, data in checks.items():
            if isinstance(data, dict) and 'error' not in data:
                lines.append(f"📋 {name.replace('_', ' ').title()}:")
                if isinstance(data, dict):
                    for k, v in list(data.items())[:5]:
                        lines.append(f"  {k}: {v}")
                lines.append("")
        
        lines.append("=" * 60)
        return "\n".join(lines)


def main():
    """Main entry point for premarket checklist."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Daily Premarket Checklist')
    parser.add_argument('--save', action='store_true', help='Save report to file')
    args = parser.parse_args()
    
    checklist = PremarketChecklist()
    report = checklist.run_all_checks()
    
    # Print summary to console
    print(checklist._format_text_report())
    
    if args.save:
        print(f"\nReport saved to logs/premarket_briefing_{datetime.now().strftime('%Y%m%d')}.json")


if __name__ == '__main__':
    main()