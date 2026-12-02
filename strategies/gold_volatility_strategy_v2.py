#!/usr/bin/env python3
"""
Gold & Volatility Strategy v2 - Fixed API Calls
Multi-Source Free Data Integration for Gold/Volatility Alpha
"""

from openbb import obb
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


class GoldVolatilityStrategyV2:
    """
    Gold & Volatility Strategy using ALL working free OpenBB providers.
    
    Working Data Sources:
    1. CBOE - VIX, VIX9D, VIX3M, VIX6M, VVIX, SKEW, Put/Call ratio
    2. TMX - Canadian gold miners (AEM, ABX, KGC, WPM, FNV, etc.)
    3. IMF - Gold/oil forecasts (PCPS::PGOLD, PCPS::POILBRE)
    4. OECD - CLI leading indicators
    10. Deribit - BTC/ETH volatility, BTC price
    11. News - Gold/miner sentiment
    12. CBOE Options - VIX term structure, SKEW, Put/Call
    
    Need API Keys (FRED, EIA, ECB):
    - FRED: Gold price, TIPS, breakeven, DXY, CPI, real rates
    - EIA: WTI, Brent, inventory (need EIA API key)
    - ECB: EUR/USD, yield curve (SSL cert issues)
    """
    
    def __init__(self, lookback_days: int = 252):
        self.lookback_days = lookback_days
        self.start_date = (datetime.now() - timedelta(days=lookback_days)).strftime('%Y-%m-%d')
        self.end_date = datetime.now().strftime('%Y-%m-%d')
        self.signals = {}
        self.data_cache = {}
    
    def safe_fetch(self, func, *args, **kwargs) -> Optional[pd.DataFrame]:
        """Safely fetch data, return empty DataFrame on error."""
        try:
            result = func(*args, **kwargs)
            df = result.to_dataframe()
            return df if not df.empty else pd.DataFrame()
        except Exception as e:
            print(f"  Fetch error: {str(e)[:80]}")
            return pd.DataFrame()
    
    # =========================================================================
    # DATA FETCHING - WORKING FREE SOURCES ONLY
    # =========================================================================
    
    def fetch_cboe_volatility(self) -> Dict:
        """Fetch volatility data from CBOE (FREE - WORKING)"""
        data = {}
        
        # VIX and term structure
        for idx in ['VIX', 'VIX9D', 'VIX3M', 'VIX6M', 'VVIX', 'SKEW']:
            df = self.safe_fetch(obb.cboe.index.historical, idx, 
                                  start_date=self.start_date, end_date=self.end_date)
            if not df.empty:
                data[idx.lower()] = df
        
        # Put/Call ratio
        df = self.safe_fetch(obb.cboe.equity.put_call_ratio,
                              start_date=self.start_date, end_date=self.end_date)
        if not df.empty:
            data['put_call'] = df
        
        return data
    
    def fetch_tmx_gold_miners(self) -> Dict:
        """Fetch Canadian gold miners from TMX (FREE - WORKING)"""
        data = {}
        
        # Major Canadian gold miners
        miners = ['AEM', 'ABX', 'KGC', 'WPM', 'FNV', 'OR', 'IMG', 'SG', 'TXG', 'GCM', 'NGD', 'YRI']
        
        for miner in miners[:8]:  # Limit API calls
            df = self.safe_fetch(obb.tmx.equity.historical, miner,
                                  start_date=self.start_date, end_date=self.end_date)
            if not df.empty:
                data[miner] = df
        
        return data
    
    def fetch_imf_commodity(self) -> Dict:
        """Fetch IMF commodity forecasts (FREE - WORKING)"""
        data = {}
        
        # Gold forecast - PCPS::PGOLD, World (G001), Monthly
        df = self.safe_fetch(obb.imf.indicators, 
                              symbol='PCPS::PGOLD', country='G001', frequency='M',
                              start_date=self.start_date, end_date=self.end_date)
        if not df.empty:
            data['imf_gold'] = df
        
        # Oil forecast - PCPS::POILBRE
        df = self.safe_fetch(obb.imf.indicators,
                              symbol='PCPS::POILBRE', country='G001', frequency='M',
                              start_date=self.start_date, end_date=self.end_date)
        if not df.empty:
            data['imf_oil'] = df
        
        return data
    
    def fetch_oecd_indicators(self) -> Dict:
        """Fetch OECD leading indicators (FREE - WORKING)"""
        data = {}
        
        df = self.safe_fetch(obb.oecd.composite_leading_indicator, 
                              country='united_states', start_date=self.start_date)
        if not df.empty:
            data['us_cli'] = df
        
        df = self.safe_fetch(obb.oecd.composite_leading_indicator,
                              country='oecd', start_date=self.start_date)
        if not df.empty:
            data['oecd_cli'] = df
        
        return data
    
    def fetch_deribit_volatility(self) -> Dict:
        """Fetch crypto volatility from Deribit (FREE - WORKING)"""
        data = {}
        
        # BTC volatility
        df = self.safe_fetch(obb.deribit.volatility.index, 'deribit',
                              start_date=self.start_date, end_date=self.end_date)
        if not df.empty:
            data['btc_vol'] = df
        
        # ETH volatility
        df = self.safe_fetch(obb.deribit.volatility.index, 'deribit',
                              start_date=self.start_date, end_date=self.end_date)
        if not df.empty:
            data['eth_vol'] = df
        
        # BTC price
        df = self.safe_fetch(obb.deribit.market.price, 'BTC-PERPETUAL',
                              start_date=self.start_date, end_date=self.end_date)
        if not df.empty:
            data['btc_price'] = df
        
        return data
    
    def fetch_news_sentiment(self) -> Dict:
        """Fetch gold/miner news (FREE)"""
        data = {}
        
        df = self.safe_fetch(obb.news.company, 'GLD', limit=50)
        if not df.empty:
            data['gold_news'] = df
        
        df = self.safe_fetch(obb.news.company, 'GDX', limit=30)
        if not df.empty:
            data['miners_news'] = df
        
        return data
    
    def fetch_conditional_sources(self) -> Dict:
        """Fetch sources that may need API keys or have SSL issues"""
        data = {}
        
        # Try CBOE VIX term structure (already working)
        # Try Deribit realized vol
        df = self.safe_fetch(obb.deribit.volatility.realized, 'deribit',
                              start_date=self.start_date, end_date=self.end_date)
        if not df.empty:
            data['deribit_realized'] = df
        
        return data
    
    # =========================================================================
    # SIGNAL GENERATION
    # =========================================================================
    
    def compute_gold_signals(self, data: Dict) -> Dict:
        """Compute gold trading signals from available data sources"""
        signals = {
            'gold_direction': 'NEUTRAL',
            'gold_confidence': 0.0,
            'vol_regime': 'NORMAL',
            'positions': {},
            'reasoning': []
        }
        
        score = 0
        max_score = 0
        
        # 1. VIX / Risk sentiment (CBOE - WORKING)
        if 'vix' in data and not data['vix'].empty:
            vix = data['vix'].sort_values('date')
            if len(vix) > 20:
                current = vix['close'].iloc[-1]
                ma20 = vix['close'].rolling(20).mean().iloc[-1]
                ma50 = vix['close'].rolling(50).mean().iloc[-1] if len(vix) > 50 else ma20
                
                max_score += 15
                if current > ma20 * 1.3 or current > 25:
                    score += 15
                    signals['reasoning'].append(f"VIX elevated ({current:.1f} vs MA20 {ma20:.1f}) - BULLISH gold (safe haven)")
                    signals['vol_regime'] = 'HIGH'
                elif current < 13:
                    score -= 8
                    signals['reasoning'].append(f"VIX suppressed ({current:.1f}) - BEARISH gold")
                    signals['vol_regime'] = 'LOW'
                else:
                    signals['vol_regime'] = 'NORMAL'
        
        # 2. VIX Term Structure (Backwardation/Contango)
        vix_spot = data.get('vix', pd.DataFrame())
        vix_3m = data.get('vix3m', pd.DataFrame())
        
        if not vix_spot.empty and not vix_3m.empty:
            spot = vix_spot.sort_values('date')['close'].iloc[-1]
            fut3m = vix_3m.sort_values('date')['close'].iloc[-1]
            
            max_score += 12
            if spot > fut3m * 1.05:
                score += 12
                signals['reasoning'].append(f"VIX backwardation (spot {spot:.1f} > 3M {fut3m:.1f}) - market stress, BULLISH gold")
            elif spot < fut3m * 0.95:
                score -= 8
                signals['reasoning'].append(f"VIX contango (spot {spot:.1f} < 3M {fut3m:.1f}) - complacency, BEARISH gold")
        
        # 3. SKEW (tail risk)
        if 'skew' in data and not data['skew'].empty:
            skew = data['skew'].sort_values('date')
            if len(skew) > 20:
                current = skew['close'].iloc[-1]
                ma50 = skew['close'].rolling(50).mean().iloc[-1] if len(skew) > 50 else current
                
                max_score += 8
                if current > 145:
                    score += 8
                    signals['reasoning'].append(f"High SKEW ({current:.0f}) - tail risk hedging, BULLISH gold")
                elif current < 120:
                    score -= 4
                    signals['reasoning'].append(f"Low SKEW ({current:.0f}) - low tail risk")
        
        # 4. VVIX (vol of vol)
        if 'vvix' in data and not data['vvix'].empty:
            vvix = data['vvix'].sort_values('date')
            if len(vvix) > 20:
                current = vvix['close'].iloc[-1]
                ma20 = vvix['close'].rolling(20).mean().iloc[-1]
                
                max_score += 5
                if current > ma20 * 1.3:
                    score += 5
                    signals['reasoning'].append("VVIX elevated - vol of vol spike, BULLISH gold")
        
        # 5. Put/Call Ratio
        if 'put_call' in data and not data['put_call'].empty:
            pc = data['put_call'].sort_values('date')
            if len(pc) > 20:
                current = pc['ratio'].iloc[-1] if 'ratio' in pc.columns else pc['put_call_ratio'].iloc[-1]
                ma20 = pc['ratio'].rolling(20).mean().iloc[-1] if 'ratio' in pc.columns else current
                
                max_score += 8
                if current > ma20 * 1.2:
                    score += 8
                    signals['reasoning'].append("Elevated put/call ratio - fear, BULLISH gold")
        
        # 6. Gold Miners Momentum (TMX - WORKING)
        miner_data = {k: v for k, v in data.items() if k in ['AEM', 'ABX', 'KGC', 'WPM', 'FNV', 'OR', 'IMG', 'SG', 'TXG', 'GCM', 'NGD', 'YRI']}
        if miner_data:
            miner_mom = []
            for miner, df in miner_data.items():
                if not df.empty and 'close' in df.columns:
                    df_sorted = df.sort_values('date')
                    if len(df_sorted) > 20:
                        mom = df_sorted['close'].iloc[-1] / df_sorted['close'].iloc[-20] - 1
                        miner_mom.append(mom)
            
            if miner_mom:
                avg_mom = np.mean(miner_mom)
                max_score += 15
                if avg_mom > 0.15:
                    score += 15
                    signals['reasoning'].append(f"Gold miners strong momentum ({avg_mom:.1%} 20D) - BULLISH gold")
                elif avg_mom > 0.05:
                    score += 8
                    signals['reasoning'].append(f"Gold miners positive momentum ({avg_mom:.1%}) - BULLISH gold")
                elif avg_mom < -0.1:
                    score -= 10
                    signals['reasoning'].append(f"Gold miners weak ({avg_mom:.1%}) - BEARISH gold")
        
        # 7. IMF Gold Forecast (WORKING)
        if 'imf_gold' in data and not data['imf_gold'].empty:
            imf = data['imf_gold'].sort_values('date')
            if len(imf) > 1 and 'value' in imf.columns:
                latest = imf['value'].iloc[-1]
                prev = imf['value'].iloc[-2]
                change = latest - prev
                
                max_score += 8
                if change > 0:
                    score += 8
                    signals['reasoning'].append(f"IMF gold forecast rising ({change:+.2f}) - BULLISH gold")
                else:
                    score -= 5
                    signals['reasoning'].append(f"IMF gold forecast falling ({change:+.2f}) - BEARISH gold")
        
        # 8. IMF Oil Forecast (gold-oil correlation proxy)
        if 'imf_oil' in data and not data['imf_oil'].empty:
            imf_oil = data['imf_oil'].sort_values('date')
            if len(imf_oil) > 1 and 'value' in imf_oil.columns:
                latest = imf_oil['value'].iloc[-1]
                prev = imf_oil['value'].iloc[-2]
                change = latest - prev
                
                max_score += 5
                if change > 0:
                    score -= 3
                    signals['reasoning'].append("IMF oil forecast rising - BEARISH gold (oil up)")
                else:
                    score += 3
                    signals['reasoning'].append("IMF oil forecast falling - BULLISH gold (oil down)")
        
        # 9. OECD CLI (global growth - WORKING)
        if 'us_cli' in data and not data['us_cli'].empty:
            cli = data['us_cli'].sort_values('date')
            if len(cli) > 3 and 'value' in cli.columns:
                mom = cli['value'].iloc[-1] - cli['value'].iloc[-3]
                
                max_score += 8
                if mom < -0.5:
                    score += 8
                    signals['reasoning'].append("OECD CLI declining - global growth slowing, BULLISH gold")
                elif mom > 0.5:
                    score -= 5
                    signals['reasoning'].append("OECD CLI rising - global growth accelerating, BEARISH gold")
        
        if 'oecd_cli' in data and not data['oecd_cli'].empty:
            cli = data['oecd_cli'].sort_values('date')
            if len(cli) > 3 and 'value' in cli.columns:
                mom = cli['value'].iloc[-1] - cli['value'].iloc[-3]
                max_score += 5
                if mom < -0.3:
                    score += 5
                    signals['reasoning'].append("Global OECD CLI declining - BULLISH gold")
        
        # 9. Deribit BTC Vol (risk sentiment - WORKING)
        if 'btc_vol' in data and not data['btc_vol'].empty:
            btc_vol = data['btc_vol'].sort_values('date')
            if len(btc_vol) > 20 and 'close' in btc_vol.columns:
                current = btc_vol['close'].iloc[-1]
                ma20 = btc_vol['close'].rolling(20).mean().iloc[-1]
                
                max_score += 5
                if current > ma20 * 1.5:
                    score += 5
                    signals['reasoning'].append("BTC vol spike - risk off, BULLISH gold")
        
        # 10. BTC Price as risk sentiment
        if 'btc_price' in data and not data['btc_price'].empty:
            btc = data['btc_price'].sort_values('date')
            if len(btc) > 20 and 'close' in btc.columns:
                mom20 = btc['close'].iloc[-1] / btc['close'].iloc[-20] - 1
                max_score += 5
                if mom20 < -0.2:
                    score += 5
                    signals['reasoning'].append("BTC down 20%+ - risk off, BULLISH gold")
        
        # Normalize score
        if max_score > 0:
            normalized = score / max_score
            signals['gold_confidence'] = abs(normalized)
            
            if normalized > 0.25:
                signals['gold_direction'] = 'BULLISH'
            elif normalized < -0.25:
                signals['gold_direction'] = 'BEARISH'
            else:
                signals['gold_direction'] = 'NEUTRAL'
        
        signals['raw_score'] = score
        signals['max_score'] = max_score
        
        return signals
    
    def compute_volatility_signals(self, data: Dict) -> Dict:
        """Compute volatility trading signals"""
        signals = {
            'vix_direction': 'NEUTRAL',
            'term_structure': 'CONTANGO',
            'skew_signal': 'NEUTRAL',
            'positions': {},
            'reasoning': []
        }
        
        # VIX level mean reversion
        if 'vix' in data and not data['vix'].empty:
            vix = data['vix'].sort_values('date')
            current = vix['close'].iloc[-1]
            ma20 = vix['close'].rolling(20).mean().iloc[-1]
            ma50 = vix['close'].rolling(50).mean().iloc[-1] if len(vix) > 50 else ma20
            ma200 = vix['close'].rolling(200).mean().iloc[-1] if len(vix) > 200 else ma50
            
            if current > ma20 * 1.3 and current > ma50 * 1.2:
                signals['vix_direction'] = 'MEAN_REVERT_DOWN'
                signals['reasoning'].append(f"VIX {current:.1f} > MA20 {ma20:.1f} & MA50 {ma50:.1f} - mean reversion short vol")
            elif current < ma20 * 0.8 and current < ma50 * 0.9:
                signals['vix_direction'] = 'MEAN_REVERT_UP'
                signals['reasoning'].append(f"VIX {current:.1f} < MA20 {ma20:.1f} - long vol protection")
            elif current > 35:
                signals['vix_direction'] = 'CRISIS'
                signals['reasoning'].append("VIX > 35 - crisis mode, long vol")
        
        # Term structure
        vix_spot = data.get('vix', pd.DataFrame())
        vix_3m = data.get('vix3m', pd.DataFrame())
        
        if not vix_spot.empty and not vix_3m.empty:
            spot = vix_spot.sort_values('date')['close'].iloc[-1]
            fut3m = vix_3m.sort_values('date')['close'].iloc[-1]
            
            if spot > fut3m * 1.05:
                signals['term_structure'] = 'BACKWARDATION'
                signals['reasoning'].append(f"VIX backwardation ({spot:.1f} > {fut3m:.1f}) - long VIX calls/futures")
            elif spot < fut3m * 0.95:
                signals['term_structure'] = 'STEEP_CONTANGO'
                signals['reasoning'].append(f"Steep contango ({spot:.1f} < {fut3m:.1f}) - short VIX futures carry")
        
        # SKEW
        if 'skew' in data and not data['skew'].empty:
            skew = data['skew'].sort_values('date')['close'].iloc[-1]
            if skew > 150:
                signals['skew_signal'] = 'HIGH_TAIL_RISK'
                signals['reasoning'].append(f"SKEW {skew:.0f} - extreme tail risk, buy OTM SPY puts")
        
        # VVIX/VIX ratio
        if 'vvix' in data and 'vix' in data:
            vvix = data['vvix'].sort_values('date')['close'].iloc[-1]
            vix = data['vix'].sort_values('date')['close'].iloc[-1]
            ratio = vvix / vix if vix > 0 else 0
            if ratio > 5.5:
                signals['reasoning'].append(f"VVIX/VIX ratio {ratio:.1f} - vol of vol elevated")
        
        return signals
    
    def generate_positions(self, gold_signals: Dict, vol_signals: Dict) -> Dict:
        """Generate specific position recommendations"""
        positions = {}
        
        gold_dir = gold_signals['gold_direction']
        gold_conf = gold_signals['gold_confidence']
        vol_regime = gold_signals.get('vol_regime', 'NORMAL')
        
        base_size = 0.08  # 8% base allocation per position
        
        # Gold ETF positions
        if gold_dir == 'BULLISH':
            positions['GLD'] = {'weight': base_size * gold_conf, 'direction': 'LONG', 'type': 'ETF', 'note': 'Primary gold exposure'}
            positions['IAU'] = {'weight': base_size * 0.5 * gold_conf, 'direction': 'LONG', 'type': 'ETF', 'note': 'Lower cost gold'}
            positions['GLDM'] = {'weight': base_size * 0.5 * gold_conf, 'direction': 'LONG', 'type': 'ETF', 'note': 'Lowest cost'}
            
            # Gold miners (leveraged beta ~2-3x)
            positions['GDX'] = {'weight': base_size * 1.5 * gold_conf, 'direction': 'LONG', 'type': 'MINERS', 'note': 'Major miners'}
            positions['GDXJ'] = {'weight': base_size * 1.0 * gold_conf, 'direction': 'LONG', 'type': 'JR_MINERS', 'note': 'Junior miners'}
            
            # Individual miners (TMX data)
            positions['AEM'] = {'weight': 0.03 * gold_conf, 'direction': 'LONG', 'type': 'MINER', 'note': 'Agnico Eagle'}
            positions['WPM'] = {'weight': 0.02 * gold_conf, 'direction': 'LONG', 'type': 'STREAMING', 'note': 'Wheaton Precious Metals'}
            positions['FNV'] = {'weight': 0.02 * gold_conf, 'direction': 'LONG', 'type': 'STREAMING', 'note': 'Franco-Nevada'}
            
            # Leveraged gold (if high confidence)
            if gold_conf > 0.5:
                positions['NUGT'] = {'weight': base_size * 0.5 * gold_conf, 'direction': 'LONG', 'type': 'LEVERAGED', 'note': '2x GLD'}
                positions['JNUG'] = {'weight': base_size * 0.3 * gold_conf, 'direction': 'LONG', 'type': 'JR_LEVERAGED', 'note': '2x GDXJ'}
        
        elif gold_dir == 'BEARISH':
            positions['GLD'] = {'weight': base_size * gold_conf, 'direction': 'SHORT', 'type': 'ETF'}
            positions['GDX'] = {'weight': base_size * 1.5 * gold_conf, 'direction': 'SHORT', 'type': 'MINERS'}
            positions['DUST'] = {'weight': base_size * 0.5 * gold_conf, 'direction': 'LONG', 'type': 'INVERSE_MINERS'}
            positions['JDST'] = {'weight': base_size * 0.3 * gold_conf, 'direction': 'LONG', 'type': 'INVERSE_JR_MINERS'}
        
        # Volatility positions
        if vol_signals['term_structure'] == 'BACKWARDATION':
            positions['VIX_CALLS_1M'] = {'weight': 0.02, 'direction': 'LONG', 'type': 'OPTIONS', 'strike': '110%', 'expiry': '1M', 'note': 'VIX backwardation'}
            positions['VIX_FUTURES'] = {'weight': 0.03, 'direction': 'LONG', 'type': 'FUTURES', 'expiry': '1M'}
            positions['UVXY'] = {'weight': 0.02, 'direction': 'LONG', 'type': 'LEVERAGED_VIX', 'note': '1.5x VIX'}
        
        elif vol_signals['term_structure'] == 'STEEP_CONTANGO':
            positions['VIX_FUTURES'] = {'weight': 0.03, 'direction': 'SHORT', 'type': 'FUTURES', 'note': 'Contango carry'}
            positions['SVXY'] = {'weight': 0.02, 'direction': 'LONG', 'type': 'INVERSE_VIX', 'note': 'Short VIX ETF'}
            positions['VIX_PUTS'] = {'weight': 0.01, 'direction': 'LONG', 'type': 'OPTIONS', 'strike': '90%', 'expiry': '1M'}
        
        # Tail risk hedge
        if vol_signals.get('skew_signal') == 'HIGH_TAIL_RISK':
            positions['SPY_PUTS_95'] = {'weight': 0.015, 'direction': 'LONG', 'type': 'OPTIONS', 'strike': '95%', 'expiry': '1M', 'note': 'Tail hedge'}
            positions['GLD_CALLS_105'] = {'weight': 0.01, 'direction': 'LONG', 'type': 'OPTIONS', 'strike': '105%', 'expiry': '1M', 'note': 'Gold tail hedge'}
        
        # Crisis mode
        if vol_signals['vix_direction'] == 'CRISIS':
            positions['GLD'] = {'weight': 0.10, 'direction': 'LONG', 'type': 'ETF', 'note': 'Crisis hedge'}
            positions['TLT'] = {'weight': 0.08, 'direction': 'LONG', 'type': 'ETF', 'note': 'Treasury hedge'}
            positions['VIX_CALLS'] = {'weight': 0.03, 'direction': 'LONG', 'type': 'OPTIONS', 'strike': '120%', 'expiry': '2W'}
        
        # Pair trades
        if gold_signals['gold_direction'] == 'BULLISH' and vol_signals['vix_direction'] == 'MEAN_REVERT_DOWN':
            positions['GLD_VIX_PAIR'] = {'weight': 0.05, 'direction': 'LONG_GOLD_SHORT_VOL', 'type': 'PAIR', 'note': 'Long gold / Short vol'}
        
        # USD hedge (gold typically inverse USD)
        if gold_signals['gold_direction'] == 'BULLISH':
            positions['UUP'] = {'weight': 0.02, 'direction': 'SHORT', 'type': 'USD_HEDGE', 'note': 'Gold typically inversely correlated to USD'}
        
        return positions
    
    def run_full_analysis(self) -> Dict:
        """Run complete gold/volatility analysis"""
        print("=" * 60)
        print("GOLD & VOLATILITY STRATEGY v2 - MULTI-SOURCE ANALYSIS")
        print("=" * 60)
        
        all_data = {}
        
        # Fetch all data sources
        print("\n📊 Fetching data from working free sources...")
        
        fetchers = [
            ("CBOE Volatility", self.fetch_cboe_volatility),
            ("TMX Gold Miners", self.fetch_tmx_gold_miners),
            ("IMF Commodity Forecasts", self.fetch_imf_commodity),
            ("OECD Leading Indicators", self.fetch_oecd_indicators),
            ("Deribit Crypto Vol", self.fetch_deribit_volatility),
            ("News Sentiment", self.fetch_news_sentiment),
            ("Conditional Sources", self.fetch_conditional_sources),
        ]
        
        for name, fetcher in fetchers:
            print(f"  Fetching {name}...")
            try:
                result = fetcher()
                all_data.update(result)
            except Exception as e:
                print(f"    Error: {e}")
        
        # Compute signals
        print("\n🧮 Computing signals...")
        gold_signals = self.compute_gold_signals(all_data)
        vol_signals = self.compute_volatility_signals(all_data)
        positions = self.generate_positions(gold_signals, vol_signals)
        
        # Combine all
        result = {
            'timestamp': datetime.now().isoformat(),
            'lookback_days': self.lookback_days,
            'data_sources': list(all_data.keys()),
            'gold_signals': gold_signals,
            'vol_signals': vol_signals,
            'positions': positions,
            'raw_data_summary': {k: {sk: len(v) for sk, v in d.items() if hasattr(v, '__len__')} for k, d in all_data.items() if d}
        }
        
        return result
    
    def print_summary(self, result: Dict):
        """Print formatted summary"""
        print("\n" + "=" * 60)
        print("GOLD & VOLATILITY STRATEGY v2 - SIGNALS SUMMARY")
        print("=" * 60)
        
        gs = result['gold_signals']
        vs = result['vol_signals']
        
        print(f"\n📈 GOLD DIRECTION: {gs['gold_direction']} (Confidence: {gs['gold_confidence']:.1%})")
        print(f"   Raw Score: {gs['raw_score']}/{gs['max_score']}")
        
        print(f"\n📊 VOLATILITY REGIME: {vs['term_structure']}")
        print(f"   VIX Direction: {vs['vix_direction']}")
        print(f"   SKEW Signal: {vs['skew_signal']}")
        
        print(f"\n💡 KEY REASONING:")
        for r in gs['reasoning'][:12]:
            print(f"   • {r}")
        for r in vs['reasoning'][:8]:
            print(f"   • {r}")
        
        print(f"\n🎯 RECOMMENDED POSITIONS:")
        for sym, pos in result['positions'].items():
            note = pos.get('note', '')
            print(f"   {sym:16s} | {pos['direction']:6s} | {pos['weight']*100:5.1f}% | {pos['type']:12s} | {note}")
        
        print(f"\n📈 DATA SOURCES USED: {len(result['data_sources'])}")
        for src in result['data_sources']:
            print(f"   • {src}")
        
        # Portfolio summary
        total_weight = sum(p['weight'] for p in result['positions'].values())
        long_weight = sum(p['weight'] for p in result['positions'].values() if p['direction'] == 'LONG')
        short_weight = sum(p['weight'] for p in result['positions'].values() if p['direction'] == 'SHORT')
        
        print(f"\n📊 PORTFOLIO SUMMARY:")
        print(f"   Total Gross: {total_weight*100:.1f}%")
        print(f"   Long: {long_weight*100:.1f}%")
        print(f"   Short: {short_weight*100:.1f}%")
        print(f"   Net: {(long_weight-short_weight)*100:.1f}%")
        print(f"   Positions: {len(result['positions'])}")


def run_backtest(lookback_days: int = 252) -> Dict:
    """Run the gold/volatility strategy backtest"""
    strategy = GoldVolatilityStrategyV2(lookback_days=lookback_days)
    result = strategy.run_full_analysis()
    strategy.print_summary(result)
    return result


if __name__ == '__main__':
    result = run_backtest(252)
    
    # Save results
    import json
    output_file = f"logs/gold_vol_strategy_v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\n💾 Results saved to {output_file}")