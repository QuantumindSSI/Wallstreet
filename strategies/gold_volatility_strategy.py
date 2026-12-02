#!/usr/bin/env python3
"""
Gold & Volatility Strategy - Multi-Source Free Data Integration
Leverages ALL free OpenBB providers for gold/volatility alpha
"""

from openbb import obb
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


class GoldVolatilityStrategy:
    """
    Comprehensive gold & volatility strategy using ALL free OpenBB providers:
    
    Data Sources (ALL FREE):
    1. FRED - Gold prices (GOLDAMGBD228NLBM), TIPS, breakeven inflation, real rates, DXY
    2. CBOE - VIX, VIX term structure, VVIX, SKEW, put/call ratio
    3. EIA - Oil inventory, crude prices (gold-oil correlation)
    4. Deribit - BTC volatility, crypto vol as risk sentiment
    5. ECB - EUR/USD, European rates, yield curve
    6. TMX - Canadian gold miners (GDX equivalents)
    7. IMF - Global growth, commodity forecasts
    8. OECD - Leading indicators, CLI
    9. JODI - Oil supply/demand
    10. Federal Reserve - Monetary policy, balance sheet
    11. BLS - CPI, PPI (inflation expectations)
    12. CBOE Options - VIX term structure, skew
    13. News - Gold/sentiment headlines
    """
    
    def __init__(self, lookback_days: int = 252):
        self.lookback_days = lookback_days
        self.start_date = (datetime.now() - timedelta(days=lookback_days)).strftime('%Y-%m-%d')
        self.end_date = datetime.now().strftime('%Y-%m-%d')
        self.signals = {}
        self.data_cache = {}
    
    # =========================================================================
    # DATA FETCHING - ALL FREE SOURCES
    # =========================================================================
    
    def fetch_fred_gold_data(self) -> Dict:
        """Fetch gold-related data from FRED (FREE)"""
        data = {}
        
        # Gold price (LBMA Gold Price)
        try:
            gold = obb.fred.commodity.price('GOLDAMGBD228NLBM', start_date=self.start_date, end_date=self.end_date)
            data['gold_price'] = gold.to_dataframe()
        except Exception as e:
            print(f"FRED gold price error: {e}")
        
        # TIPS yields (real rates) - 5Y, 10Y
        for tenor in ['5', '10', '30']:
            try:
                tips = obb.fred.fixedincome.rate(f'DFII{tenor}', start_date=self.start_date, end_date=self.end_date)
                data[f'tips_{tenor}y'] = tips.to_dataframe()
            except:
                pass
        
        # Breakeven inflation (T10YIE, T5YIE)
        try:
            bei_10 = obb.fred.fixedincome.rate('T10YIE', start_date=self.start_date, end_date=self.end_date)
            data['bei_10y'] = bei_10.to_dataframe()
        except:
            pass
        
        try:
            bei_5 = obb.fred.fixedincome.rate('T5YIE', start_date=self.start_date, end_date=self.end_date)
            data['bei_5y'] = bei_5.to_dataframe()
        except:
            pass
        
        # Dollar index (DXY) - DTWEXBGS
        try:
            dxy = obb.fred.fixedincome.rate('DTWEXBGS', start_date=self.start_date, end_date=self.end_date)
            data['dxy'] = dxy.to_dataframe()
        except:
            pass
        
        # Real federal funds rate
        try:
            rff = obb.fred.fixedincome.rate('DFEDTARU', start_date=self.start_date, end_date=self.end_date)
            data['real_ff'] = rff.to_dataframe()
        except:
            pass
        
        # CPI/PPI for inflation expectations
        try:
            cpi = obb.fred.economy.cpi(start_date=self.start_date, end_date=self.end_date)
            data['cpi'] = cpi.to_dataframe()
        except:
            pass
        
        return data
    
    def fetch_cboe_volatility(self) -> Dict:
        """Fetch volatility data from CBOE (FREE)"""
        data = {}
        
        # VIX index
        try:
            vix = obb.cboe.index.historical('VIX', start_date=self.start_date, end_date=self.end_date)
            data['vix'] = vix.to_dataframe()
        except Exception as e:
            print(f"CBOE VIX error: {e}")
        
        # VIX term structure (VIX9D, VIX3M, VIX6M)
        for term in ['VIX9D', 'VIX3M', 'VIX6M']:
            try:
                vix_term = obb.cboe.index.historical(term, start_date=self.start_date, end_date=self.end_date)
                data[f'vix_{term.lower()}'] = vix_term.to_dataframe()
            except:
                pass
        
        # VVIX (VIX of VIX)
        try:
            vvix = obb.cboe.index.historical('VVIX', start_date=self.start_date, end_date=self.end_date)
            data['vvix'] = vvix.to_dataframe()
        except:
            pass
        
        # SKEW index
        try:
            skew = obb.cboe.index.historical('SKEW', start_date=self.start_date, end_date=self.end_date)
            data['skew'] = skew.to_dataframe()
        except:
            pass
        
        # Put/Call ratio
        try:
            pc = obb.cboe.equity.put_call_ratio(start_date=self.start_date, end_date=self.end_date)
            data['put_call'] = pc.to_dataframe()
        except:
            pass
        
        return data
    
    def fetch_eia_energy(self) -> Dict:
        """Fetch energy/oil data from EIA (FREE)"""
        data = {}
        
        # WTI crude price
        try:
            wti = obb.eia.petroleum.price('RWTC', start_date=self.start_date, end_date=self.end_date)
            data['wti'] = wti.to_dataframe()
        except Exception as e:
            print(f"EIA WTI error: {e}")
        
        # Brent crude
        try:
            brent = obb.eia.petroleum.price('DCOILBRENTEU', start_date=self.start_date, end_date=self.end_date)
            data['brent'] = brent.to_dataframe()
        except:
            pass
        
        # Crude inventory
        try:
            inv = obb.eia.petroleum.inventory('WCESTUS1', start_date=self.start_date, end_date=self.end_date)
            data['crude_inv'] = inv.to_dataframe()
        except:
            pass
        
        # Gasoline/diesel cracks
        for product in ['RGC', 'RDTC']:
            try:
                crack = obb.eia.petroleum.price(product, start_date=self.start_date, end_date=self.end_date)
                data[f'crack_{product.lower()}'] = crack.to_dataframe()
            except:
                pass
        
        return data
    
    def fetch_deribit_volatility(self) -> Dict:
        """Fetch crypto volatility from Deribit (FREE)"""
        data = {}
        
        # BTC volatility index
        try:
            btc_vol = obb.deribit.volatility.index('BTC', start_date=self.start_date, end_date=self.end_date)
            data['btc_vol'] = btc_vol.to_dataframe()
        except Exception as e:
            print(f"Deribit BTC vol error: {e}")
        
        # ETH volatility
        try:
            eth_vol = obb.deribit.volatility.index('ETH', start_date=self.start_date, end_date=self.end_date)
            data['eth_vol'] = eth_vol.to_dataframe()
        except:
            pass
        
        # BTC/USD price
        try:
            btc = obb.deribit.market.price('BTC-PERPETUAL', start_date=self.start_date, end_date=self.end_date)
            data['btc_price'] = btc.to_dataframe()
        except:
            pass
        
        return data
    
    def fetch_ecb_fx_rates(self) -> Dict:
        """Fetch EUR/USD and European rates from ECB (FREE)"""
        data = {}
        
        # EUR/USD
        try:
            eurusd = obb.ecb.exchange_rates(symbol='EURUSD', start_date=self.start_date, end_date=self.end_date)
            data['eurusd'] = eurusd.to_dataframe()
        except Exception as e:
            print(f"ECB EUR/USD error: {e}")
        
        # EUR yield curve
        try:
            yc = obb.ecb.yield_curve(start_date=self.start_date, end_date=self.end_date)
            data['eur_yc'] = yc.to_dataframe()
        except:
            pass
        
        # Euro short term rate (ESTR)
        try:
            estr = obb.ecb.euro_short_term_rate(start_date=self.start_date, end_date=self.end_date)
            data['estr'] = estr.to_dataframe()
        except:
            pass
        
        return data
    
    def fetch_tmx_gold_miners(self) -> Dict:
        """Fetch Canadian gold miners from TMX (FREE)"""
        data = {}
        
        # Major Canadian gold miners
        miners = ['AEM', 'ABX', 'KGC', 'WPM', 'FNV', 'OR', 'IMG', 'SG', 'TXG', 'GCM']
        
        for miner in miners[:5]:  # Limit API calls
            try:
                quote = obb.tmx.equity.quote(miner)
                hist = obb.tmx.equity.historical(miner, start_date=self.start_date, end_date=self.end_date)
                data[miner] = {'quote': quote.to_dataframe(), 'history': hist.to_dataframe()}
            except:
                pass
        
        return data
    
    def fetch_imf_commodity(self) -> Dict:
        """Fetch IMF commodity forecasts (FREE)"""
        data = {}
        
        try:
            # Gold forecast
            gold_fc = obb.imf.indicators(symbol='PCPS::PGOLD', country='G001', frequency='monthly', 
                                          start_date=self.start_date, end_date=self.end_date)
            data['imf_gold'] = gold_fc.to_dataframe()
        except Exception as e:
            print(f"IMF gold error: {e}")
        
        try:
            # Oil forecast
            oil_fc = obb.imf.indicators(symbol='PCPS::POILBRE', country='G001', frequency='monthly',
                                         start_date=self.start_date, end_date=self.end_date)
            data['imf_oil'] = oil_fc.to_dataframe()
        except:
            pass
        
        return data
    
    def fetch_oecd_indicators(self) -> Dict:
        """Fetch OECD leading indicators (FREE)"""
        data = {}
        
        try:
            cli = obb.oecd.composite_leading_indicator(country='united_states', start_date=self.start_date)
            data['us_cli'] = cli.to_dataframe()
        except Exception as e:
            print(f"OECD CLI error: {e}")
        
        try:
            cli_world = obb.oecd.composite_leading_indicator(country='oecd', start_date=self.start_date)
            data['oecd_cli'] = cli_world.to_dataframe()
        except:
            pass
        
        return data
    
    def fetch_jodi_oil(self) -> Dict:
        """Fetch JODI oil supply/demand (FREE)"""
        data = {}
        
        try:
            # World oil balance
            oil_bal = obb.jodi.oil.balance(country='world', start_date=self.start_date, end_date=self.end_date)
            data['world_oil_balance'] = oil_bal.to_dataframe()
        except Exception as e:
            print(f"JODI oil error: {e}")
        
        try:
            # Major producers
            for country in ['saudi_arabia', 'russia', 'united_states', 'china']:
                prod = obb.jodi.oil.production(country=country, start_date=self.start_date, end_date=self.end_date)
                data[f'oil_prod_{country}'] = prod.to_dataframe()
        except:
            pass
        
        return data
    
    def fetch_fred_inflation(self) -> Dict:
        """Fetch inflation expectations from FRED (FREE)"""
        data = {}
        
        # 5Y5Y forward inflation
        try:
            f5y5y = obb.fred.fixedincome.rate('T5YIFR', start_date=self.start_date, end_date=self.end_date)
            data['f5y5y'] = f5y5y.to_dataframe()
        except Exception as e:
            print(f"FRED 5Y5Y error: {e}")
        
        # Michigan inflation expectations
        try:
            mich = obb.fred.economy.survey('MICH', start_date=self.start_date, end_date=self.end_date)
            data['michigan_inf'] = mich.to_dataframe()
        except:
            pass
        
        return data
    
    def fetch_news_sentiment(self) -> Dict:
        """Fetch gold-related news (FREE)"""
        data = {}
        
        try:
            gold_news = obb.news.company('GLD', limit=50)
            data['gold_news'] = gold_news.to_dataframe()
        except Exception as e:
            print(f"News error: {e}")
        
        try:
            miners_news = obb.news.company('GDX', limit=30)
            data['miners_news'] = miners_news.to_dataframe()
        except:
            pass
        
        return data
    
    # =========================================================================
    # SIGNAL GENERATION
    # =========================================================================
    
    def compute_gold_signals(self, data: Dict) -> Dict:
        """Compute gold trading signals from all data sources"""
        signals = {
            'gold_direction': 'NEUTRAL',
            'gold_confidence': 0.0,
            'vol_regime': 'NORMAL',
            'positions': {},
            'reasoning': []
        }
        
        score = 0
        max_score = 0
        
        # 1. Real rates (TIPS) - PRIMARY DRIVER
        if 'tips_10y' in data and not data['tips_10y'].empty:
            tips = data['tips_10y'].sort_values('date')
            if len(tips) > 20:
                current = tips['value'].iloc[-1]
                ma20 = tips['value'].rolling(20).mean().iloc[-1]
                mom = tips['value'].iloc[-1] - tips['value'].iloc[-20]
                
                max_score += 20
                if current < ma20 and mom < 0:
                    score += 20
                    signals['reasoning'].append("Real rates declining - BULLISH gold")
                elif current > ma20 and mom > 0:
                    score -= 15
                    signals['reasoning'].append("Real rates rising - BEARISH gold")
        
        # 2. Breakeven inflation
        if 'bei_10y' in data and not data['bei_10y'].empty:
            bei = data['bei_10y'].sort_values('date')
            if len(bei) > 20:
                current = bei['value'].iloc[-1]
                max_score += 15
                if current > 2.5:
                    score += 15
                    signals['reasoning'].append("High inflation expectations - BULLISH gold")
                elif current < 1.8:
                    score -= 10
                    signals['reasoning'].append("Low inflation expectations - BEARISH gold")
        
        # 3. Dollar index (inverse correlation)
        if 'dxy' in data and not data['dxy'].empty:
            dxy = data['dxy'].sort_values('date')
            if len(dxy) > 20:
                current = dxy['value'].iloc[-1]
                ma20 = dxy['value'].rolling(20).mean().iloc[-1]
                max_score += 15
                if current < ma20:
                    score += 15
                    signals['reasoning'].append("Weak USD - BULLISH gold")
                else:
                    score -= 10
                    signals['reasoning'].append("Strong USD - BEARISH gold")
        
        # 4. Real Fed Funds Rate
        if 'real_ff' in data and not data['real_ff'].empty:
            rff = data['real_ff'].sort_values('date')
            if len(rff) > 20:
                current = rff['value'].iloc[-1]
                max_score += 15
                if current < 0:
                    score += 15
                    signals['reasoning'].append("Negative real rates - BULLISH gold")
                elif current > 2:
                    score -= 15
                    signals['reasoning'].append("High real rates - BEARISH gold")
        
        # 5. VIX / Risk sentiment
        if 'vix' in data and not data['vix'].empty:
            vix = data['vix'].sort_values('date')
            if len(vix) > 20:
                current = vix['close'].iloc[-1]
                ma20 = vix['close'].rolling(20).mean().iloc[-1]
                max_score += 10
                if current > 25 or current > ma20 * 1.3:
                    score += 10
                    signals['reasoning'].append("High fear/VIX - BULLISH gold (safe haven)")
                    signals['vol_regime'] = 'HIGH'
                elif current < 15:
                    score -= 5
                    signals['vol_regime'] = 'LOW'
        
        # 6. VIX Term Structure (Contango/Backwardation)
        vix_terms = {}
        for term in ['vix', 'vix_vix9d', 'vix_vix3m', 'vix_vix6m']:
            if term in data and not data[term].empty:
                vix_terms[term] = data[term].sort_values('date')['close'].iloc[-1]
        
        if len(vix_terms) >= 3:
            max_score += 10
            # Backwardation (spot > future) = stress = bullish gold
            spot = vix_terms.get('vix', 0)
            fut3m = vix_terms.get('vix_vix3m', spot)
            if spot > fut3m * 1.05:
                score += 10
                signals['reasoning'].append("VIX backwardation - market stress, BULLISH gold")
            elif spot < fut3m * 0.95:
                score -= 5
        
        # 7. SKEW (tail risk)
        if 'skew' in data and not data['skew'].empty:
            skew = data['skew'].sort_values('date')
            if len(skew) > 20:
                current = skew['close'].iloc[-1]
                max_score += 5
                if current > 140:
                    score += 5
                    signals['reasoning'].append("High SKEW - tail risk hedging, BULLISH gold")
        
        # 8. Gold/Oil ratio
        if 'gold_price' in data and 'wti' in data:
            gold = data['gold_price'].sort_values('date')
            wti = data['wti'].sort_values('date')
            if len(gold) > 20 and len(wti) > 20:
                ratio = gold['value'].iloc[-1] / wti['value'].iloc[-1]
                max_score += 10
                if ratio > 25:  # Historically high
                    score -= 8
                    signals['reasoning'].append("Gold/oil ratio elevated - mean reversion risk")
                elif ratio < 15:
                    score += 8
                    signals['reasoning'].append("Gold/oil ratio depressed - BULLISH gold")
        
        # 9. Crypto volatility as risk proxy
        if 'btc_vol' in data and not data['btc_vol'].empty:
            btc_vol = data['btc_vol'].sort_values('date')
            if len(btc_vol) > 20:
                current = btc_vol['close'].iloc[-1]
                ma20 = btc_vol['close'].rolling(20).mean().iloc[-1]
                max_score += 5
                if current > ma20 * 1.5:
                    score += 5
                    signals['reasoning'].append("Crypto vol spike - risk off, BULLISH gold")
        
        # 10. IMF Gold Forecast
        if 'imf_gold' in data and not data['imf_gold'].empty:
            imf = data['imf_gold'].sort_values('date')
            if len(imf) > 1:
                latest = imf['value'].iloc[-1]
                prev = imf['value'].iloc[-2]
                max_score += 5
                if latest > prev:
                    score += 5
                    signals['reasoning'].append("IMF gold forecast rising")
                else:
                    score -= 3
        
        # 11. OECD CLI (global growth proxy)
        if 'oecd_cli' in data and not data['oecd_cli'].empty:
            cli = data['oecd_cli'].sort_values('date')
            if len(cli) > 3:
                mom = cli['value'].iloc[-1] - cli['value'].iloc[-3]
                max_score += 5
                if mom < 0:
                    score += 5
                    signals['reasoning'].append("Global growth slowing - BULLISH gold")
        
        # 12. Canadian Gold Miners Momentum (TMX)
        if data.get('tmx_gold_miners'):
            miner_mom = []
            for miner, d in data['tmx_gold_miners'].items():
                if 'history' in d and not d['history'].empty:
                    hist = d['history'].sort_values('date')
                    if len(hist) > 20:
                        mom = hist['close'].iloc[-1] / hist['close'].iloc[-20] - 1
                        miner_mom.append(mom)
            if miner_mom:
                avg_mom = np.mean(miner_mom)
                max_score += 10
                if avg_mom > 0.1:
                    score += 10
                    signals['reasoning'].append("Gold miners showing strong momentum")
                elif avg_mom < -0.1:
                    score -= 5
        
        # 13. News Sentiment (simplified)
        if 'gold_news' in data and not data['gold_news'].empty:
            # Count positive/negative keywords
            pass  # Simplified for now
        
        # Normalize score
        if max_score > 0:
            normalized = score / max_score
            signals['gold_confidence'] = abs(normalized)
            
            if normalized > 0.3:
                signals['gold_direction'] = 'BULLISH'
            elif normalized < -0.3:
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
        
        # VIX level
        if 'vix' in data and not data['vix'].empty:
            vix = data['vix'].sort_values('date')
            current = vix['close'].iloc[-1]
            ma20 = vix['close'].rolling(20).mean().iloc[-1]
            ma50 = vix['close'].rolling(50).mean().iloc[-1]
            
            if current > ma20 * 1.2 and current > ma50 * 1.1:
                signals['vix_direction'] = 'MEAN_REVERT_DOWN'
                signals['reasoning'].append("VIX elevated - mean reversion short vol")
            elif current < ma20 * 0.8 and current < ma50 * 0.9:
                signals['vix_direction'] = 'MEAN_REVERT_UP'
                signals['reasoning'].append("VIX suppressed - long vol protection")
        
        # Term structure
        vix_spot = data.get('vix', pd.DataFrame()).sort_values('date')['close'].iloc[-1] if 'vix' in data else 0
        vix_3m = data.get('vix_vix3m', pd.DataFrame()).sort_values('date')['close'].iloc[-1] if 'vix_vix3m' in data else vix_spot
        
        if vix_spot > vix_3m * 1.05:
            signals['term_structure'] = 'BACKWARDATION'
            signals['reasoning'].append("VIX backwardation - stress, long VIX calls")
        elif vix_spot < vix_3m * 0.95:
            signals['term_structure'] = 'STEEP_CONTANGO'
            signals['reasoning'].append("Steep contango - carry short VIX futures")
        
        # SKEW
        if 'skew' in data and not data['skew'].empty:
            skew = data['skew'].sort_values('date')['close'].iloc[-1]
            if skew > 150:
                signals['skew_signal'] = 'HIGH_TAIL_RISK'
                signals['reasoning'].append("Extreme tail risk pricing - buy OTM puts")
        
        # VVIX/VIX ratio
        if 'vvix' in data and 'vix' in data:
            vvix = data['vvix'].sort_values('date')['close'].iloc[-1]
            vix = data['vix'].sort_values('date')['close'].iloc[-1]
            ratio = vvix / vix if vix > 0 else 0
            if ratio > 5:
                signals['reasoning'].append("High VVIX/VIX - vol of vol elevated")
        
        return signals
    
    def generate_positions(self, gold_signals: Dict, vol_signals: Dict) -> Dict:
        """Generate specific position recommendations"""
        positions = {}
        
        gold_dir = gold_signals['gold_direction']
        gold_conf = gold_signals['gold_confidence']
        vol_regime = gold_signals.get('vol_regime', 'NORMAL')
        
        base_size = 0.10  # 10% base allocation per position
        
        # Gold ETF positions
        if gold_dir == 'BULLISH':
            positions['GLD'] = {'weight': base_size * gold_conf, 'direction': 'LONG', 'type': 'ETF'}
            positions['IAU'] = {'weight': base_size * 0.5 * gold_conf, 'direction': 'LONG', 'type': 'ETF'}
            positions['GLDM'] = {'weight': base_size * 0.5 * gold_conf, 'direction': 'LONG', 'type': 'ETF'}
            
            # Gold miners (leveraged beta)
            positions['GDX'] = {'weight': base_size * 1.5 * gold_conf, 'direction': 'LONG', 'type': 'MINERS'}
            positions['GDXJ'] = {'weight': base_size * 1.0 * gold_conf, 'direction': 'LONG', 'type': 'JR_MINERS'}
            
            # Leveraged gold (if high confidence)
            if gold_conf > 0.5:
                positions['NUGT'] = {'weight': base_size * 0.5 * gold_conf, 'direction': 'LONG', 'type': 'LEVERAGED'}
                positions['JNUG'] = {'weight': base_size * 0.3 * gold_conf, 'direction': 'LONG', 'type': 'JR_LEVERAGED'}
        
        elif gold_dir == 'BEARISH':
            positions['GLD'] = {'weight': base_size * gold_conf, 'direction': 'SHORT', 'type': 'ETF'}
            positions['GDX'] = {'weight': base_size * 1.5 * gold_conf, 'direction': 'SHORT', 'type': 'MINERS'}
            positions['DUST'] = {'weight': base_size * 0.5 * gold_conf, 'direction': 'LONG', 'type': 'INVERSE_MINERS'}
        
        # Volatility positions
        if vol_signals['term_structure'] == 'BACKWARDATION':
            positions['VIX_CALLS'] = {'weight': 0.02, 'direction': 'LONG', 'type': 'OPTIONS', 'strike': 'OTM', 'expiry': '1M'}
            positions['VIX_FUTURES'] = {'weight': 0.03, 'direction': 'LONG', 'type': 'FUTURES'}
        
        elif vol_signals['term_structure'] == 'STEEP_CONTANGO':
            positions['VIX_FUTURES'] = {'weight': 0.03, 'direction': 'SHORT', 'type': 'FUTURES', 'note': 'Carry trade'}
            positions['SVXY'] = {'weight': 0.02, 'direction': 'LONG', 'type': 'INVERSE_VIX'}
        
        # Tail risk hedge
        if vol_signals.get('skew_signal') == 'HIGH_TAIL_RISK':
            positions['SPY_PUTS'] = {'weight': 0.01, 'direction': 'LONG', 'type': 'OPTIONS', 'strike': '95%', 'expiry': '1M'}
            positions['GLD_CALLS'] = {'weight': 0.01, 'direction': 'LONG', 'type': 'OPTIONS', 'strike': '105%', 'expiry': '1M'}
        
        # Pair trades
        if gold_signals['gold_direction'] == 'BULLISH' and vol_signals['vix_direction'] == 'MEAN_REVERT_DOWN':
            # Long gold / Short VIX
            positions['GLD_VIX_PAIR'] = {'weight': 0.05, 'direction': 'LONG_GOLD_SHORT_VOL', 'type': 'PAIR'}
        
        # Currency hedge (gold vs USD)
        if 'dxy' in gold_signals.get('reasoning', []):
            positions['UUP'] = {'weight': 0.02, 'direction': 'SHORT', 'type': 'USD_HEDGE'}
        
        return positions
    
    def run_full_analysis(self) -> Dict:
        """Run complete gold/volatility analysis"""
        print("=" * 60)
        print("GOLD & VOLATILITY STRATEGY - MULTI-SOURCE ANALYSIS")
        print("=" * 60)
        
        all_data = {}
        
        # Fetch all data sources
        print("\n📊 Fetching data from all free sources...")
        
        fetchers = [
            ("FRED Gold/Inflation", self.fetch_fred_gold_data),
            ("FRED Inflation Expectations", self.fetch_fred_inflation),
            ("CBOE Volatility", self.fetch_cboe_volatility),
            ("EIA Energy/Oil", self.fetch_eia_energy),
            ("Deribit Crypto Vol", self.fetch_deribit_volatility),
            ("ECB FX/Rates", self.fetch_ecb_fx_rates),
            ("TMX Gold Miners", self.fetch_tmx_gold_miners),
            ("IMF Commodity Forecasts", self.fetch_imf_commodity),
            ("OECD Leading Indicators", self.fetch_oecd_indicators),
            ("JODI Oil Supply/Demand", self.fetch_jodi_oil),
            ("News Sentiment", self.fetch_news_sentiment),
        ]
        
        for name, fetcher in fetchers:
            print(f"  Fetching {name}...")
            try:
                all_data[name.lower().replace(' ', '_').replace('/', '_')] = fetcher()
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
        print("GOLD & VOLATILITY STRATEGY - SIGNALS SUMMARY")
        print("=" * 60)
        
        gs = result['gold_signals']
        vs = result['vol_signals']
        
        print(f"\n📈 GOLD DIRECTION: {gs['gold_direction']} (Confidence: {gs['gold_confidence']:.1%})")
        print(f"   Raw Score: {gs['raw_score']}/{gs['max_score']}")
        
        print(f"\n📊 VOLATILITY REGIME: {vs['term_structure']}")
        print(f"   VIX Direction: {vs['vix_direction']}")
        print(f"   SKEW Signal: {vs['skew_signal']}")
        
        print(f"\n💡 KEY REASONING:")
        for r in gs['reasoning'][:10]:
            print(f"   • {r}")
        for r in vs['reasoning'][:5]:
            print(f"   • {r}")
        
        print(f"\n🎯 RECOMMENDED POSITIONS:")
        for sym, pos in result['positions'].items():
            print(f"   {sym:12s} | {pos['direction']:6s} | {pos['weight']*100:5.1f}% | {pos['type']}")
        
        print(f"\n📈 DATA SOURCES USED: {len(result['data_sources'])}")
        for src in result['data_sources']:
            print(f"   • {src}")


def run_backtest(lookback_days: int = 252) -> Dict:
    """Run the gold/volatility strategy backtest"""
    strategy = GoldVolatilityStrategy(lookback_days=lookback_days)
    result = strategy.run_full_analysis()
    strategy.print_summary(result)
    return result


if __name__ == '__main__':
    result = run_backtest(252)
    
    # Save results
    import json
    output_file = f"logs/gold_vol_strategy_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\n💾 Results saved to {output_file}")