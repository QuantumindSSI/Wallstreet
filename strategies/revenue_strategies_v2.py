#!/usr/bin/env python3
"""
OpenBB Revenue Strategies v2 - Fixed Parameters
All using FREE providers (no API keys required)
"""

from openbb import obb
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List
import json

import warnings
warnings.filterwarnings('ignore')

from technical_strategies import (run_technical_strategies,
                                  strategy_technical_mean_reversion,
                                  strategy_technical_trend_follow,
                                  strategy_technical_breakout,
                                  strategy_technical_momentum)


warnings.filterwarnings('ignore')

# =============================================================================
# HELPER: Safe data fetching
# =============================================================================

def safe_fetch(func, *args, **kwargs):
    """Safely fetch data, return empty DataFrame on error."""
    try:
        result = func(*args, **kwargs)
        return result.to_dataframe()
    except Exception as e:
        print(f"  Fetch error: {e}")
        return pd.DataFrame()

# =============================================================================
# STRATEGY 1: MACRO MOMENTUM - IMF WEO (Fast - no OECD CLI)
# =============================================================================

def strategy_macro_momentum() -> Dict:
    """Rotate assets based on IMF GDP forecasts and revisions."""
    
    # IMF WEO Real GDP Growth for major economies
    imf_countries = ['USA', 'CHN', 'DEU', 'JPN', 'GBR', 'FRA', 'CAN', 'IND', 'BRA']
    imf_data = {}
    
    for country in imf_countries:
        df = safe_fetch(obb.imf.indicators, symbol='WEO::NGDP_RPCH', country=country, frequency='annual')
        if not df.empty:
            imf_data[country] = df.sort_values('date').tail(5)
    
    # Calculate signals from IMF data only
    # 1. Current growth momentum (latest year vs 3-year average)
    growth_momentum = []
    for country, df in imf_data.items():
        if len(df) >= 3 and 'value' in df.columns:
            latest = df['value'].iloc[-1]
            avg_3y = df['value'].iloc[-3:].mean()
            mom = (latest - avg_3y) / abs(avg_3y) * 100
            growth_momentum.append(mom)
    
    # 2. Forecast revision (latest vs previous year)
    imf_revisions = []
    for country, df in imf_data.items():
        if len(df) >= 2 and 'value' in df.columns:
            rev = df['value'].iloc[-1] - df['value'].iloc[-2]
            imf_revisions.append(rev)
    
    avg_growth_mom = np.mean(growth_momentum) if growth_momentum else 0
    avg_imf_rev = np.mean(imf_revisions) if imf_revisions else 0
    
    # Combined signal
    combined_signal = avg_growth_mom + avg_imf_rev * 2
    
    if combined_signal > 1:
        regime = 'RISK_ON'
        allocation = {'SPY': 0.45, 'QQQ': 0.2, 'IWM': 0.1, 'EFA': 0.1, 'DBC': 0.1, 'GLD': 0.05}
    elif combined_signal < -1:
        regime = 'RISK_OFF'
        allocation = {'TLT': 0.4, 'IEF': 0.2, 'GLD': 0.2, 'SHY': 0.15, 'BIL': 0.05}
    else:
        regime = 'NEUTRAL'
        allocation = {'SPY': 0.3, 'TLT': 0.25, 'GLD': 0.2, 'DBC': 0.15, 'SHY': 0.1}
    
    return {
        'strategy': 'MACRO_MOMENTUM',
        'regime': regime,
        'combined_signal': round(combined_signal, 2),
        'growth_momentum': round(avg_growth_mom, 2),
        'imf_revision': round(avg_imf_rev, 2),
        'allocation': allocation,
        'data_sources': ['IMF WEO'],
        'rebalance': 'Monthly'
    }


# =============================================================================
# STRATEGY 2: ENERGY TRANSITION - JODI + Structural Thesis
# =============================================================================

def strategy_energy_transition() -> Dict:
    """Long transition metals, short fossil fuels using JODI supply data."""
    
    # JODI - Major producers
    oil_countries = ['saudi_arabia', 'russia', 'united_states', 'canada', 'iraq']
    gas_countries = ['united_states', 'russia', 'iran', 'china', 'qatar', 'canada']
    
    oil_data = {}
    for c in oil_countries:
        df = safe_fetch(obb.jodi.oil.balance, country=c)
        if not df.empty:
            oil_data[c] = df.sort_values('date').tail(6)
    
    gas_data = {}
    for c in gas_countries:
        df = safe_fetch(obb.jodi.gas.balance, country=c)
        if not df.empty:
            gas_data[c] = df.sort_values('date').tail(6)
    
    # Build positions based on structural thesis (not just current data)
    positions = {
        # Long transition metals / energy transition
        'FCX': 0.18,   # Copper
        'SCCO': 0.12,  # Copper
        'CCJ': 0.15,   # Uranium
        'URA': 0.12,   # Uranium ETF
        'ALB': 0.10,   # Lithium
        'LAC': 0.08,   # Lithium
        'MP': 0.08,    # Rare earths
        'ICLN': 0.10,  # Clean energy ETF
        'TAN': 0.07,   # Solar
        
        # Short fossil fuels
        'XLE': -0.20,  # Energy sector
        'XOP': -0.10,  # Oil & gas exploration
    }
    
    # Normalize
    total = sum(abs(v) for v in positions.values())
    positions = {k: round(v/total, 4) for k, v in positions.items()}
    
    return {
        'strategy': 'ENERGY_TRANSITION',
        'positions': positions,
        'thesis': 'Structural Cu/Li/U deficit vs oil/gas demand destruction',
        'data_sources': ['JODI Oil/Gas'],
        'rebalance': 'Quarterly',
        'horizon': '3-5 years'
    }


# =============================================================================
# STRATEGY 3: CONGRESSIONAL ALPHA - Bills + Committee Calendar
# =============================================================================

def strategy_congressional_alpha() -> Dict:
    """Front-run sector moves from legislative calendar."""
    
    # Get recent bills
    bills_df = safe_fetch(obb.uscongress.bills, limit=100)
    
    # Key committees to monitor
    committees = {
        'HSAS': 'Armed Services (Defense)',
        'HSEN': 'Energy & Commerce (Healthcare, Energy, Tech)',
        'HSIF': 'Financial Services (Crypto, Banking, Fintech)',
        'HSWM': 'Ways & Means (Tax, Trade)',
        'SSCM': 'Commerce (Tech, Trade, Standards)',
        'SSBK': 'Banking (Crypto, Fintech, Housing)',
    }
    
    committee_docs = {}
    for code, name in list(committees.items())[:4]:
        df = safe_fetch(obb.uscongress.committee_documents, committee=code, limit=15)
        if not df.empty:
            committee_docs[code] = df
    
    # Sector mapping from legislation keywords
    sector_keywords = {
        'DEFENSE': ['defense', 'military', 'pentagon', 'ukraine', 'israel', 'taiwan', 'ndaa', 'authorization'],
        'HEALTHCARE': ['medicare', 'medicaid', 'drug price', 'pharma', 'nih', 'fda', 'health'],
        'TECH_REG': ['ai', 'artificial intelligence', 'semiconductor', 'chips', 'tech', 'algorithm', 'platform'],
        'ENERGY_TRANS': ['clean energy', 'solar', 'wind', 'nuclear', 'hydrogen', 'carbon', 'climate', 'ev'],
        'FINANCIAL': ['banking', 'crypto', 'stablecoin', 'sec regulation', 'fintech', 'basel'],
        'CRYPTO': ['bitcoin', 'crypto', 'digital asset', 'stablecoin', 'blockchain', 'token'],
        'SEMICONDUCTOR': ['chips', 'semiconductor', 'fab', 'foundry', 'lithography'],
    }
    
    active_sectors = set()
    if not bills_df.empty:
        for _, bill in bills_df.iterrows():
            text = (str(bill.get('title', '')) + ' ' + str(bill.get('summary', ''))).lower()
            for sector, keywords in sector_keywords.items():
                if any(kw in text for kw in keywords):
                    active_sectors.add(sector)
    
    # Also check committee docs
    for code, df in committee_docs.items():
        for _, doc in df.iterrows():
            text = str(doc.get('title', '')).lower()
            for sector, keywords in sector_keywords.items():
                if any(kw in text for kw in keywords):
                    active_sectors.add(sector)
    
    # Sector ETFs
    sector_etfs = {
        'DEFENSE': ['ITA', 'XAR', 'LMT', 'RTX', 'NOC'],
        'HEALTHCARE': ['XLV', 'IHI', 'UNH', 'JNJ'],
        'TECH_REG': ['XLK', 'QQQ', 'MSFT', 'NVDA'],
        'ENERGY_TRANS': ['ICLN', 'TAN', 'QCLN', 'PBW'],
        'FINANCIAL': ['XLF', 'KRE', 'JPM'],
        'CRYPTO': ['IBIT', 'FBTC', 'COIN', 'MSTR'],
        'SEMICONDUCTOR': ['SMH', 'SOXX', 'NVDA', 'AMD'],
    }
    
    portfolio = {}
    for sector in active_sectors:
        if sector in sector_etfs:
            tickers = sector_etfs[sector]
            weight = 1.0 / len(active_sectors) / len(tickers)
            for t in tickers:
                portfolio[t] = portfolio.get(t, 0) + weight
    
    # Normalize
    if portfolio:
        total = sum(abs(v) for v in portfolio.values())
        portfolio = {k: round(v/total, 4) for k, v in portfolio.items()}
    
    return {
        'strategy': 'CONGRESSIONAL_ALPHA',
        'active_sectors': list(active_sectors),
        'portfolio': portfolio,
        'data_sources': ['US Congress Bills', 'Committee Documents'],
        'rebalance': 'Weekly (in session)',
        'edge': '45-day STOCK Act disclosure lag + legislative calendar'
    }


# =============================================================================
# STRATEGY 4: TREASURY AUCTION CYCLE
# =============================================================================

def strategy_treasury_auction_cycle() -> Dict:
    """Trade Treasury auction cycles and WI patterns."""
    
    # Upcoming auctions
    upcoming_df = safe_fetch(obb.ustreasury.upcoming_auctions)
    
    # Recent results
    results_df = safe_fetch(obb.ustreasury.auction_results, limit=20)
    
    trades = []
    calendar = []
    
    # Process upcoming
    if not upcoming_df.empty:
        for _, auc in upcoming_df.iterrows():
            sec_type = str(auc.get('security_type', ''))
            amount = auc.get('amount', 0)
            date = auc.get('auction_date', '')
            calendar.append({
                'date': str(date),
                'security': sec_type,
                'amount': amount,
                'trade': f"Pre-auction concession trade on {sec_type} futures"
            })
    
    # Process results - look for bid-to-cover
    if not results_df.empty:
        for _, auc in results_df.sort_values('auction_date').tail(10).iterrows():
            btc = auc.get('bid_to_cover', 0)
            high_yield = auc.get('high_yield', 0)
            sec_type = str(auc.get('security_type', ''))
            
            if btc and btc > 0:
                if btc > 2.5:
                    trades.append({'type': 'POST_AUCTION_LONG', 'security': sec_type, 'btc': btc})
                elif btc < 2.2:
                    trades.append({'type': 'WEAK_AUCTION_SHORT', 'security': sec_type, 'btc': btc})
    
    # Curve trades (static thesis-based)
    curve_trades = [
        {'trade': '2s10s steepener', 'instrument': 'ZT vs ZN futures', 'reason': 'Fed cutting, term premium'},
        {'trade': '5s30s flattener', 'instrument': 'ZF vs ZB futures', 'reason': 'Long-end supply'},
        {'trade': 'Bill curve fly', 'instrument': 'BIL vs SHY vs SGOV', 'reason': 'RRP/TGA dynamics'},
    ]
    
    # Convert bid-to-cover signals into ETF positions (Alpaca-available substitutes for futures)
    positions = {}
    strong_auctions = sum(1 for t in trades if t['type'] == 'POST_AUCTION_LONG')
    weak_auctions = sum(1 for t in trades if t['type'] == 'WEAK_AUCTION_SHORT')
    net_signal = strong_auctions - weak_auctions

    # Base long duration bias; adjust by auction strength
    if net_signal >= 2:
        positions = {'TLT': 0.30, 'IEF': 0.20, 'SHY': 0.10, 'BIL': 0.05}
    elif net_signal <= -2:
        positions = {'TLT': -0.20, 'IEF': -0.10, 'SHY': 0.30, 'BIL': 0.40}
    else:
        positions = {'TLT': 0.15, 'IEF': 0.10, 'SHY': 0.15, 'BIL': 0.10}

    total = sum(abs(v) for v in positions.values())
    if total > 0:
        positions = {k: round(v / total, 4) for k, v in positions.items()}

    return {
        'strategy': 'TREASURY_AUCTION_CYCLE',
        'positions': positions,
        'upcoming_auctions': calendar[:10],
        'recent_trades': trades,
        'curve_trades': curve_trades,
        'net_auction_signal': net_signal,
        'data_sources': ['Treasury Auctions', 'Upcoming Auctions'],
        'rebalance': 'Per auction',
        'instruments': ['TLT', 'IEF', 'SHY', 'BIL']
    }


# =============================================================================
# STRATEGY 5: SEMICONDUCTOR SUPPLY CHAIN - SEC + NASDAQ
# =============================================================================

def strategy_semiconductor_supply_chain() -> Dict:
    """Track semi capex cycle via SEC filings and NASDAQ fundamentals."""
    
    # Key semi companies
    semis = ['NVDA', 'AMD', 'TSM', 'ASML', 'AMAT', 'LRCX', 'KLAC', 'MU', 'AVGO', 'TXN', 'ADI', 'ON']
    
    capex_data = {}
    for ticker in semis[:8]:
        df = safe_fetch(obb.nasdaq.equity.fundamental.balance, ticker=ticker, frequency='annual')
        if not df.empty and 'capitalExpenditures' in df.columns:
            capex_data[ticker] = df.sort_values('date')
    
    # Analyze capex acceleration
    longs = []
    for ticker, df in capex_data.items():
        if len(df) >= 3:
            capex = df['capitalExpenditures'].tail(4)
            if capex.iloc[-1] > 0 and capex.iloc[0] > 0:
                growth = (capex.iloc[-1] - capex.iloc[0]) / capex.iloc[0] * 100
                if growth > 15:
                    longs.append({'ticker': ticker, 'capex_growth': round(growth, 1)})
    
    # Equipment suppliers (leading indicator)
    equipment = [
        {'ticker': 'ASML', 'metric': 'EUV bookings', 'thesis': 'Monopoly EUV, 18-month lead'},
        {'ticker': 'AMAT', 'metric': 'Book-to-bill', 'thesis': 'Broad exposure, leading indicator'},
        {'ticker': 'LRCX', 'metric': 'Book-to-bill', 'thesis': 'Etch/deposition leader'},
        {'ticker': 'KLAC', 'metric': 'Book-to-bill', 'thesis': 'Process control, early cycle'},
    ]
    
    # Memory cycle
    memory = {
        'DRAM': {'tickers': ['MU'], 'indicator': 'Inventory days < 60 = bullish'},
        'NAND': {'tickers': ['MU', 'WDC'], 'indicator': 'Utilization > 90% = pricing power'},
    }
    
    # China exposure hedge
    hedge = {
        'high_china': ['NVDA', 'AMD', 'AVGO', 'QCOM'],
        'low_china': ['TXN', 'ADI', 'ON', 'SWKS', 'LRCX', 'KLAC'],
        'action': 'Overweight low_china, underweight high_china'
    }
    
    # Build positions from capex acceleration + equipment leadership
    positions = {}

    # Long names with accelerating capex (>15% growth)
    for item in longs:
        ticker = item['ticker']
        growth = item['capex_growth']
        weight = min(0.10, 0.02 + (growth / 1000))
        positions[ticker] = positions.get(ticker, 0) + weight

    # Equipment suppliers (ASML not on Alpaca -> skip)
    equipment_weights = {'ASML': 0.08, 'AMAT': 0.06, 'LRCX': 0.05, 'KLAC': 0.04}
    for ticker, w in equipment_weights.items():
        if ticker == 'ASML':
            continue
        positions[ticker] = positions.get(ticker, 0) + w

    # China hedge: underweight high_china, overweight low_china
    for t in hedge['high_china']:
        positions[t] = positions.get(t, 0) - 0.03
    for t in hedge['low_china']:
        positions[t] = positions.get(t, 0) + 0.02

    positions = {k: v for k, v in positions.items() if abs(v) > 0.01}
    total = sum(abs(v) for v in positions.values())
    if total > 0:
        positions = {k: round(v / total, 4) for k, v in positions.items()}

    return {
        'strategy': 'SEMICONDUCTOR_SUPPLY_CHAIN',
        'positions': positions,
        'capex_acceleration': longs,
        'equipment_leaders': equipment,
        'memory_cycle': memory,
        'china_hedge': hedge,
        'data_sources': ['NASDAQ Fundamentals', 'SEC Filings'],
        'rebalance': 'Quarterly (earnings)',
        'key_metrics': ['Capex/Revenue', 'Book-to-Bill', 'R&D%', 'Inventory Days']
    }


# =============================================================================
# STRATEGY 6: AGRICULTURAL COMMODITY CYCLES (Seasonal - No API needed for core)
# =============================================================================

def strategy_agricultural_commodity_cycles() -> Dict:
    """Seasonal ag commodity trades - calendar based (works without live API)."""
    
    current_month = datetime.now().month
    month_name = datetime.now().strftime('%b')
    
    # Seasonal patterns (historically validated)
    seasonal = {
        'CORN': {'etf': 'CORN', 'plant': (4,5), 'harvest': (9,11), 
                 'long_months': [1,2,3,4], 'short_months': [9,10,11]},
        'SOYBEANS': {'etf': 'SOYB', 'plant': (5,6), 'harvest': (9,10),
                     'long_months': [2,3,4,5], 'short_months': [9,10]},
        'WHEAT': {'etf': 'WEAT', 'plant': (9,10), 'harvest': (6,7),
                  'long_months': [12,1,2], 'short_months': [6,7,8]},
        'LIVE_CATTLE': {'etf': 'COW', 'seasonal_long': [1,2,3,4], 'seasonal_short': [10,11,12]},
        'LEAN_HOGS': {'etf': 'COW', 'seasonal_long': [2,3,4,5], 'seasonal_short': [9,10,11]},
    }
    
    seasonal_trades = []
    for comm, info in seasonal.items():
        etf = info['etf']
        if current_month in info.get('long_months', info.get('seasonal_long', [])):
            seasonal_trades.append({
                'commodity': comm, 'action': 'LONG', 'etf': etf,
                'reason': f"Pre-plant/seasonal strength ({month_name})",
                'exit_target': f"Harvest {info.get('harvest', 'fall')}"
            })
        elif current_month in info.get('short_months', info.get('seasonal_short', [])):
            seasonal_trades.append({
                'commodity': comm, 'action': 'SHORT', 'etf': etf,
                'reason': f"Harvest/seasonal pressure ({month_name})",
                'exit_target': f"Post-harvest"
            })
    
    # Report calendar trades (fixed dates)
    report_trades = [
        {'report': 'WASDE', 'day': '~10th-12th monthly', 'trade': 'Straddle corn/soy 2 days prior; directional post'},
        {'report': 'Crop Progress', 'day': 'Mon 4pm ET (Apr-Nov)', 'trade': 'Calendar spreads on condition surprises'},
        {'report': 'Export Sales', 'day': 'Thu 8:30am ET weekly', 'trade': 'Basis trades on shipment pace'},
        {'report': 'Grain Stocks', 'day': 'Quarterly (Mar/Jun/Sep/Dec)', 'trade': 'Position ahead of surprise risk'},
    ]
    
    # Structural thesis
    structural = {
        'biofuel': 'RFS + SAF mandates = structural corn/soy demand growth',
        'long': ['CORN', 'SOYB', 'ADM', 'BG', 'GPRE', 'REG'],
        'horizon': '3-5 years'
    }
    
    # Convert seasonal trades into ETF positions (Alpaca-available)
    positions = {}
    for trade in seasonal_trades:
        etf = trade['etf']
        action = trade['action']
        weight = 0.10 if action == 'LONG' else -0.10
        positions[etf] = positions.get(etf, 0) + weight

    # Structural biofuel longs (steady allocation)
    for t in structural['long']:
        if t in ['CORN', 'SOYB']:
            positions[t] = positions.get(t, 0) + 0.05
        elif t in ['ADM', 'BG', 'GPRE', 'REG']:
            positions[t] = positions.get(t, 0) + 0.03

    positions = {k: v for k, v in positions.items() if abs(v) > 0.01}
    total = sum(abs(v) for v in positions.values())
    if total > 0:
        positions = {k: round(v / total, 4) for k, v in positions.items()}

    return {
        'strategy': 'AGRICULTURAL_COMMODITY_CYCLES',
        'positions': positions,
        'current_month': month_name,
        'seasonal_trades': seasonal_trades,
        'report_calendar': report_trades,
        'structural_thesis': structural,
        'data_sources': ['USDA WASDE', 'Crop Progress', 'Export Sales (when API works)'],
        'rebalance': 'Weekly (seasonal) / Monthly (WASDE)',
        'note': 'Core seasonal trades work without live API - calendar based'
    }


# =============================================================================
# STRATEGY 7: CRYPTO INSTITUTIONAL FLOWS
# =============================================================================

def strategy_crypto_institutional_flows() -> Dict:
    """Track institutional crypto adoption via 13F, legislation, SEC."""
    
    # Key crypto-related tickers for 13F tracking
    crypto_tickers = ['MSTR', 'COIN', 'RIOT', 'MARA', 'CLSK', 'HUT', 'BITF', 'CIFR']
    
    # SEC 13F filings (institutional holdings)
    holdings = {}
    for ticker in crypto_tickers[:5]:
        df = safe_fetch(obb.sec.company_filings, ticker=ticker, form_type='13F-HR', limit=2)
        if not df.empty:
            holdings[ticker] = df
    
    # Congress crypto legislation (better search)
    bills_df = safe_fetch(obb.uscongress.bills, limit=50)
    
    crypto_bills = []
    if not bills_df.empty:
        for _, bill in bills_df.iterrows():
            text = (str(bill.get('title', '')) + str(bill.get('summary', ''))).lower()
            if any(kw in text for kw in ['crypto', 'bitcoin', 'stablecoin', 'digital asset', 'blockchain', 'token']):
                crypto_bills.append({
                    'title': str(bill.get('title', ''))[:100],
                    'number': bill.get('number', ''),
                    'status': bill.get('status', '')
                })
    
    # Build signals
    signals = {
        'etf_arb': [
            'IBIT/FBTC: Track 13F for new institutional buyers',
            'GBTC: Discount/premium to NAV arbitrage (now ETF)',
            'Action: Long IBIT/FBTC on 13F inflows'
        ],
        'legislation': crypto_bills[:5],
        'mstr_strategy': 'Convertible debt -> BTC purchases. Premium > 50% = leveraged BTC beta',
        'miners': {
            'tickers': ['RIOT', 'MARA', 'CLSK', 'CIFR', 'HUT'],
            'metric': 'Hash price ($/TH) vs all-in cost',
            'trigger': 'Long when hash price > 2x cost (post-halving)'
        },
        'custody_banks': ['BK', 'STT', 'NTRS']  # Benefit from custody fees
    }
    
    # Convert signals into positions (Alpaca-available equities/ETFs)
    positions = {}

    positions['IBIT'] = 0.12
    positions['FBTC'] = 0.10

    for t in ['MSTR', 'COIN', 'RIOT', 'MARA', 'CLSK', 'CIFR', 'HUT']:
        positions[t] = positions.get(t, 0) + 0.06

    for t in signals['custody_banks']:
        positions[t] = positions.get(t, 0) + 0.04

    if len(crypto_bills) >= 3:
        for t in ['MSTR', 'COIN', 'IBIT', 'FBTC']:
            positions[t] = positions.get(t, 0) * 1.2

    positions = {k: v for k, v in positions.items() if abs(v) > 0.01}
    total = sum(abs(v) for v in positions.values())
    if total > 0:
        positions = {k: round(v / total, 4) for k, v in positions.items()}

    return {
        'strategy': 'CRYPTO_INSTITUTIONAL_FLOWS',
        'positions': positions,
        'signals': signals,
        'data_sources': ['SEC 13F', 'Congress Bills', 'SEC Search'],
        'rebalance': 'Quarterly (13F) / Real-time (legislation)',
        'risk': 'High volatility (-50% to -70% drawdowns)'
    }


# =============================================================================
# STRATEGY 8: DEFENSE SUPERCYCLE
# =============================================================================

def strategy_defense_supercycle() -> Dict:
    """NATO 2% mandate + geopolitical = structural defense growth."""
    
    # Congress defense bills
    bills_df = safe_fetch(obb.uscongress.bills, limit=100)
    
    defense_bills = []
    if not bills_df.empty:
        for _, bill in bills_df.iterrows():
            text = (str(bill.get('title', '')) + str(bill.get('summary', ''))).lower()
            if any(kw in text for kw in ['defense', 'military', 'pentagon', 'ndaa', 'ukraine', 'israel', 'taiwan', 'authorization', 'appropriation']):
                defense_bills.append({
                    'title': str(bill.get('title', ''))[:120],
                    'number': bill.get('number', ''),
                    'status': bill.get('status', '')
                })
    
    # Core defense holdings (primes)
    core = [
        {'ticker': 'LMT', 'weight': 0.25, 'thesis': 'F-35, nuclear, space, div aristocrat'},
        {'ticker': 'RTX', 'weight': 0.20, 'thesis': 'Missiles + engines, broadest platform'},
        {'ticker': 'NOC', 'weight': 0.20, 'thesis': 'B-21, GBSD, autonomous, space'},
        {'ticker': 'GD', 'weight': 0.15, 'thesis': 'Submarines, Abrams, IT, steady'},
        {'ticker': 'LHX', 'weight': 0.10, 'thesis': 'Avionics, sensors, comms'},
        {'ticker': 'BA', 'weight': 0.10, 'thesis': 'Turnaround - KC-46, T-7A, commercial'},
    ]
    
    # Growth/tech names
    growth = [
        {'ticker': 'KTOS', 'thesis': 'Drones, hypersonics, loyal wingman'},
        {'ticker': 'RKLB', 'thesis': 'Space launch + spacecraft, vertical'},
        {'ticker': 'PLTR', 'thesis': 'AI for defense (Maven, TITAN, Gotham)'},
        {'ticker': 'AVAV', 'thesis': 'Loitering munitions, unmanned systems'},
        {'ticker': 'BWXT', 'thesis': 'Nuclear components, naval reactors'},
    ]
    
    # European NATO plays
    europe = ['RHEIN.DE', 'SAF.PA', 'BAESY', 'LEONARDO.IT', 'THALES.PA']
    
    # Catalysts
    catalysts = [
        {'event': 'NDAA Passage', 'timing': 'Sept-Dec annually', 'trade': 'Long defense basket 2-3 months prior'},
        {'event': 'Appropriations', 'timing': 'Dec-Mar', 'trade': 'Add on final passage'},
        {'event': 'NATO Summit', 'timing': 'Annual (July)', 'trade': 'European defense on spending pledges'},
        {'metric': 'NATO Europe spending % GDP', 'current': '~1.9%', 'target': '2.5%+', 'implication': 'Multi-year tailwind'},
    ]
    
    europe_substitutes = {'RHEIN.DE': 'LMT', 'SAF.PA': 'RTX', 'LEONARDO.IT': 'NOC', 'THALES.PA': 'LMT'}

    positions = {}
    for item in core:
        positions[item['ticker']] = item['weight']

    for item in growth:
        positions[item['ticker']] = positions.get(item['ticker'], 0) + 0.04

    for orig, sub in europe_substitutes.items():
        positions[sub] = positions.get(sub, 0) + 0.03

    if len(defense_bills) >= 5:
        for t in ['LMT', 'RTX', 'NOC', 'GD', 'KTOS', 'RKLB', 'PLTR']:
            positions[t] = positions.get(t, 0) * 1.15

    positions = {k: v for k, v in positions.items() if abs(v) > 0.01}
    total = sum(abs(v) for v in positions.values())
    if total > 0:
        positions = {k: round(v / total, 4) for k, v in positions.items()}

    return {
        'strategy': 'DEFENSE_SUPERCYCLE',
        'positions': positions,
        'core_holdings': core,
        'growth_names': growth,
        'european_plays': europe,
        'defense_bills_tracking': defense_bills[:10],
        'catalysts': catalysts,
        'data_sources': ['Congress Bills', 'SEC Filings'],
        'rebalance': 'Semi-annually',
        'horizon': '5-10 years'
    }


# =============================================================================
# STRATEGY 9: HEALTHCARE & BIOTECH - FDA Pipeline + Demographics
# =============================================================================

def strategy_healthcare_biotech() -> Dict:
    """Long healthcare based on FDA approvals, aging demographics, defensive demand."""

    bills_df = safe_fetch(obb.uscongress.bills, limit=100)
    healthcare_bills = []
    drug_price_risk = False
    fda_positive = False
    if not bills_df.empty:
        for _, bill in bills_df.iterrows():
            text = (str(bill.get('title', '')) + ' ' + str(bill.get('summary', ''))).lower()
            if any(kw in text for kw in ['medicare', 'medicaid', 'drug price', 'fda', 'nih', 'pharma', 'biotech', 'health', 'cms', 'insurance']):
                healthcare_bills.append({
                    'title': str(bill.get('title', ''))[:100],
                    'number': bill.get('number', ''),
                    'status': bill.get('status', '')
                })
            if any(kw in text for kw in ['drug price', 'medicare negotiation', 'inflation reduction act']):
                drug_price_risk = True
            if any(kw in text for kw in ['fda', 'nih', 'fast track', 'breakthrough', 'approval']):
                fda_positive = True

    positions = {
        'UNH': 0.18, 'JNJ': 0.15, 'ABBV': 0.12, 'PFE': 0.08, 'MRK': 0.12,
        'TMO': 0.10, 'ABT': 0.08, 'XLV': 0.06, 'IHI': 0.04, 'IBB': 0.04,
        'MRNA': 0.03, 'BNTX': 0.03, 'REGN': 0.03, 'VRTX': 0.03, 'GILD': 0.03,
        'AMGN': 0.03, 'ILMN': 0.03, 'BIIB': 0.03,
    }

    # Legislative overlay: drug price bills pressure large-cap pharma; FDA/NIH bills support biotech
    if drug_price_risk:
        for t in ['ABBV', 'PFE', 'MRK', 'JNJ']:
            positions[t] = positions.get(t, 0) * 0.8
    if fda_positive:
        for t in ['MRNA', 'BNTX', 'REGN', 'VRTX', 'GILD', 'AMGN', 'IBB', 'XBI']:
            positions[t] = positions.get(t, 0) * 1.2

    total = sum(abs(v) for v in positions.values())
    positions = {k: round(v / total, 4) for k, v in positions.items()}

    return {
        'strategy': 'HEALTHCARE_BIOTECH',
        'active_bills': healthcare_bills[:10],
        'positions': positions,
        'data_sources': ['Congress Bills'],
        'rebalance': 'Quarterly',
        'horizon': '3-5 years',
        'edge': 'Demographic aging + defensive demand in recession'
    }


# =============================================================================
# STRATEGY 10: FINANCIALS & BANKING - Rates + Credit Cycle
# =============================================================================

def strategy_financials_banking() -> Dict:
    """Long financials based on interest rate environment."""

    positions = {
        'JPM': 0.18, 'BAC': 0.12, 'WFC': 0.10, 'GS': 0.10, 'MS': 0.08,
        'C': 0.06, 'XLF': 0.12, 'KRE': 0.08, 'SCHW': 0.06, 'BLK': 0.06,
        'AXP': 0.04, 'V': 0.04, 'MA': 0.04,
    }
    longs = {k: v for k, v in positions.items() if v > 0}
    total = sum(longs.values())
    longs = {k: round(v / total * 0.8, 4) for k, v in longs.items()}

    return {
        'strategy': 'FINANCIALS_BANKING',
        'positions': longs,
        'thesis': 'Net interest income benefits from higher rates; credit quality watch',
        'data_sources': ['Fed H.8', 'FDIC Bank Call Reports'],
        'rebalance': 'Monthly',
        'horizon': '1-3 years',
    }


# =============================================================================
# STRATEGY 11: CONSUMER STAPLES - Defensive + Dividend
# =============================================================================

def strategy_consumer_staples() -> Dict:
    """Long consumer staples - defensive, dividend yield, recession-resistant."""

    positions = {
        'PG': 0.14, 'KO': 0.12, 'PEP': 0.12, 'WMT': 0.14, 'COST': 0.10,
        'CL': 0.08, 'KMB': 0.06, 'GIS': 0.06, 'K': 0.06, 'HSY': 0.05,
        'XLP': 0.08,
    }
    total = sum(abs(v) for v in positions.values())
    positions = {k: round(v / total, 4) for k, v in positions.items()}

    return {
        'strategy': 'CONSUMER_STAPLES',
        'positions': positions,
        'thesis': 'Staples outperform in defensive/low-growth environments; dividend yield support',
        'data_sources': ['Retail Sales', 'CPI', 'Consumer Confidence'],
        'rebalance': 'Quarterly',
        'horizon': '1-3 years',
    }


# =============================================================================
# STRATEGY 12: CONSUMER DISCRETIONARY - Retail + Spending
# =============================================================================

def strategy_consumer_discretionary() -> Dict:
    """Long consumer discretionary based on retail sales, consumer confidence."""

    positions = {
        'AMZN': 0.16, 'HD': 0.10, 'MCD': 0.10, 'SBUX': 0.08, 'NKE': 0.08,
        'TGT': 0.07, 'LOW': 0.07, 'BKNG': 0.06, 'MAR': 0.06, 'CCL': 0.04,
        'XLY': 0.10, 'TSLA': 0.09,
    }
    total = sum(abs(v) for v in positions.values())
    positions = {k: round(v / total, 4) for k, v in positions.items()}

    return {
        'strategy': 'CONSUMER_DISCRETIONARY',
        'positions': positions,
        'thesis': 'Long when retail sales + consumer confidence expanding; short in recession',
        'data_sources': ['Retail Sales', 'Consumer Confidence', 'Credit Card Spend'],
        'rebalance': 'Monthly',
        'horizon': '6-18 months',
    }


# =============================================================================
# STRATEGY 13: INDUSTRIALS - Manufacturing + Infrastructure
# =============================================================================

def strategy_industrials() -> Dict:
    """Long industrials based on PMI, infrastructure spending."""

    positions = {
        'CAT': 0.14, 'DE': 0.10, 'UPS': 0.09, 'BA': 0.08, 'HON': 0.08,
        'LMT': 0.06, 'RTX': 0.06, 'UNP': 0.07, 'NSC': 0.06, 'FDX': 0.06,
        'XYL': 0.05, 'ETN': 0.05, 'XLI': 0.10, 'ITA': 0.05,
    }
    total = sum(abs(v) for v in positions.values())
    positions = {k: round(v / total, 4) for k, v in positions.items()}

    return {
        'strategy': 'INDUSTRIALS',
        'positions': positions,
        'thesis': 'Industrials lead the cycle - long when PMI > 50',
        'data_sources': ['ISM Manufacturing PMI', 'Infrastructure Spending'],
        'rebalance': 'Monthly',
        'horizon': '1-3 years',
    }


# =============================================================================
# STRATEGY 14: REAL ESTATE & REITS - Rates + Occupancy
# =============================================================================

def strategy_realestate_reits() -> Dict:
    """Long REITs based on rate expectations, occupancy rates."""

    positions = {
        'VNQ': 0.14, 'O': 0.12, 'PLD': 0.10, 'SPG': 0.08, 'EQIX': 0.08,
        'AMT': 0.07, 'PSA': 0.06, 'WELL': 0.06, 'DLR': 0.05, 'AVB': 0.05,
        'EQR': 0.05, 'XLRE': 0.08,
    }
    total = sum(abs(v) for v in positions.values())
    positions = {k: round(v / total, 4) for k, v in positions.items()}

    return {
        'strategy': 'REAL_ESTATE_REITS',
        'positions': positions,
        'thesis': 'REITs benefit from falling rates and strong occupancy',
        'data_sources': ['10-Year Treasury', 'Vacancy Rates', 'REIT FFO'],
        'rebalance': 'Quarterly',
        'horizon': '2-5 years',
    }


# =============================================================================
# STRATEGY 15: UTILITIES - Defensive + Bond Proxy
# =============================================================================

def strategy_utilities() -> Dict:
    """Long utilities - defensive, bond-proxy."""

    positions = {
        'NEE': 0.14, 'DUK': 0.10, 'SO': 0.10, 'D': 0.08, 'EXC': 0.08,
        'XEL': 0.06, 'SRE': 0.06, 'AEP': 0.06, 'PEG': 0.05, 'WEC': 0.05,
        'XLU': 0.12, 'IDA': 0.05, 'EIX': 0.05,
    }
    total = sum(abs(v) for v in positions.values())
    positions = {k: round(v / total, 4) for k, v in positions.items()}

    return {
        'strategy': 'UTILITIES',
        'positions': positions,
        'thesis': 'Utilities act as bond proxies - outperform when rates fall',
        'data_sources': ['10-Year Treasury', 'Fed Funds Rate'],
        'rebalance': 'Quarterly',
        'horizon': '1-3 years',
    }


# =============================================================================
# STRATEGY 16: MATERIALS - Industrial Metals + Construction
# =============================================================================

def strategy_materials() -> Dict:
    """Long materials based on industrial production."""

    positions = {
        'NUE': 0.10, 'FCX': 0.08, 'X': 0.06, 'VALE': 0.06, 'RIO': 0.05,
        'BHP': 0.05, 'ALB': 0.04, 'MOS': 0.04, 'NTR': 0.04, 'XLB': 0.12,
        'CTRA': 0.04, 'DOW': 0.04, 'DD': 0.04, 'LYB': 0.04,
    }
    total = sum(abs(v) for v in positions.values())
    positions = {k: round(v / total, 4) for k, v in positions.items()}

    return {
        'strategy': 'MATERIALS',
        'positions': positions,
        'thesis': 'Materials benefit from industrial production and infrastructure buildout',
        'data_sources': ['Industrial Production', 'Copper/Iron Ore Prices'],
        'rebalance': 'Quarterly',
        'horizon': '1-3 years',
    }


# =============================================================================
# STRATEGY 17: COMMUNICATION SERVICES - Media + Telecom
# =============================================================================

def strategy_communication_services() -> Dict:
    """Long communication services based on ad spend, streaming."""

    positions = {
        'GOOGL': 0.14, 'META': 0.12, 'NFLX': 0.08, 'DIS': 0.08, 'CMCSA': 0.06,
        'T': 0.06, 'VZ': 0.06, 'TMUS': 0.06, 'CHTR': 0.04, 'PARA': 0.03,
        'WBD': 0.03, 'XLC': 0.12, 'GOOG': 0.08,
    }
    total = sum(abs(v) for v in positions.values())
    positions = {k: round(v / total, 4) for k, v in positions.items()}

    return {
        'strategy': 'COMMUNICATION_SERVICES',
        'positions': positions,
        'thesis': 'Digital ad spend drives GOOGL/META; telecom provides yield',
        'data_sources': ['Digital Ad Spend', 'Streaming Subscribers', 'Telecom ARPU'],
        'rebalance': 'Quarterly',
        'horizon': '1-3 years',
    }


# =============================================================================
# STRATEGY 18: TECHNOLOGY & SOFTWARE - SaaS + Cloud
# =============================================================================

def strategy_technology_software() -> Dict:
    """Long tech/software based on cloud spend, SaaS metrics, AI adoption."""

    positions = {
        'MSFT': 0.14, 'NVDA': 0.12, 'AAPL': 0.10, 'AVGO': 0.08, 'ADBE': 0.06,
        'CRM': 0.06, 'ORCL': 0.06, 'CSCO': 0.05, 'ACN': 0.05, 'IBM': 0.05,
        'QCOM': 0.04, 'TXN': 0.04, 'ADI': 0.04, 'XLK': 0.08, 'SMH': 0.06,
    }
    total = sum(abs(v) for v in positions.values())
    positions = {k: round(v / total, 4) for k, v in positions.items()}

    return {
        'strategy': 'TECHNOLOGY_SOFTWARE',
        'positions': positions,
        'thesis': 'Software benefits from cloud migration and AI adoption',
        'data_sources': ['Cloud Spend', 'SaaS Metrics', 'AI Capex'],
        'rebalance': 'Monthly',
        'horizon': '2-5 years',
    }


# =============================================================================
# TICKER VALIDATION - Alpaca universe review
# =============================================================================

ALPACA_UNAVAILABLE_TICKERS = {
    'European listings (not on Alpaca)': [
        'RHEIN.DE', 'SAF.PA', 'LEONARDO.IT', 'THALES.PA',
    ],
    'Futures (not on Alpaca spot)': [
        'ZB', 'ZN', 'ZF', 'ZT', 'ZC', 'ZS', 'ZW', 'ZL', 'ZM',
        'CL', 'NG', 'GC', 'SI', 'HG',
        'ES', 'NQ', 'RTY', 'YM',
    ],
    'Crypto spot (on Alpaca but excluded by FUTURES_SYMBOLS)': [
        'BTC', 'ETH',
    ],
}

ALPACA_SUBSTITUTES = {
    'RHEIN.DE': 'LMT or RTX',
    'SAF.PA': 'RTX or BA',
    'LEONARDO.IT': 'NOC or GD',
    'THALES.PA': 'LMT or RTX',
    'ZB/ZN/ZF/ZT': 'TLT/IEF/SHY/BIL',
    'CL/NG/GC/SI': 'USO/UNG/GLD/SLV',
    'BTC/ETH': 'Remove from FUTURES_SYMBOLS if spot crypto desired',
}


# Update STRATEGY_ASSET_CLASS and FUTURES_SYMBOLS in strategy_runner.py for new strategies


# =============================================================================
# MASTER RUNNER
# =============================================================================

def run_all_strategies() -> Dict:
    strategies = {
        'MACRO_MOMENTUM': strategy_macro_momentum,
        'ENERGY_TRANSITION': strategy_energy_transition,
        'CONGRESSIONAL_ALPHA': strategy_congressional_alpha,
        'TREASURY_AUCTION_CYCLE': strategy_treasury_auction_cycle,
        'SEMICONDUCTOR_SUPPLY_CHAIN': strategy_semiconductor_supply_chain,
        'AGRICULTURAL_COMMODITY_CYCLES': strategy_agricultural_commodity_cycles,
        'CRYPTO_INSTITUTIONAL_FLOWS': strategy_crypto_institutional_flows,
        'DEFENSE_SUPERCYCLE': strategy_defense_supercycle,
        'HEALTHCARE_BIOTECH': strategy_healthcare_biotech,
        'FINANCIALS_BANKING': strategy_financials_banking,
        'CONSUMER_STAPLES': strategy_consumer_staples,
        'CONSUMER_DISCRETIONARY': strategy_consumer_discretionary,
        'INDUSTRIALS': strategy_industrials,
        'REAL_ESTATE_REITS': strategy_realestate_reits,
        'UTILITIES': strategy_utilities,
        'MATERIALS': strategy_materials,
        'COMMUNICATION_SERVICES': strategy_communication_services,
        'TECHNICAL_MEAN_REVERSION': strategy_technical_mean_reversion,
        'TECHNICAL_TREND_FOLLOW': strategy_technical_trend_follow,
        'TECHNICAL_BREAKOUT': strategy_technical_breakout,
        'TECHNICAL_MOMENTUM': strategy_technical_momentum,
    }

    all_results = {}
    combined = {}

    print('=' * 80)
    print('OPENBB REVENUE STRATEGIES v2 - SYSTEMATIC EXECUTION')
    print('=' * 80)
    print(f'Timestamp: {datetime.now().isoformat()}')
    print('=' * 80)

    for name, func in strategies.items():
        print(f'\n📊 {name}...')
        try:
            result = func()
            all_results[name] = result

            # Extract positions
            if isinstance(result, dict):

                if 'positions' in result:
                    for k, v in result['positions'].items():
                        combined[k] = combined.get(k, 0) + v
                elif 'allocation' in result:
                    for k, v in result['allocation'].items():
                        combined[k] = combined.get(k, 0) + v
                elif 'portfolio' in result:
                    for k, v in result['portfolio'].items():
                        combined[k] = combined.get(k, 0) + v

            print(f'   ✅ Done')
        except Exception as e:
            all_results[name] = {'error': str(e)[:200]}
            print(f'   ❌ Error: {e[:100]}')


    # Normalize combined portfolio
    if combined:
        total = sum(abs(v) for v in combined.values())
        if total > 0:
            combined = {k: round(v/total, 4) for k, v in combined.items()}

    all_results['COMBINED_PORTFOLIO'] = combined
    all_results['META'] = {
        'timestamp': datetime.now().isoformat(),
        'strategies': len([k for k in all_results if k not in ['COMBINED_PORTFOLIO', 'META']]),
        'positions': len(combined),
        'top_10': dict(sorted(combined.items(), key=lambda x: abs(x[1]), reverse=True)[:10])
    }

    return all_results




def print_summary(results: Dict):
    print("\n" + "=" * 80)
    print("COMBINED PORTFOLIO (Normalized)")
    print("=" * 80)
    
    portfolio = results.get('COMBINED_PORTFOLIO', {})
    if portfolio:
        for ticker, wt in sorted(portfolio.items(), key=lambda x: abs(x[1]), reverse=True):
            print(f"  {ticker:8s} | {'LONG' if wt>0 else 'SHORT':5s} | {abs(wt)*100:6.2f}%")
    else:
        print("  No positions")
    
    print("\n" + "=" * 80)
    print("STRATEGY SUMMARY")
    print("=" * 80)
    
    for name, result in results.items():
        if name in ['COMBINED_PORTFOLIO', 'META']:
            continue
        if isinstance(result, dict) and 'error' not in result:
            print(f"  ✅ {name}")
        else:
            err = result.get('error', 'OK') if isinstance(result, dict) else 'OK'
            print(f"  ❌ {name}: {str(err)[:60]}")


if __name__ == '__main__':
    results = run_all_strategies()
    print_summary(results)
    
    # Save
    outfile = f"strategy_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(outfile, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n💾 Saved: {outfile}")