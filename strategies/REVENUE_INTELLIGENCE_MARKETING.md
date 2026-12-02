# Revenue Intelligence — Systematic Strategy Execution Platform

**A data-driven investment intelligence system that converts macro, sector, and policy signals into executable portfolio allocations via Alpaca paper trading.**

---

## 1. Executive Summary

Revenue Intelligence is an automated, multi-strategy investment platform built on OpenBB financial data and Alpaca execution infrastructure. It runs 18 systematic strategies across macro, sector, industry, and policy themes, combines their signals into a single target portfolio, and routes actionable orders to Alpaca — all within a risk-managed framework.

The system is designed to:
- **Generate alpha** from diversicated, uncorrelated strategy themes (macro momentum, defense supercycle, AI/tech, healthcare policy, rates, commodities, and more)
- **Execute systematically** — no discretionary overrides; every trade stems from a quantified signal
- **Manage risk** — position caps, gross/net exposure limits, turnover controls, and minimum trade filters
- **Operate hands-off** — daily/weekly/monthly rebalance cadence with full audit logging

---

## 2. Platform Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    DATA LAYER (OpenBB)                      │
│  IMF WEO · JODI · US Congress · SEC · Treasury · NASDAQ   │
│  USDA WASDE · Retail Sales · CPI · Cloud/SaaS metrics      │
└────────────────┬────────────────────────────────────────────┘
                 ▼
┌─────────────────────────────────────────────────────────────┐
│              STRATEGY LAYER (18 strategies)                 │
│  Macro · Energy · Congress · Treasury · Semi · Ag · Crypto · │
│  Defense · Healthcare · Financials · Staples · Discr · Ind   │
│  REITs · Utilities · Materials · Comm Services · Tech        │
└────────────────┬────────────────────────────────────────────┘
                 ▼
┌─────────────────────────────────────────────────────────────┐
│              COMBINATION & RISK LAYER                       │
│  Weighted aggregation · Gross cap 150% · Position cap 15%   │
│  Turnover cap 100% · Min trade $50 · Futures filter         │
└────────────────┬────────────────────────────────────────────┘
                 ▼
┌─────────────────────────────────────────────────────────────┐
│              EXECUTION LAYER (Alpaca)                       │
│  Market/Limit orders · Paper trading · Live trading ·       │
│  Dry-run simulation · Full order logging                    │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. Strategy Universe — 18 Strategies Across 11 Sectors

Each strategy votes with a target weight per ticker. Positive = long, negative = short.

| # | Strategy | Sector / Theme | Signal Edge | Rebalance |
|---|----------|----------------|-------------|-----------|
| 1 | MACRO_MOMENTUM | Macro | IMF GDP growth forecasts & revisions → Risk-On / Risk-Off / Neutral regimes | Monthly |
| 2 | ENERGY_TRANSITION | Energy | Structural Cu/Li/U long vs fossil-fuel short via JODI supply data | Quarterly |
| 3 | CONGRESSIONAL_ALPHA | Policy | US Congress bills & committee documents → sector ETF rotation | Weekly (in session) |
| 4 | TREASURY_AUCTION_CYCLE | Rates | Treasury auction bid-to-cover → curve steepener/flattener trades | Per auction |
| 5 | SEMICONDUCTOR_SUPPLY_CHAIN | Semi | SEC capex data, book-to-bill, China exposure hedge | Quarterly |
| 6 | AGRICULTURAL_COMMODITY_CYCLES | Commodities | USDA WASDE seasonal planting/harvest calendar | Weekly / Monthly |
| 7 | CRYPTO_INSTITUTIONAL_FLOWS | Crypto | SEC 13F filings, crypto legislation, miner hash-price trigger | Quarterly |
| 8 | DEFENSE_SUPERCYCLE | Defense | NATO 2% spending mandate, NDAA appropriations, European re-armament | Semi-annual |
| 9 | HEALTHCARE_BIOTECH | Healthcare | FDA pipeline, drug-price legislation overlay, demographics | Quarterly |
| 10 | FINANCIALS_BANKING | Financials | Net interest income vs rate environment, credit quality | Monthly |
| 11 | CONSUMER_STAPLES | Staples | Defensive demand, dividend yield, recession resistance | Quarterly |
| 12 | CONSUMER_DISCRETIONARY | Discretionary | Retail sales, consumer confidence, credit card spend | Monthly |
| 13 | INDUSTRIALS | Industrials | ISM PMI > 50, infrastructure capex cycle | Monthly |
| 14 | REAL_ESTATE_REITS | Real Estate | Falling rates → lower cap rates, occupancy-driven REIT selection | Quarterly |
| 15 | UTILITIES | Utilities | Bond-proxy behavior; outperform when rates fall | Quarterly |
| 16 | MATERIALS | Materials | Copper/steel prices, industrial production, construction permits | Quarterly |
| 17 | COMMUNICATION_SERVICES | Comm Services | Digital ad spend, streaming subscribers, telecom ARPU | Quarterly |
| 18 | TECHNOLOGY_SOFTWARE | Technology | Cloud migration, AI capex, SaaS NRR, GPU demand | Monthly |

### Signal example — Macro Momentum
| Regime | Allocation |
|--------|------------|
| RISK_ON | SPY 45%, QQQ 20%, IWM 10%, EFA 10%, DBC 10%, GLD 5% |
| RISK_OFF | TLT 40%, IEF 20%, GLD 20%, SHY 15%, BIL 5% |
| NEUTRAL | SPY 30%, TLT 25%, GLD 20%, DBC 15%, SHY 10% |

---

## 4. From Signal to Order — Execution Pipeline

### Step 1 — Strategy votes
Each of the 18 strategies returns a `{ticker: weight}` dictionary (e.g., `{'NVDA': 0.12, 'MSFT': 0.14}`).

### Step 2 — Combination
`build_combined_portfolio()` adds each strategy's votes, scaled by strategy weight (default 1.0). Futures symbols unavailable on Alpaca are dropped automatically.

### Step 3 — Risk filtering
| Limit | Default | Purpose |
|-------|---------|---------|
| Max gross exposure | 150% | Cap total long + short |
| Max position weight | 15% | Single-ticker concentration |
| Max turnover | 100% | Limit churn per rebalance |
| Min trade value | $50 | Ignore sub-economic trades |
| Futures filter | — | Remove non-Alpaca symbols |

### Step 4 — Alpaca order generation
For each ticker where target ≠ current holding:
- **Side**: BUY if underweight, SELL if overweight
- **Quantity**: `abs(target_value − current_value) ÷ mid_price`
- **Type**: Market (default) or Limit (5 bps offset)
- **TIF**: Day order

### Step 5 — Dry-run vs live
| Mode | Behavior |
|------|----------|
| Dry run (default) | Orders computed and logged; nothing submitted to Alpaca |
| Live / Paper | Orders submitted via Alpaca SDK or CLI backend |

---

## 5. Competitive Edge

### Diversification without diworsification
18 strategies span macro, policy, rates, sectors, and themes — low correlation between inputs means the combined portfolio is more stable than any single theme.

### Policy-alpha capture
Congressional bill tracking (STOCK Act 45-day disclosure lag), defense appropriations cycles, and FDA/NIH legislative overlays capture information before it is fully priced.

### Systematic execution
Removes emotional bias. Every trade traces to a quantifiable signal with full audit logging (`execution_log_*.json`, `strategy_results_*.json`).

### Institutional-grade plumbing
OpenBB for institutional data, Alpaca for brokerage execution, Python-based risk engine with position caps and exposure limits.

---

## 6. Alpaca Universe Compatibility

Alpaca supports US equities, ETFs, and spot crypto. The following referenced instruments are **not** directly tradable on Alpaca and require substitution before live deployment:

| Unavailable | Substitute |
|-------------|------------|
| RHEIN.DE (German defense) | LMT or RTX |
| SAF.PA (French aerospace) | RTX or BA |
| LEONARDO.IT (Italian defense) | NOC or GD |
| THALES.PA (French defense) | LMT or RTX |
| ZB/ZN/ZF/ZT (Treasury futures) | TLT / IEF / SHY / BIL |
| CL/NG/GC/SI (Commodity futures) | USO / UNG / GLD / SLV |
| ES/NQ/RTY/YM (Equity index futures) | SPY / QQQ / IWM / DIA |

BTC and ETH were removed from the futures exclusion list — Alpaca offers spot crypto trading for these.

Full review tables: `ALPACA_UNAVAILABLE_TICKERS` and `ALPACA_SUBSTITUTES` in `revenue_strategies_v2.py`.

---

## 7. Files & Locations

All revenue strategy modules, research logs, and documentation reside in:

```
/revenue/strategies/
├── cli.py                              # Command-line entry point
├── strategy_runner.py                  # Portfolio combination + risk + Alpaca execution
├── alpaca_client.py                    # Alpaca SDK / CLI execution client
├── alpaca_cli.py                       # Alpaca CLI bridge backend
├── revenue_strategies.py               # Legacy strategy module (v1)
├── revenue_strategies_v2.py            # 18-strategy master module (v2)
├── logs/                               # Execution logs & results JSON
│   ├── execution_log_*.json
│   └── strategy_results_*.json
└── SIGNALS_TO_ALPACA.md                # Technical signal-to-order reference
```

---

## 8. Disclaimer

This document is for informational purposes only and does not constitute investment advice, an offer to sell, or a solicitation of an offer to buy any security. All strategies involve risk, including potential loss of principal. Past performance (including backtested or paper-traded results) does not guarantee future results. Alpaca paper trading is simulated; live trading involves real capital and real risk. Users should consult a qualified financial advisor before making investment decisions.

---

## 9. Contact

For partnership, licensing, or deployment inquiries regarding the Revenue Intelligence platform, contact the strategy program administrator.
