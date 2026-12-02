# Signals to Alpaca — How Revenue Strategies Drive Orders

This document explains, for a non-technical reader, what "signals" are, how the strategies produce them, and exactly what gets sent to Alpaca (and why) when the strategies are run.

---

## 1. What a "signal" is

A signal is a **target portfolio weight** for a single ticker — for example, `SPY: 0.10` means "10% of the portfolio should be invested in SPY."

- **Positive weight** → LONG: buy and hold the asset.
- **Negative weight** → SHORT: sell the asset short (bet on price falling).
- **Weight of 0** → no exposure; if you currently hold it, sell out.

Signals are **targets, not commands**. The runner compares each target against what you already own and sends Alpaca only the trades needed to close the gap.

---

## 2. Where signals come from

When you run the strategies (`strategy_runner.py`), the following happens:

### Step A — Each strategy votes
Eighteen strategies run independently (see `revenue_strategies_v2.py`). Each one reads market data and returns a `positions` dictionary — `{ticker: weight}`.

| Sector/Industry | Strategy | Signal sources |
|-----------------|----------|----------------|
| Macro | MACRO_MOMENTUM | IMF GDP forecasts & revisions |
| Energy | ENERGY_TRANSITION | JODI oil/gas, transition metals |
| Policy | CONGRESSIONAL_ALPHA | US Congress bills & committee docs |
| Rates | TREASURY_AUCTION_CYCLE | Treasury auction bid-to-cover |
| Tech | SEMICONDUCTOR_SUPPLY_CHAIN | SEC filings, NASDAQ fundamentals |
| Commodities | AGRICULTURAL_COMMODITY_CYCLES | USDA WASDE, seasonal calendar |
| Crypto | CRYPTO_INSTITUTIONAL_FLOWS | SEC 13F, legislation |
| Defense | DEFENSE_SUPERCYCLE | NATO spending, NDAA bills |
| Healthcare | HEALTHCARE_BIOTECH | FDA pipeline, demographics, bills |
| Financials | FINANCIALS_BANKING | Rates, credit cycle, bank data |
| Staples | CONSUMER_STAPLES | Retail sales, CPI, dividend yield |
| Discretionary | CONSUMER_DISCRETIONARY | Consumer confidence, retail spend |
| Industrials | INDUSTRIALS | PMI, infrastructure spending |
| Real Estate | REAL_ESTATE_REITS | Rates, occupancy, REIT FFO |
| Utilities | UTILITIES | Treasury rates, defensive demand |
| Materials | MATERIALS | Industrial production, metals prices |
| Communication | COMMUNICATION_SERVICES | Ad spend, streaming, telecom |
| Technology | TECHNOLOGY_SOFTWARE | Cloud spend, SaaS metrics, AI capex |

Example from the Macro Momentum strategy:

| Regime | Signal (allocation) |
|--------|---------------------|
| RISK_ON | SPY 45%, QQQ 20%, IWM 10%, EFA 10%, DBC 10%, GLD 5% |
| RISK_OFF | TLT 40%, IEF 20%, GLD 20%, SHY 15%, BIL 5% |
| NEUTRAL | SPY 30%, TLT 25%, GLD 20%, DBC 15%, SHY 10% |

### Step B — Signals are combined
`build_combined_portfolio()` (`strategy_runner.py:274`) adds up every strategy's votes, scaled by each strategy's weight (default 1.0 each). If two strategies both like SPY, its combined weight goes up. Futures symbols not on Alpaca are skipped.

### Step C — Risk limits are applied
Before anything goes to Alpaca, the combined signals are filtered:

| Limit | Default | What it does |
|-------|---------|--------------|
| Max gross exposure | 150% | Caps total long + short exposure |
| Max position weight | 15% | No single ticker can exceed 15% of portfolio |
| Max turnover | 100% | Limits how much can change in one run |
| Min trade value | $50 | Ignores trades smaller than $50 |
| Futures filter | — | Removes symbols Alpaca can't trade (e.g. ZB, CL, ES futures) |

If the combined signal exceeds a limit, it is scaled down or individual positions are capped.

---

## 3. Tickers NOT available on Alpaca

The following tickers referenced in strategies are **not** on Alpaca's tradable universe (US equities, ETFs, spot crypto only). They are either filtered out automatically or must be substituted before live execution:

| Unavailable ticker | Reason | Alpaca substitute |
|--------------------|--------|-------------------|
| RHEIN.DE | German listing | LMT or RTX |
| SAF.PA | French listing | RTX or BA |
| LEONARDO.IT | Italian listing | NOC or GD |
| THALES.PA | French listing | LMT or RTX |
| ZB, ZN, ZF, ZT | Treasury futures | TLT, IEF, SHY, BIL |
| CL, NG, GC, SI | Commodity futures | USO, UNG, GLD, SLV |
| ES, NQ, RTY, YM | Equity index futures | SPY, QQQ, IWM, DIA |

BTC and ETH were removed from the futures exclusion list — Alpaca does offer spot crypto trading for these.

See `ALPACA_UNAVAILABLE_TICKERS` and `ALPACA_SUBSTITUTES` in `revenue_strategies_v2.py` for the full review table.

---

## 4. What is actually sent to Alpaca

`execute_rebalance()` → `client.rebalance_to_target()` (`alpaca_client.py:516`) does the final translation from signal to order.

For each ticker where the target weight differs from your current holding:

### The order fields

| Field | How it's determined |
|-------|---------------------|
| **Symbol** | Ticker from the signal (uppercased) |
| **Side** | `BUY` if target weight > current weight; `SELL` if target weight < current weight |
| **Quantity** | `abs(target_value − current_value) ÷ mid_price` where `target_value = portfolio_value × target_weight` and `mid_price = (bid + ask) ÷ 2` from a live quote |
| **Order type** | Market order by default (limit order if `USE_LIMIT_ORDERS=true`, offset 5 bps) |
| **Time-in-force** | Day order (default Alpaca behavior) |

### When an order is NOT sent (skipped)

- Turnover budget for the run is already used up
- The trade would be smaller than $50 (`min_trade_value`)
- No live quote is available for the symbol
- Alpaca rejects the order (exception caught and logged)

---

## 5. Dry run vs live

| Mode | What happens |
|------|--------------|
| **Dry run** (`dry_run=true`, default) | Orders are calculated and logged (`est_price`, `est_value`) but **nothing is submitted to Alpaca**. Safe for testing. |
| **Live / Paper** (`dry_run=false`) | Orders are placed with Alpaca via the SDK or CLI backend. Paper trading is the default; live trading requires `ALPACA_LIVE=true`. |

---

## 6. End-to-end example

1. **Strategy output:** Macro Momentum says RISK_ON → wants SPY at 45% weight.
2. **Combined:** After weighting all 18 strategies, SPY target = 0.30 (30%).
3. **Current state:** You already hold SPY at 10% of portfolio.
4. **Gap:** +20% needed → BUY signal.
5. **Calculation:** Portfolio value $100,000 → target $30,000 in SPY → need to buy $20,000 more.
6. **Quote:** SPY bid $450 / ask $450.50 → mid $450.25.
7. **Order sent to Alpaca:** `BUY 44 shares of SPY` (market order, $20,000 approx).

---

## 7. Key files involved

| File | Role |
|------|------|
| `strategies/revenue_strategies_v2.py` | Generates raw strategy signals (`positions` dicts from all 18 strategies) |
| `strategies/strategy_runner.py` | Combines signals, applies risk limits, calls Alpaca |
| `strategies/alpaca_client.py` | Translates weights into Alpaca orders; places market/limit orders |
| `strategies/alpaca_cli.py` | Alpaca CLI bridge backend |
| `strategies/cli.py` | Command-line entry point to run and save results |
| `strategies/setup.sh` | Installation and first-run instructions |
| `strategies/logs/` | Execution logs and strategy results JSON |

---

## 8. Summary in plain English

- **Signals** = "how much of each asset should I hold?" (percentages per ticker).
- All 18 strategies vote, the runner adds up the votes, and risk limits trim the result.
- **Alpaca receives** only the trades needed to move your current portfolio toward the target: buy what you're underweight, sell what you're overweight, skip anything too small or too risky.
- Nothing is sent to Alpaca in dry-run mode; it's a simulation only.
