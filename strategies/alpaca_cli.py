#!/usr/bin/env python3
"""
Alpaca CLI execution bridge.

Wraps the official Alpaca CLI (github.com/alpacahq/cli) so the strategy runner
can execute through it instead of the Python SDK. Exposes the same duck-typed
interface used by alpaca_client.AlpacaExecutionClient so StrategyExecutor can
swap backends with a single env var (ALPACA_BACKEND=cli).

Credentials: loads the project .env (ALPACA_API_KEY / ALPACA_SECRET_KEY) into
the subprocess environment so `alpaca` picks them up identically to this client.
Paper trading is the default; live trading requires ALPACA_LIVE=true in .env.
"""

import json
import logging
import os
import shutil
import subprocess
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

try:  # python-dotenv is a declared dependency (setup.sh: uv pip install python-dotenv)
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - dependency missing, handled at runtime
    load_dotenv = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

from alpaca_client import OrderSide, OrderStatus

# =============================================================================
# CLI RESOLUTION & CREDENTIALS
# =============================================================================

class AlpacaCLIError(RuntimeError):
    """Raised when the alpaca CLI cannot run or returns an error response."""


def find_cli() -> str:
    """Locate the `alpaca` binary on PATH or common Homebrew installs."""
    override = os.getenv("ALPACA_CLI_BIN")
    if override and os.path.isfile(override):
        return override
    candidates = [
        shutil.which("alpaca"),
        "/opt/homebrew/bin/alpaca",
        "/usr/local/bin/alpaca",
        os.path.expanduser("~/.local/bin/alpaca"),
    ]
    for cand in candidates:
        if cand:
            return cand
    raise AlpacaCLIError(
        "alpaca CLI not found on PATH. Install: brew install alpacahq/tap/cli "
        "or: go install github.com/alpacahq/cli/cmd/alpaca@latest"
    )


def load_env(project_dir: str | None = None) -> bool:
    """
    Load project .env credentials into os.environ without overwriting ambient
    values. Returns True when real (non-placeholder) API key/secret are now set.
    """
    project_dir = project_dir or os.path.dirname(os.path.abspath(__file__))
    env_path = os.path.join(project_dir, ".env")
    if load_dotenv is not None and os.path.exists(env_path):
        load_dotenv(env_path, override=False)
    return bool(
        os.getenv("ALPACA_API_KEY")
        and os.getenv("ALPACA_SECRET_KEY")
        and "your_paper_api_key_here" not in os.getenv("ALPACA_API_KEY", "")
        and "your_paper_secret_key_here" not in os.getenv("ALPACA_SECRET_KEY", "")
    )


def env_for_cli(paper: bool = True) -> dict[str, str]:
    """Build a subprocess env carrying Alpaca credentials for the CLI."""
    env = os.environ.copy()
    env["ALPACA_API_KEY"] = os.getenv("ALPACA_API_KEY", "")
    env["ALPACA_SECRET_KEY"] = os.getenv("ALPACA_SECRET_KEY", "")
    if not paper:
        env["ALPACA_LIVE_TRADE"] = "true"
    else:
        env.pop("ALPACA_LIVE_TRADE", None)
    return env


def cli_call(args: list[str], paper: bool = True, timeout: int = 60) -> Any:
    """Run `alpaca <args>` and return parsed stdout JSON (or None if empty)."""
    bin_path = find_cli()
    cmd = [bin_path] + args
    logger.debug("ALPACA_CLI: %s", " ".join(cmd))
    try:
        proc = subprocess.run(
            cmd,
            env=env_for_cli(paper),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except FileNotFoundError:
        raise AlpacaCLIError(
            f"alpaca CLI not found at {bin_path}; install per brew install alpacahq/tap/cli"
        )
    except subprocess.TimeoutExpired as exc:
        raise AlpacaCLIError(f"alpaca CLI timed out ({timeout}s): {' '.join(cmd)}") from exc

    stderr = (proc.stderr or "").strip()
    stdout = (proc.stdout or "").strip()

    if proc.returncode != 0 or (stderr and not stdout):
        msg = None
        if stderr:
            try:
                err_obj = json.loads(stderr)
                msg = err_obj.get("error") or err_obj.get("hint") or stderr
            except json.JSONDecodeError:
                msg = stderr
        else:
            msg = f"alpaca CLI exited {proc.returncode}"
        raise AlpacaCLIError(msg or msg)

    if not stdout:
        return None
    try:
        return json.loads(stdout)
    except json.JSONDecodeError:
        # Non-JSON output (help text, diagnostics) - surface raw.
        return stdout


# =============================================================================
# DATACLASS-COMPATIBLE MODELS (mirror alpaca_client.py shapes)
# =============================================================================

@dataclass
class AccountInfo:
    equity: float
    buying_power: float
    cash: float
    portfolio_value: float
    initial_margin: float
    maintenance_margin: float
    daytrade_count: int
    pattern_day_trader: bool
    trading_blocked: bool
    transfers_blocked: bool
    account_blocked: bool


@dataclass
class Position:
    symbol: str
    qty: float
    side: str
    avg_entry_price: float
    market_value: float
    unrealized_pl: float
    unrealized_plpc: float
    current_price: float
    last_updated: datetime = field(default_factory=datetime.now)


@dataclass
class Order:
    id: str
    symbol: str
    qty: float
    side: OrderSide
    order_type: str
    status: OrderStatus
    limit_price: float | None = None
    stop_price: float | None = None
    filled_qty: float = 0
    filled_avg_price: float | None = None
    submitted_at: datetime = field(default_factory=datetime.now)
    filled_at: datetime | None = None
    client_order_id: str | None = None


# =============================================================================
# CLI BACKED CLIENT
# =============================================================================

class AlpacaCLIClient:
    """Trade through the `alpaca` Go CLI instead of the Python SDK."""

    def __init__(self, api_key: str | None = None, secret_key: str | None = None,
                 paper: bool = True, base_url: str | None = None):
        self.api_key = api_key or os.getenv("ALPACA_API_KEY")
        self.secret_key = secret_key or os.getenv("ALPACA_SECRET_KEY")
        if not self.api_key or not self.secret_key:
            raise ValueError(
                "Alpaca credentials required. Set ALPACA_API_KEY and ALPACA_SECRET_KEY "
                "(in .env or environment). Get paper keys at "
                "https://app.alpaca.markets/paper/dashboard/overview"
            )
        self.paper = paper or os.getenv("ALPACA_LIVE", "false").lower() != "true"
        self.cli_bin = find_cli()
        logger.info("Alpaca CLI client initialized: %s mode (binary: %s)",
                    "PAPER" if self.paper else "LIVE", self.cli_bin)

    # -- helpers ------------------------------------------------------------

    def _parse_account(self, data: dict[str, Any]) -> AccountInfo:
        _f = lambda k: float(data.get(k) or 0)
        return AccountInfo(
            equity=_f("equity"),
            buying_power=_f("buying_power"),
            cash=_f("cash"),
            portfolio_value=_f("portfolio_value"),
            initial_margin=_f("initial_margin"),
            maintenance_margin=_f("maintenance_margin"),
            daytrade_count=int(data.get("daytrade_count") or 0),
            pattern_day_trader=bool(data.get("pattern_day_trader")),
            trading_blocked=bool(data.get("trading_blocked")),
            transfers_blocked=bool(data.get("transfers_blocked")),
            account_blocked=bool(data.get("account_blocked")),
        )

    def _parse_position(self, data: dict[str, Any]) -> Position:
        qty = float(data.get("qty") or 0)
        side = data.get("side") or ("long" if qty > 0 else "short")
        return Position(
            symbol=data["symbol"],
            qty=abs(qty),
            side=side,
            avg_entry_price=float(data.get("avg_entry_price") or 0),
            market_value=float(data.get("market_value") or 0),
            unrealized_pl=float(data.get("unrealized_pl") or 0),
            unrealized_plpc=float(data.get("unrealized_plpc") or 0),
            current_price=float(data.get("current_price") or 0),
            last_updated=datetime.now(),
        )

    def _parse_order(self, data: dict[str, Any]) -> Order:
        status_map = {
            "new": OrderStatus.PENDING,
            "partially_filled": OrderStatus.PARTIALLY_FILLED,
            "filled": OrderStatus.FILLED,
            "done_for_day": OrderStatus.EXPIRED,
            "canceled": OrderStatus.CANCELLED,
            "expired": OrderStatus.EXPIRED,
            "replaced": OrderStatus.PENDING,
            "pending_cancel": OrderStatus.PENDING,
            "pending_replace": OrderStatus.PENDING,
            "accepted": OrderStatus.SUBMITTED,
            "pending_new": OrderStatus.SUBMITTED,
            "accepted_for_bidding": OrderStatus.SUBMITTED,
            "stopped": OrderStatus.PENDING,
            "rejected": OrderStatus.REJECTED,
            "suspended": OrderStatus.REJECTED,
        }
        return Order(
            id=data["id"],
            symbol=data["symbol"],
            qty=float(data.get("qty") or 0),
            side=OrderSide.BUY if str(data.get("side", "")).lower() == "buy" else OrderSide.SELL,
            order_type=data.get("type", "market"),
            status=status_map.get(data.get("status", ""), OrderStatus.PENDING),
            limit_price=float(data["limit_price"]) if data.get("limit_price") not in (None, "") else None,
            stop_price=float(data["stop_price"]) if data.get("stop_price") not in (None, "") else None,
            filled_qty=float(data.get("filled_qty") or 0),
            filled_avg_price=float(data["filled_avg_price"]) if data.get("filled_avg_price") not in (None, "") else None,
            client_order_id=data.get("client_order_id"),
        )

    # -- public interface (mirrors AlpacaExecutionClient duck type) -------

    def get_account(self) -> AccountInfo:
        data = cli_call(["account", "get"], paper=self.paper)
        return self._parse_account(data)

    def get_positions(self) -> dict[str, Position]:
        data = cli_call(["position", "list"], paper=self.paper)
        result: dict[str, Position] = {}
        for p in data or []:
            pos = self._parse_position(p)
            result[pos.symbol] = pos
        return result

    def get_position(self, symbol: str) -> Position | None:
        return self.get_positions().get(symbol.upper())

    def get_open_orders(self) -> list[Order]:
        data = cli_call(["order", "list", "--status", "open"], paper=self.paper)
        return [self._parse_order(o) for o in (data or [])]

    def get_latest_quote(self, symbols: list[str]) -> dict[str, dict]:
        """Return {SYMBOL: {bid, ask, ...}} for bid/ask-based order sizing."""
        data = cli_call(["data", "latest-quotes", "--symbols", ",".join(s.upper() for s in symbols)],
                        paper=self.paper)
        result: dict[str, dict] = {}
        quotes = (data or {}).get("quotes", {}) if isinstance(data, dict) else {}
        for sym, q in quotes.items():
            bid = float(q.get("bp") or q.get("bid_price") or 0)
            ask = float(q.get("ap") or q.get("ask_price") or 0)
            result[sym] = {
                "bid": bid,
                "ask": ask,
                "bid_size": q.get("bs"),
                "ask_size": q.get("as"),
                "timestamp": q.get("t"),
            }
        return result

    def get_bars(self, symbols: list[str], **kwargs) -> dict[str, Any]:
        """Lightweight bar fetcher via CLI for backtest/last-close fallback."""
        result: dict[str, Any] = {}
        for sym in symbols:
            args = ["data", "bars", "--symbol", sym.upper(),
                    "--timeframe", kwargs.get("timeframe", "1Day"),
                    "--limit", str(kwargs.get("limit", 1))]
            if kwargs.get("start"):
                args += ["--start", kwargs["start"]]
            if kwargs.get("end"):
                args += ["--end", kwargs["end"]]
            data = cli_call(args, paper=self.paper)
            if not data or not isinstance(data, dict):
                continue
            bars = data.get("bars") or []
            result[sym] = [
                {"t": b.get("t"), "o": b.get("o"), "h": b.get("h"), "l": b.get("l"),
                 "c": b.get("c"), "v": b.get("v"), "vw": b.get("vw"), "n": b.get("n")}
                for b in bars
            ]
        return result

    def place_market_order(self, symbol: str, qty: float, side: OrderSide,
                           notional: float | None = None,
                           time_in_force: str = "day",
                           client_order_id: str | None = None,
                           dry_run: bool = False) -> Order:
        """Place a market order through the CLI.

        When dry_run=True, runs `alpaca order submit --dry-run` to echo the
        request body without sending it to the API (works offline).
        """
        client_order_id = client_order_id or str(uuid.uuid4())
        args = ["order", "submit", "--symbol", symbol.upper(),
                "--side", side.value.lower(), "--type", "market",
                "--time-in-force", time_in_force,
                "--client-order-id", client_order_id]
        if dry_run:
            args.append("--dry-run")
        if notional:
            args += ["--notional", str(notional)]
        else:
            args += ["--qty", str(qty)]
        data = cli_call(args, paper=self.paper)
        if dry_run:
            return Order(
                id=client_order_id,
                symbol=symbol.upper(),
                qty=float(data.get("qty") or 0) if isinstance(data, dict) else qty,
                side=side,
                order_type=data.get("type", "market") if isinstance(data, dict) else "market",
                status=OrderStatus.PENDING,
                limit_price=float(data["limit_price"]) if isinstance(data, dict) and data.get("limit_price") not in (None, "") else None,
                stop_price=float(data["stop_price"]) if isinstance(data, dict) and data.get("stop_price") not in (None, "") else None,
                filled_qty=0.0,
                client_order_id=client_order_id,
            )
        order = self._parse_order(data) if isinstance(data, dict) else None
        if order is None:
            raise AlpacaCLIError(f"order submit returned no parsed order for {symbol}")
        logger.info("CLI order %s %s %s qty=%s client_order_id=%s",
                    side.value.upper(), symbol.upper(), order.status.value, qty, client_order_id)
        return order

    def close_all_positions(self, dry_run: bool = False) -> dict[str, Any]:
        """Close all open positions. CLI has no close-all via `--dry-run`; dry-run previews."""
        positions = self.get_positions()
        results: dict[str, Any] = {"orders": [], "errors": []}
        for symbol, pos in positions.items():
            side = OrderSide.SELL if pos.side == "long" else OrderSide.BUY
            qty = pos.qty
            if dry_run:
                results["orders"].append({"symbol": symbol, "side": side.value,
                                          "qty": qty, "action": "CLOSE", "dry_run": True})
            else:
                try:
                    order = self.place_market_order(symbol, qty, side)
                    results["orders"].append({"symbol": symbol, "side": side.value,
                                              "qty": qty, "order_id": order.id})
                except Exception as exc:  # noqa: BLE001
                    results["errors"].append({"symbol": symbol, "error": str(exc)})
        return results

    def rebalance_to_target(self, target_weights: dict[str, float],
                            max_turnover: float = 0.2,
                            dry_run: bool = False,
                            min_trade_value: float = 10.0,
                            dry_run_price_override: dict[str, float] | None = None) -> dict[str, Any]:
        """
        Rebalance portfolio to target weights via CLI.

        Mirrors alpaca_client.AlpacaExecutionClient.rebalance_to_target semantics:
        turnover cap per rebalance, skip tiny trades (< $min_trade_value), qty from
        mid quote. When dry_run=True emits CLI dry-run order previews (works offline).
        When dry_run=False places real orders through `alpaca order submit`.
        """
        account = self.get_account()
        current_positions = self.get_positions()

        current_weights: dict[str, float] = {}
        for sym, pos in current_positions.items():
            current_weights[sym] = pos.market_value / account.portfolio_value * (1 if pos.side == "long" else -1)

        results: dict[str, Any] = {"orders": [], "skipped": [], "turnover": 0.0}
        total_turnover = 0.0

        for symbol, target_weight in target_weights.items():
            symbol = symbol.upper()
            current_weight = current_weights.get(symbol, 0)
            weight_diff = target_weight - current_weight

            turnover = abs(weight_diff)
            if total_turnover + turnover > max_turnover:
                results["skipped"].append({
                    "symbol": symbol,
                    "reason": f"Turnover limit reached ({total_turnover:.2%})",
                    "target_weight": target_weight,
                    "current_weight": current_weight,
                })
                continue

            target_value = account.portfolio_value * target_weight
            current_value = account.portfolio_value * current_weight
            trade_value = target_value - current_value

            if abs(trade_value) < min_trade_value:
                continue

            price = None
            if dry_run_price_override and symbol in dry_run_price_override:
                price = dry_run_price_override[symbol]
            else:
                quotes = self.get_latest_quote([symbol])
                if symbol in quotes:
                    bid = quotes[symbol]["bid"]; ask = quotes[symbol]["ask"]
                    price = (bid + ask) / 2 if bid > 0 and ask > 0 else None

            if price is None or price <= 0:
                results["skipped"].append({
                    "symbol": symbol, "reason": "No quote available",
                    "target_weight": target_weight, "current_weight": current_weight,
                })
                continue

            qty = abs(trade_value) / price
            side = OrderSide.BUY if trade_value > 0 else OrderSide.SELL

            if dry_run:
                results["orders"].append({
                    "symbol": symbol,
                    "side": side.value,
                    "qty": round(qty, 4),
                    "est_price": round(price, 4),
                    "est_value": abs(trade_value),
                    "target_weight": target_weight,
                    "current_weight": current_weight,
                    "dry_run": True,
                    "client_order_id": str(uuid.uuid4()),
                })
            else:
                try:
                    order = self.place_market_order(symbol, round(qty, 4), side)
                    results["orders"].append({
                        "symbol": symbol,
                        "side": side.value,
                        "qty": round(qty, 4),
                        "order_id": order.id,
                        "status": order.status.value,
                        "target_weight": target_weight,
                        "current_weight": current_weight,
                    })
                except Exception as exc:  # noqa: BLE001
                    results["skipped"].append({
                        "symbol": symbol,
                        "reason": str(exc),
                        "target_weight": target_weight,
                        "current_weight": current_weight,
                    })

            total_turnover += turnover

        results["turnover"] = total_turnover
        results["portfolio_value"] = account.portfolio_value
        results["dry_run"] = dry_run
        return results


# =============================================================================
# FACTORY & CONVENIENCE
# =============================================================================

def create_cli_client(paper: bool = True) -> AlpacaCLIClient:
    """Create CLI-backed client from environment variables (mirrors create_client)."""
    return AlpacaCLIClient(paper=paper)


def test_cli_connection() -> bool:
    """Sanity check: CLI resolves, credentials present, account reachable."""
    try:
        client = create_cli_client(paper=True)
        account = client.get_account()
        logger.info("✅ Connected to Alpaca CLI: PAPER | Equity $%.2f | BP $%.2f",
                    account.equity, account.buying_power)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.error("❌ Alpaca CLI connection failed: %s", exc)
        return False


# =============================================================================
# STANDALONE SMOKE TEST / STRATEGY TESTING ENTRY
# =============================================================================

def main(argv: list[str] | None = None) -> int:
    import sys
    argv = argv or sys.argv[1:]
    if not argv:
        print("Usage: python alpaca_cli.py {doctor|account|positions|orders|preview|rebalance}")
        print("  doctor      - Verify CLI binary + credential configuration")
        print("  account     - Print paper account summary (requires credentials)")
        print("  positions   - List open positions (requires credentials)")
        print("  orders      - List open orders (requires credentials)")
        print("  preview     - Dry-run order preview for SYMBOL SIDE QTY (works offline)")
        print("  rebalance   - Dry-run rebalance from strategy results JSON (works offline)")
        return 0

    command = argv[0].lower()
    creds_ok = load_env()

    try:
        if command == "doctor":
            print("CLI binary:", find_cli())
            print("Credentials loaded:", creds_ok)
            print("Paper mode:", os.getenv("ALPACA_LIVE", "false").lower() != "true")
            if not creds_ok:
                print("\nSet ALPACA_API_KEY / ALPACA_SECRET_KEY in .env to connect to Alpaca.")
                print("Get paper keys: https://app.alpaca.markets/paper/dashboard/overview")
            return 0 if creds_ok else 1

        if command == "account":
            if not creds_ok:
                print("❌ No credentials. Run `python alpaca_cli.py doctor` for setup.")
                return 1
            acct = create_cli_client(paper=True).get_account()
            print(json.dumps({
                "equity": acct.equity, "buying_power": acct.buying_power,
                "cash": acct.cash, "portfolio_value": acct.portfolio_value,
                "daytrade_count": acct.daytrade_count,
            }, indent=2))
            return 0

        if command == "positions":
            if not creds_ok:
                print("❌ No credentials. Run `python alpaca_cli.py doctor` for setup.")
                return 1
            positions = create_cli_client(paper=True).get_positions()
            print(f"Open positions: {len(positions)}")
            for sym, pos in sorted(positions.items()):
                print(f"  {sym:8s} | {pos.side:5s} | qty={pos.qty} | value=${pos.market_value:,.2f} "
                      f"| unrealized=${pos.unrealized_pl:,.2f} ({pos.unrealized_plpc:.2%})")
            return 0

        if command == "orders":
            if not creds_ok:
                print("❌ No credentials. Run `python alpaca_cli.py doctor` for setup.")
                return 1
            orders = create_cli_client(paper=True).get_open_orders()
            print(f"Open orders: {len(orders)}")
            for o in orders:
                print(f"  {o.id} | {o.symbol:8s} | {o.side.value:4s} | qty={o.qty} | {o.status.value}")
            return 0

        if command == "preview":
            if len(argv) < 4:
                print("Usage: python alpaca_cli.py preview <SYMBOL> <buy|sell> <QTY>")
                return 1
            symbol, side, qty = argv[1], argv[2].lower(), float(argv[3])
            client = create_cli_client(paper=True)
            order = client.place_market_order(symbol, qty, OrderSide.BUY if side == "buy" else OrderSide.SELL,
                                              dry_run=True)
            print(json.dumps({"symbol": order.symbol, "side": order.side.value,
                              "qty": order.qty, "status": order.status.value,
                              "client_order_id": order.client_order_id}, indent=2))
            return 0

        if command == "rebalance":
            # Accept path to strategy results JSON with COMBINED_PORTFOLIO.
            path = argv[1] if len(argv) > 1 else None
            if not path or not os.path.exists(path):
                print("Usage: python alpaca_cli.py rebalance <strategy_results.json>")
                return 1
            if not creds_ok:
                print("❌ No credentials. Rebalance dry-run requires CLI connectivity for account state.")
                return 1
            with open(path) as fh:
                results = json.load(fh)
            combined = results.get("COMBINED_PORTFOLIO", {})
            client = create_cli_client(paper=True)
            outcome = client.rebalance_to_target(combined, max_turnover=0.2, dry_run=True)
            print(json.dumps(outcome, indent=2, default=str))
            return 0

        print(f"Unknown command: {command}")
        return 1
    except AlpacaCLIError as exc:
        print(f"❌ Alpaca CLI error: {exc}")
        return 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    raise SystemExit(main())
