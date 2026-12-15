#!/usr/bin/env python3
"""Breadth-first staged paper bot for the pumpfun-replay harness.

Protocol (agent-fun/replay/v2): stdin carries one ``hello`` line, then
``batch`` lines (seq, slot, events, marks, fills, account), then
``done``. Every batch is answered with exactly one stdout line:
{"type": "reply", "seq": <seq>, "orders": [...]}. Buys name
quote_lamports, sells name token_amount, both decimal strings with a
unique client_id and max_slippage_bps. The bot reads no clock, no
network and no randomness, so replaying the same tape twice yields
byte-identical orders in every slot.

Idea: on a fresh bonding curve the only durable signal is breadth --
many distinct wallets buying, reserve actually accumulating, flow
still two-sided enough that we are not the exit liquidity. So entries
are staged: a small probe first, then mechanical adds only while the
position is proving itself (price up, flow still net-buying). Weak
coins never get the second ticket. A separate tiny-stake lane exists
purely to clear the minimum-activity bar (round trips of >= 0.01 SOL
on >= 20 coins) at a paced rate, so the bar never forces size onto
junk. Exits are mechanical and unsentimental: hard stop, partial
take-profit, a trailing exit once a trade has paid, plus stall, flow
and time exits that recycle the five position slots. A drawdown
brake shrinks stakes as equity sags and eventually stops new probes
altogether, keeping max drawdown far inside the 50% guardrail on
10 SOL of paper capital. Each mint is entered at most once.
"""

import json
import sys
from collections import deque

LAMPORTS = 1_000_000_000
WINDOW_SLOTS = 54_000        # roughly six hours of slots
FLOW_SLOTS = 300             # trailing window for buy/sell flow
TRIP_TARGET = 27             # guardrail bar is 20 distinct coins
OWN_MAX_POSITIONS = 5        # harness cap is also 5; never exceed it
OWN_MAX_ORDERS = 8           # harness allows 16 per batch
MIN_TICKET_SOL = 0.02        # comfortably above the 0.01 SOL trip bar
BUY_SLIP_BPS = 700
SELL_SLIP_BPS = 3_000        # on exits, getting out beats price polish
SELL_FEE_KEEP = 0.987        # ~1.3% curve fees on the sell estimate

# Lane A: the breadth pattern. Probe first, adds only on confirmation.
# Lane B: tiny filler, only while round-trip pace trails the bar.
LANE_A = dict(min_age=120, max_age=1_200, min_trades=42, min_buyers=26,
              min_real=14.0, max_real=85.0, min_rise=1.5, max_rise=6.5,
              min_ratio=1.0, max_ratio=4.0, max_share=0.30,
              probe=0.07, add1=0.13, add2=0.20)
LANE_B = dict(min_age=60, max_age=2_700, min_trades=20, min_buyers=11,
              min_real=3.5, max_real=85.0, min_rise=1.15, max_rise=5.5,
              min_ratio=0.95, max_ratio=3.4, max_share=0.40,
              probe=0.03, add1=0.0, add2=0.0)

ADD1_MULTIPLE = 1.14         # first add needs +14% estimated value
ADD2_MULTIPLE = 1.38         # second add needs +38%
ADD_MIN_GAP = 90             # slots between staged entries on one mint
HARD_STOP = 0.82             # estimated value/cost at or below: out
TAKE_PROFIT = 1.65           # sell 40% at this multiple
TRAIL_ARM = 1.32             # trailing exit arms at this peak multiple
TRAIL_KEEP = 0.88            # sell all if value <= this share of peak
SOFT_TIME = 750              # held this long without paying: out
SOFT_MULTIPLE = 1.06
HARD_TIME = 3_000            # absolute max hold, in slots
STALL_SLOTS = 420            # no trades for this long while held: out
FLOW_EXIT_RATIO = 0.5        # recent flow flipped hard against us
BRAKE_SOFT = 0.93            # equity/capital: halve probe stakes
BRAKE_HARD = 0.86            # equity/capital: no new probes at all


def _int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class Coin:
    """Running summary of one mint's tape (Create/Trade/Complete)."""

    __slots__ = ("mint", "creator", "born_slot", "complete", "trades",
                 "buyers", "buy_by_wallet", "buy_sol_total", "ticks",
                 "vq", "vt", "real_q", "first_price", "last_price",
                 "last_trade_slot", "creator_sold", "entered", "lane",
                 "stage", "entry_slot", "last_add_slot", "peak_multiple",
                 "took_profit", "sell_pending", "buy_pending")

    def __init__(self, mint):
        self.mint = mint
        self.creator = None
        self.born_slot = None
        self.complete = False
        self.trades = 0
        self.buyers = set()
        self.buy_by_wallet = {}
        self.buy_sol_total = 0.0
        self.ticks = deque()       # (slot, buy_sol, sell_sol), recent
        self.vq = 0                # virtual quote reserves, lamports
        self.vt = 0                # virtual token reserves
        self.real_q = 0            # real quote reserves, lamports
        self.first_price = 0.0
        self.last_price = 0.0
        self.last_trade_slot = -1
        self.creator_sold = False
        self.entered = False
        self.lane = None
        self.stage = 0             # 0 none, 1 probe, 2 add1, 3 add2
        self.entry_slot = -1
        self.last_add_slot = -10 ** 9
        self.peak_multiple = 0.0
        self.took_profit = False
        self.sell_pending = False
        self.buy_pending = False

    def price(self):
        return self.vq / self.vt if self.vt > 0 else 0.0

    def flow(self, slot):
        buy = sell = 0.0
        for tick_slot, tick_buy, tick_sell in self.ticks:
            if slot - tick_slot <= FLOW_SLOTS:
                buy += tick_buy
                sell += tick_sell
        return buy, sell



class Bot:
    def __init__(self, hello):
        caps = hello.get("caps", {}) or {}
        cap_pos = _int(caps.get("max_open_positions"), OWN_MAX_POSITIONS)
        self.max_positions = max(1, min(OWN_MAX_POSITIONS,
                                        cap_pos or OWN_MAX_POSITIONS))
        cap_orders = _int(caps.get("max_orders_per_batch"), OWN_MAX_ORDERS)
        self.max_orders = max(1, min(OWN_MAX_ORDERS,
                                     cap_orders or OWN_MAX_ORDERS))
        self.cap_bps = _int(caps.get("max_order_bps_of_real_reserve"), 100)
        fees = hello.get("fees", {}) or {}
        self.tx_fee = (_int(fees.get("base_fee_lamports"))
                       + _int(fees.get("priority_fee_lamports")))
        capital = hello.get("capital", {}) or {}
        self.capital = _int(capital.get("lamports"), 10 * LAMPORTS)
        self.coins = {}
        self.positions = {}    # mint -> (token_amount, cost_lamports)
        self.cash = self.capital
        self.first_slot = -1
        self.round_trips = 0
        self.order_seq = 0

    def coin(self, mint):
        found = self.coins.get(mint)
        if found is None:
            found = Coin(mint)
            self.coins[mint] = found
        return found

    def next_id(self):
        self.order_seq += 1
        return "b%d" % self.order_seq

    # ---- tape observation -------------------------------------------------
    def observe(self, batch):
        slot = _int(batch.get("slot"))
        for fill in batch.get("fills", []) or []:
            coin = self.coins.get(fill.get("mint"))
            if coin is None:
                continue
            if fill.get("side") == "buy":
                coin.buy_pending = False
                if fill.get("status") == "filled" and coin.entry_slot < 0:
                    coin.entry_slot = slot
            elif fill.get("side") == "sell":
                coin.sell_pending = False
                if (fill.get("status") == "filled"
                        and coin.mint not in self.positions):
                    self.round_trips += 1
        account = batch.get("account", {}) or {}
        self.cash = _int(account.get("cash_lamports"), self.cash)
        self.positions = {
            p["mint"]: (_int(p.get("token_amount")),
                        _int(p.get("cost_lamports")))
            for p in account.get("positions", []) or [] if p.get("mint")
        }
        for mark in batch.get("marks", []) or []:
            if not mark.get("mint"):
                continue
            coin = self.coin(mark["mint"])
            coin.vq = _int(mark.get("virtual_quote_reserves"), coin.vq)
            coin.vt = _int(mark.get("virtual_token_reserves"), coin.vt)
            coin.real_q = _int(mark.get("real_quote_reserves"), coin.real_q)
        for event in batch.get("events", []) or []:
            if not event.get("mint"):
                continue
            coin = self.coin(event["mint"])
            kind = event.get("event")
            if kind == "CreateEvent":
                coin.born_slot = _int(event.get("slot"), slot)
                coin.creator = event.get("creator") or event.get("user")
                coin.vq = _int(event.get("virtual_quote_reserves"), coin.vq)
                coin.vt = _int(event.get("virtual_token_reserves"), coin.vt)
            elif kind == "CompleteEvent":
                coin.complete = True
            elif kind == "TradeEvent":
                self._observe_trade(coin, event, slot)

    def _observe_trade(self, coin, event, slot):
        sol = _int(event.get("quote_amount")) / LAMPORTS
        coin.trades += 1
        coin.last_trade_slot = _int(event.get("slot"), slot)
        coin.vq = _int(event.get("virtual_quote_reserves"), coin.vq)
        coin.vt = _int(event.get("virtual_token_reserves"), coin.vt)
        coin.real_q = _int(event.get("real_quote_reserves"), coin.real_q)
        if event.get("is_buy"):
            user = event.get("user")
            coin.buyers.add(user)
            coin.buy_sol_total += sol
            coin.buy_by_wallet[user] = coin.buy_by_wallet.get(user, 0.0) + sol
            coin.ticks.append((coin.last_trade_slot, sol, 0.0))
        else:
            if coin.creator is not None and event.get("user") == coin.creator:
                coin.creator_sold = True
            coin.ticks.append((coin.last_trade_slot, 0.0, sol))
        while coin.ticks and slot - coin.ticks[0][0] > FLOW_SLOTS:
            coin.ticks.popleft()
        price = coin.price()
        if price > 0:
            if coin.first_price == 0:
                coin.first_price = price
            coin.last_price = price


    # ---- entry scoring ------------------------------------------------------
    def lane_score(self, coin, slot, lane):
        """Score >= 0 when the coin clears the lane, else -1."""
        if coin.complete or coin.entered or coin.creator_sold:
            return -1.0
        if coin.born_slot is None:
            return -1.0
        age = slot - coin.born_slot
        if age < lane["min_age"] or age > lane["max_age"]:
            return -1.0
        if coin.trades < lane["min_trades"]:
            return -1.0
        if len(coin.buyers) < lane["min_buyers"]:
            return -1.0
        real_sol = coin.real_q / LAMPORTS
        if real_sol < lane["min_real"] or real_sol > lane["max_real"]:
            return -1.0
        if coin.first_price <= 0 or coin.last_price <= 0:
            return -1.0
        rise = coin.last_price / coin.first_price
        if rise < lane["min_rise"] or rise > lane["max_rise"]:
            return -1.0
        if slot - coin.last_trade_slot > 45:    # flow must still be live
            return -1.0
        buy_flow, sell_flow = coin.flow(slot)
        if buy_flow < 1.2:
            return -1.0
        ratio = buy_flow / max(sell_flow, 0.05)
        if ratio < lane["min_ratio"] or ratio > lane["max_ratio"]:
            return -1.0
        if coin.buy_sol_total > 0 and coin.buy_by_wallet:
            biggest = max(coin.buy_by_wallet.values())
            if biggest / coin.buy_sol_total > lane["max_share"]:
                return -1.0
        breadth = min(len(coin.buyers), 70) / 70.0
        reserve = min(real_sol, 50.0) / 50.0
        if rise <= 3.2:
            rise_score = rise / 3.2
        else:
            rise_score = max(0.0, 1.0 - (rise - 3.2) / 6.5)
        balance = 1.0 - min(abs(ratio - 1.8) / 3.0, 1.0)
        return (breadth * 0.40 + reserve * 0.25
                + rise_score * 0.20 + balance * 0.15)

    # ---- position valuation ---------------------------------------------------
    def value_multiple(self, mint):
        """Estimated sell-now proceeds over cost (constant product)."""
        position = self.positions.get(mint)
        coin = self.coins.get(mint)
        if position is None or coin is None:
            return 0.0
        tokens, cost = position
        if tokens <= 0 or cost <= 0 or coin.vq <= 0 or coin.vt <= 0:
            return 0.0
        gross = coin.vq * tokens / (coin.vt + tokens)
        return gross * SELL_FEE_KEEP / cost

    def equity_estimate(self):
        total = float(self.cash)
        for mint, (tokens, cost) in self.positions.items():
            multiple = self.value_multiple(mint)
            total += cost * multiple if multiple > 0 else cost
        return total

    # ---- exits ------------------------------------------------------------------
    def exit_orders(self, slot, budget):
        orders = []
        for mint in sorted(self.positions):
            if len(orders) >= budget:
                break
            coin = self.coin(mint)
            if coin.sell_pending or coin.complete:
                continue
            multiple = self.value_multiple(mint)
            if multiple > coin.peak_multiple:
                coin.peak_multiple = multiple
            held = slot - coin.entry_slot if coin.entry_slot >= 0 else 0
            buy_flow, sell_flow = coin.flow(slot)
            flow_ratio = buy_flow / max(sell_flow, 0.05)

            share = 0.0
            if 0 < multiple <= HARD_STOP:
                share = 1.0
            elif not coin.took_profit and multiple >= TAKE_PROFIT:
                share = 0.4
            elif (coin.peak_multiple >= TRAIL_ARM
                  and 0 < multiple <= coin.peak_multiple * TRAIL_KEEP):
                share = 1.0
            elif held >= HARD_TIME:
                share = 1.0
            elif held >= SOFT_TIME and 0 < multiple < SOFT_MULTIPLE:
                share = 1.0
            elif (held >= STALL_SLOTS and coin.last_trade_slot >= 0
                  and slot - coin.last_trade_slot >= STALL_SLOTS):
                share = 1.0
            elif (held >= 150 and 0 < multiple < 1.15 and sell_flow > 0.5
                  and flow_ratio < FLOW_EXIT_RATIO):
                share = 1.0
            if share <= 0:
                continue
            tokens = self.positions[mint][0]
            amount = tokens if share >= 1 else int(tokens * share)
            if amount <= 0:
                continue
            if share < 1:
                coin.took_profit = True
            coin.sell_pending = True
            orders.append({"side": "sell", "client_id": self.next_id(),
                           "mint": mint, "token_amount": str(amount),
                           "max_slippage_bps": SELL_SLIP_BPS})
        return orders

    # ---- staged adds --------------------------------------------------------------
    def add_orders(self, slot, budget, free_cash):
        """Second/third tickets, only on positions already proving out."""
        orders = []
        for mint in sorted(self.positions):
            if len(orders) >= budget:
                break
            coin = self.coin(mint)
            if (coin.lane is not LANE_A or coin.stage >= 3
                    or coin.buy_pending or coin.sell_pending
                    or coin.complete or coin.creator_sold):
                continue
            if slot - coin.last_add_slot < ADD_MIN_GAP:
                continue
            multiple = self.value_multiple(mint)
            need = ADD1_MULTIPLE if coin.stage == 1 else ADD2_MULTIPLE
            if multiple < need:
                continue
            buy_flow, sell_flow = coin.flow(slot)
            if buy_flow < 0.8 or buy_flow / max(sell_flow, 0.05) < 0.9:
                continue
            wanted = coin.lane["add1"] if coin.stage == 1 else coin.lane["add2"]
            cap_sol = coin.real_q * self.cap_bps // 10_000 / LAMPORTS
            stake_sol = min(wanted, cap_sol * 0.95)
            if stake_sol < MIN_TICKET_SOL:
                continue
            stake = int(stake_sol * LAMPORTS)
            if free_cash < stake + self.tx_fee:
                continue
            coin.stage += 1
            coin.last_add_slot = slot
            coin.buy_pending = True
            orders.append({"side": "buy", "client_id": self.next_id(),
                           "mint": mint, "quote_lamports": str(stake),
                           "max_slippage_bps": BUY_SLIP_BPS})
            free_cash -= stake + self.tx_fee
        return orders, free_cash


    # ---- per-batch decision ---------------------------------------------------
    def on_batch(self, batch):
        slot = _int(batch.get("slot"))
        if self.first_slot < 0:
            self.first_slot = slot
        self.observe(batch)
        orders = self.exit_orders(slot, self.max_orders)
        free_cash = self.cash
        if len(orders) < self.max_orders:
            adds, free_cash = self.add_orders(
                slot, self.max_orders - len(orders), free_cash)
            orders.extend(adds)

        pending = sum(1 for c in self.coins.values()
                      if c.buy_pending and c.mint not in self.positions)
        committed = len(self.positions) + pending
        slots_free = self.max_positions - committed
        if slots_free <= 0 or len(orders) >= self.max_orders:
            return orders

        elapsed = min(max(slot - self.first_slot, 0), WINDOW_SLOTS)
        done = self.round_trips + committed
        # Filler lane only while completed-plus-open trips trail pace.
        filler_allowed = done < TRIP_TARGET * elapsed / WINDOW_SLOTS + 2

        # Drawdown brake on estimated equity, not just cash.
        equity_ratio = self.equity_estimate() / self.capital
        if equity_ratio < BRAKE_HARD and done >= 20:
            return orders
        stake_scale = 0.5 if equity_ratio < BRAKE_SOFT else 1.0

        # Near the end a fresh probe cannot pay its fees before the
        # harness flattens everything; stop unless the bar is unmet.
        if elapsed > WINDOW_SLOTS - 1_500 and done >= 20:
            return orders

        candidates = []
        seen = set()
        for event in batch.get("events", []) or []:
            if event.get("event") != "TradeEvent":
                continue
            mint = event.get("mint")
            if mint in seen or mint in self.positions:
                continue
            seen.add(mint)
            coin = self.coins.get(mint)
            if coin is None:
                continue
            score_a = self.lane_score(coin, slot, LANE_A)
            if score_a >= 0:
                candidates.append((score_a + 1.0, mint, coin, LANE_A))
            elif filler_allowed:
                score_b = self.lane_score(coin, slot, LANE_B)
                if score_b >= 0:
                    candidates.append((score_b, mint, coin, LANE_B))
        candidates.sort(key=lambda item: (-item[0], item[1]))

        for score, mint, coin, lane in candidates:
            if slots_free <= 0 or len(orders) >= self.max_orders:
                break
            cap_sol = coin.real_q * self.cap_bps // 10_000 / LAMPORTS
            wanted = lane["probe"] * stake_scale * (0.85 + (score % 1) * 0.3)
            stake_sol = min(wanted, cap_sol * 0.95)
            if stake_sol < MIN_TICKET_SOL:
                continue
            stake = int(stake_sol * LAMPORTS)
            if free_cash < stake + self.tx_fee:
                continue
            coin.entered = True
            coin.lane = lane
            coin.stage = 1
            coin.last_add_slot = slot
            coin.buy_pending = True
            orders.append({"side": "buy", "client_id": self.next_id(),
                           "mint": mint, "quote_lamports": str(stake),
                           "max_slippage_bps": BUY_SLIP_BPS})
            free_cash -= stake + self.tx_fee
            slots_free -= 1
        self._prune(slot)
        return orders

    def _prune(self, slot):
        """Drop stale never-entered coins so memory stays bounded."""
        if len(self.coins) < 4000:
            return
        stale = [mint for mint, coin in self.coins.items()
                 if not coin.entered and mint not in self.positions
                 and coin.last_trade_slot >= 0
                 and slot - coin.last_trade_slot > 6000]
        for mint in stale:
            del self.coins[mint]


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            continue
        kind = message.get("type")
        if kind == "hello":
            bot = Bot(message)
        elif kind == "batch":
            if bot is None:
                bot = Bot({})
            orders = bot.on_batch(message)
            reply = {"type": "reply", "seq": _int(message.get("seq")),
                      "orders": orders}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()



