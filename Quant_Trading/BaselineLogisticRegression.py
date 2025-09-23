"""
Quant Challenge 2025

Algorithmic strategy template
"""

from enum import Enum
from typing import Optional
import math
import time
from collections import deque

class Side(Enum):
    BUY = 0
    SELL = 1

class Ticker(Enum):
    # TEAM_A (home team)
    TEAM_A = 0

def place_market_order(side: Side, ticker: Ticker, quantity: float) -> None:
    """Place a market order.
    
    Parameters
    ----------
    side
        Side of order to place
    ticker
        Ticker of order to place
    quantity
        Quantity of order to place
    """
    return

def place_limit_order(side: Side, ticker: Ticker, quantity: float, price: float, ioc: bool = False) -> int:
    """Place a limit order.
    
    Parameters
    ----------
    side
        Side of order to place
    ticker
        Ticker of order to place
    quantity
        Quantity of order to place
    price
        Price of order to place
    ioc
        Immediate or cancel flag (FOK)

    Returns
    -------
    order_id
        Order ID of order placed
    """
    return 0

def cancel_order(ticker: Ticker, order_id: int) -> bool:
    """Cancel an order.
    
    Parameters
    ----------
    ticker
        Ticker of order to cancel
    order_id
        Order ID of order to cancel

    Returns
    -------
    success
        True if order was cancelled, False otherwise
    """
    return 0

class Strategy:
    """Template for a strategy."""

    def reset_state(self) -> None:
        """Reset the state of the strategy to the start of game position.
        
        Since the sandbox execution can start mid-game, we recommend creating a
        function which can be called from __init__ and on_game_event_update (END_GAME).

        Note: In production execution, the game will start from the beginning
        and will not be replayed.
        """
        self.local_book = {Ticker.TEAM_A: {'bids': {}, 'asks': {}}}
        self.best_bid = {Ticker.TEAM_A: 0.0}
        self.best_ask = {Ticker.TEAM_A: 100.0}

        self.score_diff = {Ticker.TEAM_A: 0}
        self.time_remaining = {Ticker.TEAM_A: None}

        self.position = {Ticker.TEAM_A: 0.0}
        self.capital = 100000.0

        self.order_timestamps = deque()
        self.max_orders_per_minute = 30

        self.active_orders = {}
    def __init__(self) -> None:
        """Your initialization code goes here."""
        self.reset_state()


    def _can_place_order(self) -> bool:
        now = time.time()
        while self.order_timestamps and now-self.order_timestamps[0] > 60:
            self.order_timestamps.popleft()
        return len(self.order_timestamps) < self.max_orders_per_minute

    def _record_order(self):
        self.order_timestamps.append(time.time())
    
    def _update_best(self, ticker:Ticker):
        bids = self.local_book[ticker]['bids']
        asks = self.local_book[ticker]['asks']
        self.best_bid[ticker] = max(bids.keys())
        self.best_ask[ticker] = min(asks.keys())
    
    def _log(self, *args):
        #Just for logging if that's possible, might abandon
        print("[Baseline]", *args)



    def on_trade_update(
        self, ticker: Ticker, side: Side, quantity: float, price: float
    ) -> None:
        """Called whenever two orders match. Could be one of your orders, or two other people's orders.
        Parameters
        ----------
        ticker
            Ticker of orders that were matched
        side:
            Side of orders that were matched
        quantity
            Volume traded
        price
            Price that trade was executed at
        """
        self._log(f"Trade: {ticker} {side} {quantity} @ {price}")

    def on_orderbook_update(
        self, ticker: Ticker, side: Side, quantity: float, price: float
    ) -> None:
        """Called whenever the orderbook changes. This could be because of a trade, or because of a new order, or both.
        Parameters
        ----------
        ticker
            Ticker that has an orderbook update
        side
            Which orderbook was updated
        price
            Price of orderbook that has an update
        quantity
            Volume placed into orderbook
        """
        book = self.local_book.setdefault(ticker, {'bids': {}, 'asks': {}})
        if side == Side.BUY:
            if quantity == 0:
                book['bids'].pop(price, None)
            else:
                book['bids'][price] = quantity
        else:
            if quantity == 0:
                book['asks'].pop(price, None)
            else:
                book['asks'][price] = quantity
        self._update_best(ticker)

        self._evaluate_and_trade(ticker)        
    

    def on_account_update(
        self,
        ticker: Ticker,
        side: Side,
        price: float,
        quantity: float,
        capital_remaining: float,
    ) -> None:
        """Called whenever one of your orders is filled.
        Parameters
        ----------
        ticker
            Ticker of order that was fulfilled
        side
            Side of order that was fulfilled
        price
            Price that order was fulfilled at
        quantity
            Volume of order that was fulfilled
        capital_remaining
            Amount of capital after fulfilling order
        """
        if side == Side.BUY:
            self.position[ticker] = self.position.get(ticker, 0.0) + quantity
        else:
            self.position[ticker] = self.position.get(ticker, 0.0) - quantity
        self.capital = capital_remaining
        self._log(f"Account update: pos={self.position[ticker]} capitial={self.capital}")

    def on_game_event_update(self,
                           event_type: str,
                           home_away: str,
                           home_score: int,
                           away_score: int,
                           player_name: Optional[str],
                           substituted_player_name: Optional[str],
                           shot_type: Optional[str],
                           assist_player: Optional[str],
                           rebound_type: Optional[str],
                           coordinate_x: Optional[float],
                           coordinate_y: Optional[float],
                           time_seconds: Optional[float]
        ) -> None:
        """Called whenever a basketball game event occurs.
        Parameters
        ----------
        event_type
            Type of event that occurred
        home_score
            Home team score after event
        away_score
            Away team score after event
        player_name (Optional)
            Player involved in event
        substituted_player_name (Optional)
            Player being substituted out
        shot_type (Optional)
            Type of shot
        assist_player (Optional)
            Player who made the assist
        rebound_type (Optional)
            Type of rebound
        coordinate_x (Optional)
            X coordinate of shot location in feet
        coordinate_y (Optional)
            Y coordinate of shot location in feet
        time_seconds (Optional)
            Game time remaining in seconds
        """

        ticker = Ticker.TEAM_A
        self.score_diff[ticker] = home_score - away_score
        self.time_remaining[ticker] = time_seconds
        self._log(f"Game event {event_type} score {home_score}-{away_score} time {time_seconds}")
        if event_type == "END_GAME":
            self.reset_state()
            return
        self._evaluate_and_trade(ticker)

    def on_orderbook_snapshot(self, ticker: Ticker, bids: list, asks: list) -> None:
        """Called periodically with a complete snapshot of the orderbook.

        This provides the full current state of all bids and asks, useful for 
        verification and algorithms that need the complete market picture.

        Parameters
        ----------
        ticker
            Ticker of the orderbook snapshot (Ticker.TEAM_A)
        bids
            List of (price, quantity) tuples for all current bids, sorted by price descending
        asks  
            List of (price, quantity) tuples for all current asks, sorted by price ascending
        """
        # Reset the state of local books
        book = {'bids': {}, 'asks': {}}
        for price, qty in bids:
            book['bids'][price] = qty
        for price, qty in asks:
            book['asks'][price] = qty
        self.local_book[ticker] = book
        self._update_best(ticker)
    

    #CORE TRADING LOGIC STARTS NEOW
    def _predict_win_prob(self, ticker:Ticker) -> float:
        '''
        z = a + b * score_diff + c*time_remaining
        p = 1/(1+exp(-z))
        Coefficients hardcoded
        '''
        a = 0.0
        b = 0.12
        c = -0.0012
        sd = self.score_diff.get(ticker, 0)
        t = self.time_remaining.get(ticker, 1200.0)
        z = a + b * sd + c*t

        if z > 700:
            return 1.0
        if z < -700:
            return 0.0
        p = 1.0/(1.0 + math.exp(-z))
        return p
    def _evaluate_and_trade(self, ticker:Ticker) -> None:
        if ticker not in self.local_book:
            return
        if not self.local_book[ticker]['bids'] or not self.local_book[ticker]['asks']:
            return
        best_bid = self.best_bid[ticker]
        best_ask = self.best_ask[ticker]
        mid = (best_bid + best_ask)/ 2.0

        p_win = self._predict_win_prob(ticker)
        fair_price = p_win * 100.0

        threshold_dollars = 5.0
        order_size = 10.0

        if not self._can_place_order():
            return
        
        if fair_price > mid + threshold_dollars:
            self._record_order()
            order_id = place_limit_order(Side.BUY, ticker, order_size, best_ask, ioc = True)
            self.active_orders[order_id] = ('BUY', ticker, order_size, best_ask)
            self._log(f"Placed BUY IOC {order_size} @ {best_ask} ( fair {fair_price:.2f} mid {mid:.2f})")
            return
        
        if fair_price < mid - threshold_dollars:
            self._record_order()
            order_id = place_limit_order(Side.SELL, ticker, order_size, best_bid, ioc=True)
            self.active_orders[order_id] = ('SELL', ticker, order_size, best_bid)
            self._log(f"Placed SELL IOC {order_size} @ {best_bid} (fair {fair_price:.2f} mid {mid:.2f})")
            return