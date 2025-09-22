
import math
from enum import Enum
from typing import Optional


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

    win_sensitivity = 25
    trading_edge: 5
    position_size = 10

    def reset_state(self) -> None:
        self.market_price = 50
        self.our_fair_price = 50
        self.position = 0
        self.trading_enabled = True
        print("State is reset")

    def __init__(self) -> None:
        """Your initialization code goes here."""
        self.reset_state()

    def win_probability(self, home_score: int, away_score: int, time_seconds: float):
        if time_seconds <= 0:
            return 1 if home_score > away_score else 0
        score_diff = home_score - away_score
        strenth = (score_diff * self.win_sensitivity) / (time_seconds + 1)
        win_prob = 1 / (1 + math.exp(-strenth))

        return win_prob

    def updatetrade(self, home_score: int, away_score: int, time_seconds: float):
        win_prob = self.win_probability(home_score, away_score, time_seconds)
        self.our_fair_price = win_prob * 100

        buy_threshold = self.market_price + self.trading_edge
        sell_thresold = self.market_price - self.trading_edge

        if self.our_fair_price > buy_threshold:
            quantity_buy = self.position_size - self.position
            if quantity_buy > 0:
                place_market_order(Side.BUY, Ticker.TEAM_A, quantity_buy)
        elif self.our_fair_price < sell_thresold:
            quantity_sell = self.position_size + self.position
            if quantity_sell > 0:
                place_market_order(Side.SELL, Ticker.TEAM_A, quantity_sell)

    def on_trade_update(self, ticker: Ticker, side: Side, quantity: float, price: float) -> None:
        print(
            f"Python Trade update: {ticker} {side} {quantity} shares @ {price}")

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
        pass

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
        print(
            f"{side.name}{quantity} shares @ {price:.2f}. Capital: {capital_remaining:.2f}")
        if side == side.BUY:
            self.position += quantity
        else:
            self.position -= quantity
        print(f"new posotion: {self.position} shares")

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

        print(f"{event_type} {home_score} - {away_score}")

        if time_seconds < 20 and self.trading_enabled:
            self.trading_edge = False

        if event_type == "END_GAME":
            # IMPORTANT: Highly recommended to call reset_state() when the
            # game ends. See reset_state() for more details.
            self.reset_state()
            return
        significant_events = {"SCORE", "MISSED",
                              "FOUL", "TURNOVER", "STEAL", "BLOCK"}
        if event_type in significant_events:
            self.updatetrade(home_score, away_score, time_seconds)
