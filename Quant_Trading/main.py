import json
import math
from enum import Enum
from typing import Optional, List, Dict, Any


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


class Strategy():
    """Template for a strategy."""

    win_sensitivity = 25
    trading_edge= 5
    position_size = 10

    def __init__(self):#, backtester):
        # self.backtester = backtester
        self.reset_state()

    def reset_state(self) -> None:
        self.market_price = 50
        self.our_fair_price = 50
        self.position = 0
        self.trading_enabled = True
        print("State is reset")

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
        # """
        # event_type = event.get("event_type")
        # home_score = event.get("home_score")
        # away_score = event.get("away_score")
        # time_seconds = event.get("time_seconds")

        print(f"{event_type} {home_score} - {away_score}")

        if time_seconds < 20 and self.trading_enabled:
            self.trading_enabled = False

        if event_type == "END_GAME":
            # IMPORTANT: Highly recommended to call reset_state() when the
            # game ends. See reset_state() for more details.
            self.reset_state()
            return
        significant_events = {"SCORE", "MISSED",
                              "FOUL", "TURNOVER", "STEAL", "BLOCK"}
        if event_type in significant_events:
            self.updatetrade(home_score, away_score, time_seconds)


# class Backtester:
#     def __init__(self, game_data_path: str, initial_capital: float = 100000):
#         self.game_data_path = game_data_path
#         self.initial_capital = initial_capital
#         self.capital = initial_capital
#         self.strategy = Strategy(self)
#         self.trade_log = []

#     def place_market_order(self, side: Side, ticker: Ticker, quantity: float):
#         fill_price = self.strategy.our_fair_price

#         if side == Side.BUY:
#             cost = fill_price * quantity
#             self.capital -= cost
#         else:
#             proceeds = fill_price * quantity
#             self.capital += proceeds

#         print(
#             f"Trade Executied.....Side: {side.name}, Qty: {quantity}, Price ${fill_price:.2f}")

#         self.trade_log.append({
#             "side": side.name,
#             "quantitiy": quantity,
#             "price": fill_price,
#             "capital_after_trade": self.capital
#         })

#         self.strategy.on_account_update(
#             ticker, side, fill_price, quantity, self.capital)
#         self.strategy.on_trade_update(ticker, side, quantity, fill_price)

#     def run(self):
#         print(
#             f"Starting backtest with initial capital of ${self.initial_capital:,.2f}")
#         print(f"Loading game data from '{self.game_data_path}'...")
#         with open(self.game_data_path, "r") as f:
#             game_events: List[Dict[str, Any]] = json.load(f)

#         print(f"Processing {len(game_events)} game events")

#         for event in game_events:
#             self.strategy.on_game_event_update(event)

#         final_event = game_events[-1]
#         home_win = final_event["home_score"] > final_event["away_score"]
#         payout_per_share = 100 if home_win else 0

#         print("Backtest complete")
#         print(
#             f"Score: home {final_event["home_score"]} --- away {final_event["away_score"]}")
#         final_position = self.strategy.position

#         position_value = final_position * payout_per_share
#         final_capital = self.capital + position_value

#         pnl = final_capital - self.initial_capital
#         print(f"Final Position: {final_position} shares")
#         print(f"Value of Holdings: ${position_value:,.2f}")
#         print(f"Cash Remaining: ${self.capital:,.2f}")
#         print(f"Final Capital (Cash + Holdings): ${final_capital:,.2f}")
#         print("-------------------------")
#         print(f"Total PnL: ${pnl:,.2f}")
#         print(f"Number of Trades: {len(self.trade_log)}")
#         print("-------------------------")


# if __name__ == "__main__":
#     # Create and run the backtester
#     backtester = Backtester(
#         game_data_path="Quant_Trading/dataset/example-game.json")
#     backtester.run()