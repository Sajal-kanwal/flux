"""
Binance WebSocket Data Collector
=================================
Subscribes to three Binance streams for LOB research:
  1. btcusdt@depth20@100ms  — Partial Book Depth (top 20 bids + asks every 100ms)
  2. btcusdt@aggTrade        — Aggregate trades (real-time)
  3. btcusdt@bookTicker      — Best bid/ask updates (real-time)

API Reference (Binance WebSocket Streams):
  - Base endpoint: wss://stream.binance.com:9443 or wss://stream.binance.com:443
  - Market-data-only endpoint: wss://data-stream.binance.vision (no geo restrictions)
  - Combined streams: /stream?streams=<s1>/<s2>/<s3>
  - Combined payloads wrapped as: {"stream":"<name>", "data":<rawPayload>}
  - Server sends ping every 20s; must respond with pong within 60s
  - Connection valid for 24 hours; auto-disconnect at the 24h mark
  - Max 1024 streams per connection
  - Max 300 connections per 5 min per IP
  - Max 5 incoming messages/sec (SUBSCRIBE, PING, PONG, etc.)

Payload field mappings (from official docs):
  depth20:    {"lastUpdateId": int, "bids": [[price, qty], ...], "asks": [[price, qty], ...]}
  aggTrade:   {"e":"aggTrade", "E":eventTime, "a":tradeId, "p":price, "q":qty, "T":tradeTime, "m":isBuyerMaker}
  bookTicker: {"u":updateId, "s":symbol, "b":bestBidPrice, "B":bestBidQty, "a":bestAskPrice, "A":bestAskQty}
"""

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import websockets

logger = logging.getLogger(__name__)


class BinanceCollector:
    """Asynchronous Binance WebSocket data collector for LOB research.

    Connects to the combined stream endpoint, subscribes to depth, aggTrade,
    and bookTicker streams. Data is stored as Parquet files partitioned by date.

    Supports two connection modes:
      1. URL-based: streams specified in the connection URL (default)
      2. SUBSCRIBE-based: connect first, then send SUBSCRIBE message (more robust)

    Handles the mandatory 24-hour auto-disconnect with exponential-backoff
    reconnection. The `websockets` library automatically responds to server pings.
    """

    # Primary endpoint (global)
    WEBSOCKET_URL = "wss://stream.binance.com:9443"
    # Market-data-only endpoint (no geographic restrictions, no user data)
    WEBSOCKET_URL_VISION = "wss://data-stream.binance.vision"

    RECONNECT_BASE_DELAY = 1.0   # seconds
    RECONNECT_MAX_DELAY = 60.0   # seconds
    MAX_24H_MS = 23 * 3600 * 1000  # Reconnect proactively before 24h cutoff

    def __init__(
        self,
        symbol: str = "btcusdt",
        depth_levels: int = 20,
        raw_dir: str = "data/raw",
        buffer_size: int = 1000,
        use_vision_endpoint: bool = False,
        use_subscribe_method: bool = True,
    ):
        """
        Args:
            symbol: Trading pair (lowercase).
            depth_levels: Order book depth (5, 10, or 20 per Binance API).
            raw_dir: Root directory for Parquet output.
            buffer_size: Flush to disk after this many records per stream.
            use_vision_endpoint: If True, use data-stream.binance.vision
                                 (no geographic restrictions, market data only).
            use_subscribe_method: If True, use dynamic SUBSCRIBE JSON message
                                  after connecting (more robust than URL params).
        """
        self.symbol = symbol.lower()
        self.depth_levels = depth_levels
        self.raw_dir = Path(raw_dir)
        self.buffer_size = buffer_size
        self.use_vision_endpoint = use_vision_endpoint
        self.use_subscribe_method = use_subscribe_method

        # Validate depth_levels (Binance only supports 5, 10, 20)
        if depth_levels not in (5, 10, 20):
            raise ValueError(
                f"depth_levels must be 5, 10, or 20 (got {depth_levels}). "
                "See Binance Partial Book Depth Streams docs."
            )

        # Stream names (all lowercase per Binance requirement)
        self.streams = [
            f"{self.symbol}@depth{depth_levels}@100ms",
            f"{self.symbol}@aggTrade",
            f"{self.symbol}@bookTicker",
        ]

        # Buffers
        self._depth_buffer: list[dict] = []
        self._trade_buffer: list[dict] = []
        self._ticker_buffer: list[dict] = []

        # State
        self._running = False
        self._reconnect_attempts = 0
        self._total_snapshots = 0
        self._total_trades = 0
        self._total_tickers = 0
        self._connection_start_ms = 0

        # Ensure output directory exists
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    @property
    def ws_url(self) -> str:
        """Construct the WebSocket URL."""
        base = self.WEBSOCKET_URL_VISION if self.use_vision_endpoint else self.WEBSOCKET_URL

        if self.use_subscribe_method:
            # Connect to raw /ws endpoint, then SUBSCRIBE dynamically
            return f"{base}/ws"
        else:
            # Combined stream via URL params
            streams_param = "/".join(self.streams)
            return f"{base}/stream?streams={streams_param}"

    async def start(self, duration_seconds: Optional[int] = None):
        """Start collecting data.

        Args:
            duration_seconds: If set, stop after this many seconds.
                              If None, run indefinitely until interrupted.
        """
        self._running = True
        start_time = time.time()

        logger.info(f"Starting Binance LOB collector")
        logger.info(f"  Symbol:   {self.symbol}")
        logger.info(f"  Streams:  {self.streams}")
        logger.info(f"  Endpoint: {'vision (market data)' if self.use_vision_endpoint else 'primary'}")
        logger.info(f"  Method:   {'SUBSCRIBE message' if self.use_subscribe_method else 'URL params'}")
        logger.info(f"  Output:   {self.raw_dir}")
        logger.info(f"  Buffer:   {self.buffer_size} records per flush")
        if duration_seconds:
            logger.info(f"  Duration: {duration_seconds}s")
        else:
            logger.info(f"  Duration: indefinite (Ctrl+C to stop)")

        while self._running:
            try:
                await self._connect_and_collect()
            except websockets.ConnectionClosed as e:
                if not self._running:
                    break
                delay = self._get_reconnect_delay()
                logger.warning(
                    f"Connection closed (code={e.code}, reason='{e.reason}'). "
                    f"Reconnecting in {delay:.1f}s (attempt {self._reconnect_attempts})"
                )
                await asyncio.sleep(delay)
            except (ConnectionError, OSError) as e:
                if not self._running:
                    break
                delay = self._get_reconnect_delay()
                logger.warning(
                    f"Connection error: {e}. "
                    f"Reconnecting in {delay:.1f}s (attempt {self._reconnect_attempts})"
                )
                await asyncio.sleep(delay)
            except Exception as e:
                logger.error(f"Unexpected error: {e}", exc_info=True)
                if not self._running:
                    break
                await asyncio.sleep(5.0)

            # Check duration limit
            if duration_seconds and (time.time() - start_time) >= duration_seconds:
                logger.info(f"Duration limit reached ({duration_seconds}s)")
                break

        # Flush remaining data
        self._flush_all_buffers()
        logger.info(
            f"Collector stopped. Totals: "
            f"{self._total_snapshots} depth snapshots, "
            f"{self._total_trades} trades, "
            f"{self._total_tickers} tickers"
        )

    def stop(self):
        """Signal the collector to stop gracefully."""
        logger.info("Stop signal received — flushing buffers...")
        self._running = False

    async def _connect_and_collect(self):
        """Connect to WebSocket, subscribe to streams, and process messages.

        Binance notes:
          - Server sends ping every 20s; websockets library auto-responds with pong.
          - Connection is disconnected after 24h — we proactively reconnect at ~23h.
          - We set ping_interval=None to NOT send client-initiated pings (server handles it).
          - ping_timeout=60 matches Binance's 60s pong deadline.
        """
        url = self.ws_url
        logger.info(f"Connecting to {url}")

        async with websockets.connect(
            url,
            ping_interval=None,   # Let the server send pings (every 20s per docs)
            ping_timeout=60,      # Binance disconnects if no pong within 60s
            close_timeout=5,
            max_size=2 ** 20,     # 1MB max message size
        ) as ws:
            self._reconnect_attempts = 0
            self._connection_start_ms = int(time.time() * 1000)
            logger.info("Connected successfully")

            # If using SUBSCRIBE method, send subscription message
            if self.use_subscribe_method:
                await self._subscribe(ws)

            async for message in ws:
                if not self._running:
                    break

                self._process_message(message)

                # Proactive reconnect before 24h cutoff
                elapsed_ms = int(time.time() * 1000) - self._connection_start_ms
                if elapsed_ms >= self.MAX_24H_MS:
                    logger.info(
                        f"Approaching 24h connection limit ({elapsed_ms / 3600000:.1f}h). "
                        "Reconnecting proactively..."
                    )
                    break

    async def _subscribe(self, ws):
        """Send SUBSCRIBE message to register for streams.

        Uses the dynamic subscription method from the Binance API:
            {
                "method": "SUBSCRIBE",
                "params": ["btcusdt@depth20@100ms", "btcusdt@aggTrade", "btcusdt@bookTicker"],
                "id": 1
            }

        After subscribing, combined stream mode is enabled so payloads
        are wrapped as {"stream": "...", "data": {...}}.
        """
        subscribe_msg = {
            "method": "SUBSCRIBE",
            "params": self.streams,
            "id": 1,
        }
        await ws.send(json.dumps(subscribe_msg))
        logger.info(f"Sent SUBSCRIBE for {len(self.streams)} streams")

        # Wait for subscription confirmation
        try:
            response = await asyncio.wait_for(ws.recv(), timeout=5.0)
            resp_data = json.loads(response)
            if resp_data.get("result") is None and resp_data.get("id") == 1:
                logger.info("Subscription confirmed successfully")
            else:
                logger.warning(f"Unexpected subscription response: {resp_data}")
        except asyncio.TimeoutError:
            logger.warning("No subscription confirmation received (timeout)")

        # Enable combined stream mode so payloads are wrapped consistently
        set_combined = {
            "method": "SET_PROPERTY",
            "params": ["combined", True],
            "id": 2,
        }
        await ws.send(json.dumps(set_combined))
        logger.debug("Set combined=true for consistent payload wrapping")

        # Read the SET_PROPERTY response
        try:
            response = await asyncio.wait_for(ws.recv(), timeout=5.0)
            resp_data = json.loads(response)
            if resp_data.get("result") is None and resp_data.get("id") == 2:
                logger.debug("SET_PROPERTY confirmed")
        except asyncio.TimeoutError:
            pass

    def _process_message(self, raw_message: str):
        """Parse and route a WebSocket message to the appropriate buffer.

        Combined stream messages are wrapped as:
            {"stream": "<streamName>", "data": <rawPayload>}

        When using SUBSCRIBE on /ws, messages may arrive unwrapped initially
        until SET_PROPERTY combined=true takes effect. We handle both formats.
        """
        try:
            msg = json.loads(raw_message)

            # Handle combined stream wrapper
            if "stream" in msg and "data" in msg:
                stream = msg["stream"]
                data = msg["data"]
            elif "e" in msg:
                # Unwrapped raw stream message (before combined mode kicks in)
                event_type = msg["e"]
                stream = event_type  # Use event type for routing
                data = msg
            elif "lastUpdateId" in msg:
                # Unwrapped depth snapshot (no event type field)
                stream = "depth"
                data = msg
            else:
                # Subscription confirmation or other control message
                return

            recv_time = time.time_ns() // 1_000_000  # ms since epoch

            if "depth" in stream:
                self._process_depth(data, recv_time)
            elif "aggTrade" in stream:
                self._process_trade(data, recv_time)
            elif "bookTicker" in stream:
                self._process_ticker(data, recv_time)

        except json.JSONDecodeError as e:
            logger.debug(f"Failed to parse JSON: {e}")
        except (KeyError, ValueError, TypeError) as e:
            logger.debug(f"Failed to process message: {e}")

    def _process_depth(self, data: dict, recv_time: int):
        """Process a Partial Book Depth snapshot.

        Binance payload (depth20@100ms):
            {
                "lastUpdateId": 160,
                "bids": [["0.0024", "10"], ...],  // [price, qty] strings
                "asks": [["0.0026", "100"], ...]
            }
        """
        bids = data.get("bids", [])
        asks = data.get("asks", [])

        if len(bids) < self.depth_levels or len(asks) < self.depth_levels:
            return

        record = {
            "timestamp": recv_time,
            "last_update_id": data.get("lastUpdateId", 0),
        }

        # Flatten bid/ask levels into columns
        # Binance sends prices and quantities as strings — cast to float
        for i in range(self.depth_levels):
            record[f"bid_price_{i + 1}"] = float(bids[i][0])
            record[f"bid_qty_{i + 1}"] = float(bids[i][1])
            record[f"ask_price_{i + 1}"] = float(asks[i][0])
            record[f"ask_qty_{i + 1}"] = float(asks[i][1])

        self._depth_buffer.append(record)
        self._total_snapshots += 1

        if self._total_snapshots % self.buffer_size == 0:
            logger.info(
                f"Progress: {self._total_snapshots:,} depth snapshots (Just saved to disk!) | "
                f"Trades: {self._total_trades:,} | "
                f"Tickers: {self._total_tickers:,}"
            )

        if len(self._depth_buffer) >= self.buffer_size:
            self._flush_depth_buffer()

    def _process_trade(self, data: dict, recv_time: int):
        """Process an Aggregate Trade message.

        Binance payload (aggTrade):
            {
                "e": "aggTrade",
                "E": 1672515782136,     // Event time (ms)
                "s": "BNBBTC",          // Symbol
                "a": 12345,             // Aggregate trade ID
                "p": "0.001",           // Price (string)
                "q": "100",             // Quantity (string)
                "f": 100,               // First trade ID
                "l": 105,               // Last trade ID
                "T": 1672515782136,     // Trade time (ms)
                "m": true,              // Is the buyer the market maker?
                "M": true               // Ignore
            }
        """
        # Use the exchange event time (E) when available, fall back to recv_time
        event_time = data.get("E", recv_time)

        record = {
            "timestamp": recv_time,
            "event_time": event_time,
            "trade_id": data.get("a", 0),
            "price": float(data.get("p", 0)),
            "quantity": float(data.get("q", 0)),
            "first_trade_id": data.get("f", 0),
            "last_trade_id": data.get("l", 0),
            "trade_time": data.get("T", recv_time),
            "is_buyer_maker": data.get("m", False),
        }
        self._trade_buffer.append(record)
        self._total_trades += 1

        if len(self._trade_buffer) >= self.buffer_size:
            self._flush_trade_buffer()

    def _process_ticker(self, data: dict, recv_time: int):
        """Process a Book Ticker message.

        Binance payload (bookTicker):
            {
                "u": 400900217,         // Order book updateId
                "s": "BNBUSDT",         // Symbol
                "b": "25.35190000",     // Best bid price (string)
                "B": "31.21000000",     // Best bid qty (string)
                "a": "25.36520000",     // Best ask price (string)
                "A": "40.66000000"      // Best ask qty (string)
            }
        """
        record = {
            "timestamp": recv_time,
            "update_id": data.get("u", 0),
            "best_bid_price": float(data.get("b", 0)),
            "best_bid_qty": float(data.get("B", 0)),
            "best_ask_price": float(data.get("a", 0)),
            "best_ask_qty": float(data.get("A", 0)),
        }
        self._ticker_buffer.append(record)
        self._total_tickers += 1

        if len(self._ticker_buffer) >= self.buffer_size:
            self._flush_ticker_buffer()

    # ========== Buffer Flushing ==========

    def _flush_depth_buffer(self):
        """Write depth buffer to Parquet."""
        if not self._depth_buffer:
            return
        df = pd.DataFrame(self._depth_buffer)
        self._write_parquet(df, "depth")
        self._depth_buffer.clear()

    def _flush_trade_buffer(self):
        """Write trade buffer to Parquet."""
        if not self._trade_buffer:
            return
        df = pd.DataFrame(self._trade_buffer)
        self._write_parquet(df, "trades")
        self._trade_buffer.clear()

    def _flush_ticker_buffer(self):
        """Write ticker buffer to Parquet."""
        if not self._ticker_buffer:
            return
        df = pd.DataFrame(self._ticker_buffer)
        self._write_parquet(df, "ticker")
        self._ticker_buffer.clear()

    def _flush_all_buffers(self):
        """Flush all buffers to disk."""
        self._flush_depth_buffer()
        self._flush_trade_buffer()
        self._flush_ticker_buffer()

    def _write_parquet(self, df: pd.DataFrame, stream_type: str):
        """Write a DataFrame to a Parquet file, partitioned by date."""
        if df.empty:
            return

        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        out_dir = self.raw_dir / stream_type / f"date={date_str}"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Use timestamp-based filename to avoid collisions
        ts = int(time.time() * 1000)
        filepath = out_dir / f"{stream_type}_{ts}.parquet"

        table = pa.Table.from_pandas(df)
        pq.write_table(table, filepath, compression="snappy")
        logger.debug(f"Wrote {len(df)} {stream_type} rows to {filepath}")

    # ========== Reconnection ==========

    def _get_reconnect_delay(self) -> float:
        """Exponential backoff for reconnection (capped at 60s)."""
        self._reconnect_attempts += 1
        delay = min(
            self.RECONNECT_BASE_DELAY * (2 ** (self._reconnect_attempts - 1)),
            self.RECONNECT_MAX_DELAY,
        )
        return delay


# ========== Entry Points ==========

async def run_collector(
    symbol: str = "btcusdt",
    depth_levels: int = 20,
    raw_dir: str = "data/raw",
    buffer_size: int = 1000,
    duration_seconds: Optional[int] = None,
    use_vision_endpoint: bool = False,
):
    """Convenience function to run the collector.

    Args:
        symbol: Trading pair (lowercase).
        depth_levels: 5, 10, or 20.
        raw_dir: Output directory for Parquet files.
        buffer_size: Records per Parquet flush.
        duration_seconds: Stop after N seconds (None = indefinite).
        use_vision_endpoint: Use data-stream.binance.vision (no geo restrictions).
    """
    collector = BinanceCollector(
        symbol=symbol,
        depth_levels=depth_levels,
        raw_dir=raw_dir,
        buffer_size=buffer_size,
        use_vision_endpoint=use_vision_endpoint,
    )
    try:
        await collector.start(duration_seconds=duration_seconds)
    except KeyboardInterrupt:
        collector.stop()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Binance WebSocket LOB Data Collector"
    )
    parser.add_argument(
        "--symbol", default="btcusdt", help="Trading pair (default: btcusdt)"
    )
    parser.add_argument(
        "--depth", type=int, default=20, choices=[5, 10, 20],
        help="Order book depth levels (default: 20)"
    )
    parser.add_argument(
        "--output", default="data/raw", help="Output directory (default: data/raw)"
    )
    parser.add_argument(
        "--buffer", type=int, default=1000,
        help="Records per Parquet flush (default: 1000)"
    )
    parser.add_argument(
        "--duration", type=int, default=None,
        help="Collection duration in seconds (default: indefinite)"
    )
    parser.add_argument(
        "--vision", action="store_true",
        help="Use data-stream.binance.vision endpoint (no geographic restrictions)"
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    asyncio.run(
        run_collector(
            symbol=args.symbol,
            depth_levels=args.depth,
            raw_dir=args.output,
            buffer_size=args.buffer,
            duration_seconds=args.duration,
            use_vision_endpoint=args.vision,
        )
    )
