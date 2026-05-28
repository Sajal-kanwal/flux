'use client';

import { useEffect, useRef, useState, useCallback } from 'react';
import Link from 'next/link';

// ─── Types ──────────────────────────────────────────────────────────────────
interface Prediction {
  direction: 'UP' | 'DOWN' | 'FLAT';
  confidence: number;
  probabilities: { UP: number; DOWN: number; FLAT: number };
  return_forecast_pct: number;
  buffer_fill_pct: number;
  buffer_ready: boolean;
  ticks_received: number;
  latency_ms: number;
  timestamp_ms: number;
  symbol: string;
}

interface Metrics {
  total_predictions: number;
  avg_latency_ms: number;
  predictions_per_second: number;
  direction_counts: { UP: number; DOWN: number; FLAT: number };
  direction_pct: { UP: number; DOWN: number; FLAT: number };
  uptime_seconds: number;
  model_status: { status: string; device: string; buffer_fill_pct: number; input_dim: number; sequence_length: number; ticks_received?: number };
}

// ─── Constants ────────────────────────────────────────────────────────────────
const API = 'http://localhost:8000';
const MAX_HISTORY = 100;

// ─── Helpers ──────────────────────────────────────────────────────────────────
const fmtPct = (n: number) => `${(n * 100).toFixed(1)}%`;
const fmtRawPct = (n: number) => `${n.toFixed(1)}%`;

const fmtTime = (s: number) => {
  const m = Math.floor(s / 60);
  const h = Math.floor(m / 60);
  if (h > 0) return `${h}h ${m % 60}m`;
  if (m > 0) return `${m}m ${Math.floor(s % 60)}s`;
  return `${s.toFixed(0)}s`;
};

// Generate SVG points string for sparkline
function generateSvgPath(data: number[], width = 400, height = 100): string {
  if (data.length < 2) return `M 0 ${height / 2} L ${width} ${height / 2}`;
  const min = Math.min(...data);
  const max = Math.max(...data);
  const range = max - min || 1;
  return data
    .map((v, i) => {
      const x = (i / (data.length - 1)) * width;
      const y = height - 5 - ((v - min) / range) * (height - 10);
      return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
    })
    .join(' ');
}

// ─── Components ─────────────────────────────────────────────────────────────
function Sparkline({ color, points }: { color: string; points: string }) {
  return (
    <div className="sparkline-box">
      <svg viewBox="0 0 400 100" preserveAspectRatio="none" className="w-full h-full">
        <path 
          className="ink-path" 
          d={points} 
          stroke={color} 
        />
      </svg>
    </div>
  );
}

export default function TerminalPage() {
  const [screen, setScreen] = useState<'overview' | 'market' | 'ledger' | 'asset'>('overview');
  const [connected, setConnected] = useState(false);
  const [latest, setLatest] = useState<Prediction | null>(null);
  const [history, setHistory] = useState<Prediction[]>([]);
  const [metrics, setMetrics] = useState<Metrics | null>(null);

  // Sparkline history buffers
  const [upHistory, setUpHistory] = useState<number[]>(new Array(40).fill(0.33));
  const [downHistory, setDownHistory] = useState<number[]>(new Array(40).fill(0.33));
  const [latencyHistory, setLatencyHistory] = useState<number[]>(new Array(40).fill(25.0));

  const esRef = useRef<EventSource | null>(null);

  // Poll metrics every 3s
  useEffect(() => {
    const fetchMetrics = async () => {
      try {
        const res = await fetch(`${API}/metrics`);
        if (res.ok) setMetrics(await res.json());
      } catch {}
    };
    fetchMetrics();
    const id = setInterval(fetchMetrics, 3000);
    return () => clearInterval(id);
  }, []);

  // SSE connection
  const connect = useCallback(() => {
    if (esRef.current) esRef.current.close();

    const es = new EventSource(`${API}/stream`);
    esRef.current = es;

    es.onopen = () => setConnected(true);
    es.onerror = () => {
      setConnected(false);
      setTimeout(connect, 3000);
    };

    es.onmessage = (e) => {
      try {
        const data = JSON.parse(e.data);
        if (data.type === 'heartbeat' || data.type === 'connected') return;

        const pred = data as Prediction;
        setLatest(pred);
        setHistory((h) => [pred, ...h].slice(0, MAX_HISTORY));

        setUpHistory((h) => [...h.slice(-39), pred.probabilities.UP]);
        setDownHistory((h) => [...h.slice(-39), pred.probabilities.DOWN]);
        setLatencyHistory((h) => [...h.slice(-39), pred.latency_ms]);
      } catch {}
    };
  }, []);

  useEffect(() => {
    connect();
    return () => esRef.current?.close();
  }, [connect]);

  // Simulate demo ticks when server is offline
  useEffect(() => {
    if (connected) return;
    const dirs: ('UP' | 'DOWN' | 'FLAT')[] = ['UP', 'DOWN', 'FLAT'];
    const startTime = Date.now();
    const id = setInterval(() => {
      const dir = dirs[Math.floor(Math.random() * 3)];
      const conf = 0.35 + Math.random() * 0.45;
      const demo: Prediction = {
        direction: dir,
        confidence: conf,
        probabilities: { 
          UP: dir === 'UP' ? conf : Math.random() * 0.3, 
          DOWN: dir === 'DOWN' ? conf : Math.random() * 0.3, 
          FLAT: dir === 'FLAT' ? conf : Math.random() * 0.2 
        },
        return_forecast_pct: (Math.random() - 0.5) * 0.02,
        buffer_fill_pct: 100,
        buffer_ready: true,
        ticks_received: 999,
        latency_ms: 15.5 + Math.random() * 35.0,
        timestamp_ms: Date.now(),
        symbol: 'BTCUSDT (DEMO)',
      };
      setLatest(demo);
      setHistory((h) => [demo, ...h].slice(0, MAX_HISTORY));
      setUpHistory((h) => [...h.slice(-39), demo.probabilities.UP]);
      setDownHistory((h) => [...h.slice(-39), demo.probabilities.DOWN]);
      setLatencyHistory((h) => [...h.slice(-39), demo.latency_ms]);

      // Keep stats up to date
      const uptimeSec = (Date.now() - startTime) / 1000;
      setMetrics({
        total_predictions: 100 + Math.floor(uptimeSec),
        avg_latency_ms: 32.5,
        predictions_per_second: 1.0,
        direction_counts: { UP: 33, DOWN: 33, FLAT: 34 },
        direction_pct: { UP: 33.3, DOWN: 33.3, FLAT: 33.4 },
        uptime_seconds: uptimeSec,
        model_status: {
          status: 'ready',
          device: 'cuda',
          input_dim: 92,
          sequence_length: 100,
          ticks_received: 999,
          buffer_fill_pct: 100.0,
        }
      });
    }, 1000);
    return () => clearInterval(id);
  }, [connected]);

  // Handle server reset
  const handleReset = async () => {
    try {
      await fetch(`${API}/reset`, { method: 'POST' });
    } catch {}
  };

  // Safe formatting variables
  const activeSymbol = latest?.symbol ?? 'BTCUSDT';
  const lastUpdateTime = latest ? new Date(latest.timestamp_ms).toLocaleTimeString() : '—';
  
  // Dynamic header message based on current signal
  const getHeaderMessage = (dir: string) => {
    if (dir === 'UP') return 'Mid-price posture is bullish as buying pressure increases.';
    if (dir === 'DOWN') return 'Mid-price posture is bearish due to selling pressure.';
    return 'Mid-price posture is neutral while the model remains fully warmed.';
  };

  // Sparkline paths
  const upPoints = generateSvgPath(upHistory);
  const downPoints = generateSvgPath(downHistory);
  const latencyPoints = generateSvgPath(latencyHistory);

  return (
    <div className="shell h-screen overflow-hidden kyoto-bg">
      
      {/* ── Left Sidebar ── */}
      <aside className="sidebar select-none">
        <Link href="/" className="brand hover:opacity-85 transition-opacity">
          <div className="brand-seal">LOB</div>
          <div>
            <h1>Kyoto Transformer</h1>
            <p>Market Intelligence</p>
          </div>
        </Link>

        <nav className="nav">
          <button 
            className={`nav-btn ${screen === 'overview' ? 'active' : ''}`} 
            onClick={() => setScreen('overview')}
          >
            Overview <small>01</small>
          </button>
          <button 
            className={`nav-btn ${screen === 'market' ? 'active' : ''}`} 
            onClick={() => setScreen('market')}
          >
            Market Watch <small>02</small>
          </button>
          <button 
            className={`nav-btn ${screen === 'ledger' ? 'active' : ''}`} 
            onClick={() => setScreen('ledger')}
          >
            Transactions <small>03</small>
          </button>
          <button 
            className={`nav-btn ${screen === 'asset' ? 'active' : ''}`} 
            onClick={() => setScreen('asset')}
          >
            Asset Detail <small>04</small>
          </button>
        </nav>

        <div className="sidebar-footer">
          <div className="status-card">
            <div className="status-row">
              <span className="label">Stream</span>
              <span className="value">
                <span className={`dot ${connected ? 'bg-[var(--jade)] live-dot' : 'bg-[var(--vermillion)]'}`} />
                {connected ? 'ACTIVE' : 'DEMO'}
              </span>
            </div>
            <div className="status-row">
              <span className="label">Symbol</span>
              <span className="value">{activeSymbol}</span>
            </div>
            <div className="status-row">
              <span className="label">Model</span>
              <span className="value">{metrics?.model_status.status ?? 'ready'}</span>
            </div>
          </div>
        </div>
      </aside>

      {/* ── Right Content Area ── */}
      <main className="main overflow-y-auto">
        
        {/* Header bar */}
        <header className="topbar">
          <div>
            <p className="eyebrow">Transformer Inference Engine</p>
            <p className="top-meta">Local execution at {API}</p>
          </div>
          <div className="flex gap-3 items-center">
            <span className="pill">{activeSymbol.split(' ')[0]} / USDT</span>
            <span className="pill">Updated: {lastUpdateTime}</span>
            <button onClick={handleReset} className="btn-primary select-none">
              Refresh
            </button>
          </div>
        </header>

        {/* ── screen 01: Overview ── */}
        {screen === 'overview' && (
          <>
            <div className="hero-grid">
              
              {/* Signal Block */}
              <section className="panel">
                <div className="signal-stage">
                  <div 
                    className="signal-stamp"
                    style={{ 
                      borderColor: latest ? (latest.direction === 'UP' ? 'var(--jade)' : latest.direction === 'DOWN' ? 'var(--vermillion)' : 'var(--gold)') : 'var(--border)'
                    }}
                  >
                    <div 
                      className="stamp-text" 
                      style={{ 
                        color: latest ? (latest.direction === 'UP' ? 'var(--jade)' : latest.direction === 'DOWN' ? 'var(--vermillion)' : 'var(--gold)') : 'var(--gold)'
                      }}
                    >
                      {latest?.direction ?? '—'}
                    </div>
                  </div>
                  <div>
                    <p className="eyebrow">AI Market Signal</p>
                    <h2>{getHeaderMessage(latest?.direction ?? 'FLAT')}</h2>
                    <p className="mt-3 text-[var(--muted)] leading-relaxed text-xs">
                      Kyoto Transformer architecture blending LOB micro-structure with refined Zen aesthetics.
                      Maintaining high-density Wall-Street metrics with meditative clarity.
                    </p>
                    <div className="grid grid-cols-2 gap-4 mt-8">
                      <div className="stat-box">
                        <span className="stat-label">Confidence</span>
                        <strong 
                          className="stat-value"
                          style={{ color: latest ? (latest.direction === 'UP' ? 'var(--jade)' : latest.direction === 'DOWN' ? 'var(--vermillion)' : 'var(--gold)') : 'var(--fg)' }}
                        >
                          {latest ? fmtPct(latest.confidence) : '—'}
                        </strong>
                        <span className="stat-sub">model certainty</span>
                      </div>
                      <div className="stat-box">
                        <span className="stat-label">Latency</span>
                        <strong className="stat-value text-[var(--gold)]">
                          {latest ? `${latest.latency_ms.toFixed(1)}ms` : '—'}
                        </strong>
                        <span className="stat-sub">last inference</span>
                      </div>
                    </div>
                  </div>
                </div>
              </section>

              {/* Distribution Block */}
              <section className="panel">
                <div className="panel-header">
                  <div>
                    <p className="eyebrow">Distribution</p>
                    <h3>Direction Probabilities</h3>
                  </div>
                  <span className="pill">{lastUpdateTime}</span>
                </div>
                
                <div className="space-y-3">
                  <div className="prob-row">
                    <span className="text-[var(--jade)]">UP</span>
                    <div className="prob-bar">
                      <div className="prob-fill bg-[var(--jade)]" style={{ width: latest ? fmtPct(latest.probabilities.UP) : '33%' }}></div>
                    </div>
                    <span>{latest ? fmtPct(latest.probabilities.UP) : '—'}</span>
                  </div>
                  <div className="prob-row">
                    <span className="text-[var(--gold)]">FLAT</span>
                    <div className="prob-bar">
                      <div className="prob-fill bg-[var(--gold)]" style={{ width: latest ? fmtPct(latest.probabilities.FLAT) : '34%' }}></div>
                    </div>
                    <span>{latest ? fmtPct(latest.probabilities.FLAT) : '—'}</span>
                  </div>
                  <div className="prob-row">
                    <span className="text-[var(--vermillion)]">DOWN</span>
                    <div className="prob-bar">
                      <div className="prob-fill bg-[var(--vermillion)]" style={{ width: latest ? fmtPct(latest.probabilities.DOWN) : '33%' }}></div>
                    </div>
                    <span>{latest ? fmtPct(latest.probabilities.DOWN) : '—'}</span>
                  </div>
                </div>

                <div className="status-card mt-6">
                  <div className="status-row">
                    <span className="label">Buffer</span>
                    <span className="value">{latest ? fmtRawPct(latest.buffer_fill_pct) : '—'}</span>
                  </div>
                  <div className="status-row">
                    <span className="label">Ticks</span>
                    <span className="value">{latest ? latest.ticks_received : '—'}</span>
                  </div>
                  <div className="status-row">
                    <span className="label">Device</span>
                    <span className="value">{metrics?.model_status.device ?? '—'}</span>
                  </div>
                </div>
              </section>
            </div>

            {/* Stats Summary Rows */}
            <div className="stat-grid">
              <div className="stat-box">
                <span className="stat-label">Total Calls</span>
                <strong className="stat-value">{metrics ? metrics.total_predictions.toLocaleString() : '—'}</strong>
                <span className="stat-sub">{metrics ? `${metrics.predictions_per_second.toFixed(1)}/s` : '—'}</span>
              </div>
              <div className="stat-box">
                <span className="stat-label">Avg Latency</span>
                <strong className="stat-value text-[var(--gold)]">{metrics ? `${metrics.avg_latency_ms.toFixed(1)}ms` : '—'}</strong>
                <span className="stat-sub">observability</span>
              </div>
              <div className="stat-box">
                <span className="stat-label">Flat Share</span>
                <strong className="stat-value">{metrics ? fmtRawPct(metrics.direction_pct.FLAT) : '—'}</strong>
                <span className="stat-sub">current run</span>
              </div>
              <div className="stat-box">
                <span className="stat-label">Uptime</span>
                <strong className="stat-value">{metrics ? fmtTime(metrics.uptime_seconds) : '—'}</strong>
                <span className="stat-sub">local api</span>
              </div>
            </div>

            {/* Sparklines Row */}
            <div className="triple-grid">
              <div className="panel">
                <div className="panel-header">
                  <div>
                    <p className="eyebrow">P(UP)</p>
                    <h3>Last 40 ticks</h3>
                  </div>
                  <span className="pill text-[var(--jade)]">{latest ? fmtPct(latest.probabilities.UP) : '—'}</span>
                </div>
                <Sparkline color="var(--jade)" points={upPoints} />
              </div>
              <div className="panel">
                <div className="panel-header">
                  <div>
                    <p className="eyebrow">P(DOWN)</p>
                    <h3>Last 40 ticks</h3>
                  </div>
                  <span className="pill text-[var(--vermillion)]">{latest ? fmtPct(latest.probabilities.DOWN) : '—'}</span>
                </div>
                <Sparkline color="var(--vermillion)" points={downPoints} />
              </div>
              <div className="panel">
                <div className="panel-header">
                  <div>
                    <p className="eyebrow">Latency</p>
                    <h3>Inference timing</h3>
                  </div>
                  <span className="pill text-[var(--gold)]">{latest ? `${latest.latency_ms.toFixed(1)}ms` : '—'}</span>
                </div>
                <Sparkline color="var(--gold)" points={latencyPoints} />
              </div>
            </div>
          </>
        )}

        {/* ── screen 02: Market Watch ── */}
        {screen === 'market' && (
          <section className="panel">
            <div className="panel-header">
              <div>
                <p className="eyebrow">Market Intelligence</p>
                <h2>Active Instrument Stream</h2>
              </div>
              <span className="pill">{connected ? 'Live Feed' : 'Demo Stream'}</span>
            </div>
            <div className="table-container">
              <table className="dense-table">
                <thead>
                  <tr>
                    <th>Asset</th>
                    <th>Name</th>
                    <th>Signal</th>
                    <th>Confidence</th>
                    <th>Forecast</th>
                    <th>Latency</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {latest && (
                    <tr>
                      <td><strong>{latest.symbol}</strong></td>
                      <td>Bitcoin / USDT</td>
                      <td>
                        <span className={`signal-tag ${latest.direction === 'UP' ? 'tag-up' : latest.direction === 'DOWN' ? 'tag-down' : 'tag-flat'}`}>
                          {latest.direction}
                        </span>
                      </td>
                      <td>{fmtPct(latest.confidence)}</td>
                      <td className={latest.return_forecast_pct > 0 ? 'gain' : latest.return_forecast_pct < 0 ? 'loss' : ''}>
                        {latest.return_forecast_pct > 0 ? '+' : ''}{latest.return_forecast_pct.toFixed(4)}%
                      </td>
                      <td className="warn">{latest.latency_ms.toFixed(1)}ms</td>
                      <td>{latest.buffer_ready ? 'Buffer ready ✓' : `Warming up (${latest.buffer_fill_pct.toFixed(0)}%)`}</td>
                    </tr>
                  )}
                  <tr>
                    <td><strong>USDT</strong></td>
                    <td>Tether (Quote)</td>
                    <td><span className="text-[var(--muted)] font-bold">STABLE</span></td>
                    <td>—</td>
                    <td>—</td>
                    <td>—</td>
                    <td>Reference</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </section>
        )}

        {/* ── screen 03: Prediction Ledger ── */}
        {screen === 'ledger' && (
          <section className="panel">
            <div className="panel-header">
              <div>
                <p className="eyebrow">Prediction Ledger</p>
                <h2>Historical Inference Events</h2>
              </div>
              <span className="pill">Last {history.length} ticks</span>
            </div>
            <div className="table-container">
              <table className="dense-table">
                <thead>
                  <tr>
                    <th>Time</th>
                    <th>Symbol</th>
                    <th>Signal</th>
                    <th>Confidence</th>
                    <th>Forecast</th>
                    <th>Latency</th>
                  </tr>
                </thead>
                <tbody>
                  {history.map((h, i) => {
                    const timeStr = new Date(h.timestamp_ms).toLocaleTimeString();
                    return (
                      <tr key={i}>
                        <td>{timeStr}</td>
                        <td><strong>{h.symbol}</strong></td>
                        <td>
                          <span className={`signal-tag ${h.direction === 'UP' ? 'tag-up' : h.direction === 'DOWN' ? 'tag-down' : 'tag-flat'}`}>
                            {h.direction}
                          </span>
                        </td>
                        <td>{fmtPct(h.confidence)}</td>
                        <td className={h.return_forecast_pct > 0 ? 'gain' : h.return_forecast_pct < 0 ? 'loss' : ''}>
                          {h.return_forecast_pct > 0 ? '+' : ''}{h.return_forecast_pct.toFixed(4)}%
                        </td>
                        <td>{h.latency_ms.toFixed(1)}ms</td>
                      </tr>
                    );
                  })}
                  {history.length === 0 && (
                    <tr>
                      <td colSpan={6} className="text-center py-8 text-[var(--muted)]">
                        No predictions logged in buffer yet.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {/* ── screen 04: Asset Detail ── */}
        {screen === 'asset' && (
          <div className="asset-grid">
            <section className="panel">
              <p className="eyebrow">Microstructure Detail</p>
              <h2>{activeSymbol}</h2>
              <p className="mt-2 text-[var(--muted)]">Variable Selection Transformer (VST) Multi-task Analysis</p>
              <div className="grid place-items-center h-[300px]">
                <div 
                  className="signal-stamp" 
                  style={{ 
                    width: '220px', 
                    height: '220px',
                    borderColor: latest ? (latest.direction === 'UP' ? 'var(--jade)' : latest.direction === 'DOWN' ? 'var(--vermillion)' : 'var(--gold)') : 'var(--border)'
                  }}
                >
                  <div 
                    className="stamp-text"
                    style={{ 
                      color: latest ? (latest.direction === 'UP' ? 'var(--jade)' : latest.direction === 'DOWN' ? 'var(--vermillion)' : 'var(--gold)') : 'var(--gold)'
                    }}
                  >
                    {latest?.direction ?? '—'}
                  </div>
                </div>
              </div>
            </section>
            
            <section className="panel">
              <div className="panel-header">
                <div>
                  <p className="eyebrow">Model Configuration</p>
                  <h3>LOB-Transformer (SWA)</h3>
                </div>
                <span className="pill">v1.0.0</span>
              </div>
              <div className="detail-list">
                <div className="detail-item">
                  <span>Status</span>
                  <strong>{metrics?.model_status.status ?? 'ready'}</strong>
                </div>
                <div className="detail-item">
                  <span>Compute Device</span>
                  <strong>{metrics?.model_status.device ?? 'cuda'}</strong>
                </div>
                <div className="detail-item">
                  <span>Input Dimension</span>
                  <strong>{metrics?.model_status.input_dim ?? 92}</strong>
                </div>
                <div className="detail-item">
                  <span>Sequence Depth</span>
                  <strong>{metrics?.model_status.sequence_length ?? 100}</strong>
                </div>
                <div className="detail-item">
                  <span>Ticks Captured</span>
                  <strong>{latest ? latest.ticks_received : '—'}</strong>
                </div>
                <div className="detail-item">
                  <span>Buffer Stability</span>
                  <strong>{latest ? fmtRawPct(latest.buffer_fill_pct) : '—'}</strong>
                </div>
                <div className="detail-item">
                  <span>Latest Forecast</span>
                  <strong className={latest && latest.return_forecast_pct > 0 ? 'gain' : latest && latest.return_forecast_pct < 0 ? 'loss' : ''}>
                    {latest ? `${latest.return_forecast_pct > 0 ? '+' : ''}${latest.return_forecast_pct.toFixed(4)}%` : '—'}
                  </strong>
                </div>
                <div className="detail-item">
                  <span>Inference Path</span>
                  <strong>vsn_multitask_core</strong>
                </div>
              </div>
            </section>
          </div>
        )}

      </main>
    </div>
  );
}
