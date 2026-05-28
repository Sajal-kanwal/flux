'use client';

import { useEffect, useState, useCallback, useRef } from 'react';
import Link from 'next/link';

// ─── Types ──────────────────────────────────────────────────────────────────
interface Prediction {
  direction: 'UP' | 'DOWN' | 'FLAT';
  confidence: number;
  latency_ms: number;
  timestamp_ms: number;
  symbol: string;
}

// ─── Constants ────────────────────────────────────────────────────────────────
const API = 'http://localhost:8000';

const fmtPct = (n: number) => `${(n * 100).toFixed(1)}%`;
const fmtTime = (s: number) => {
  const m = Math.floor(s / 60);
  const h = Math.floor(m / 60);
  if (h > 0) return `${h}h ${m % 60}m`;
  if (m > 0) return `${m}m ${Math.floor(s % 60)}s`;
  return `${s.toFixed(0)}s`;
};

export default function LandingPage() {
  const [connected, setConnected] = useState(false);
  const [latest, setLatest] = useState<Prediction | null>(null);
  const [uptime, setUptime] = useState<number>(0);
  const esRef = useRef<EventSource | null>(null);

  // Poll metrics for uptime
  useEffect(() => {
    const fetchMetrics = async () => {
      try {
        const res = await fetch(`${API}/metrics`);
        if (res.ok) {
          const data = await res.json();
          setUptime(data.uptime_seconds);
        }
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
    let startTime = Date.now();
    const id = setInterval(() => {
      const dir = dirs[Math.floor(Math.random() * 3)];
      const conf = 0.35 + Math.random() * 0.45;
      const demo: Prediction = {
        direction: dir,
        confidence: conf,
        latency_ms: 15.5 + Math.random() * 35.0,
        timestamp_ms: Date.now(),
        symbol: 'BTCUSDT (DEMO)',
      };
      setLatest(demo);
      setUptime((Date.now() - startTime) / 1000);
    }, 1000);
    return () => clearInterval(id);
  }, [connected]);

  const signalColor = (d: string) => {
    if (d === 'UP') return 'var(--jade)';
    if (d === 'DOWN') return 'var(--vermillion)';
    return 'var(--gold)';
  };

  const signalBg = (d: string) => {
    if (d === 'UP') return 'var(--jade-soft)';
    if (d === 'DOWN') return 'var(--vermillion-soft)';
    return 'var(--gold-soft)';
  };

  return (
    <main className="landing-container kyoto-bg">
      <div className="card">
        {/* Header section with status indicator */}
        <div className="absolute top-4 right-4 flex items-center gap-1.5 select-none">
          <span 
            className={`w-1.5 h-1.5 rounded-full ${connected ? 'bg-[var(--jade)] live-dot' : 'bg-[var(--vermillion)]'}`}
          />
          <span className="text-[9px] font-mono text-[var(--fg)] font-semibold tracking-wider uppercase">
            {connected ? 'LIVE' : 'DEMO'}
          </span>
        </div>

        <p className="eyebrow">Market Intelligence</p>
        
        {/* Circular Seal */}
        <div 
          className="seal transition-all duration-300"
          style={{ 
            background: `radial-gradient(circle, ${latest ? signalBg(latest.direction) : 'var(--gold-soft)'} 0%, transparent 70%)`,
            color: latest ? signalColor(latest.direction) : 'var(--gold)',
            borderColor: latest ? signalColor(latest.direction) : 'var(--border)'
          }}
        >
          <span>{latest ? latest.direction : '—'}</span>
        </div>

        {/* Symbol */}
        <h1 className="text-[28px] font-display font-medium mb-2 text-[var(--fg)]">
          {latest ? latest.symbol.split(' ')[0] : 'BTCUSDT'}
        </h1>
        
        {/* Meta / Confidence */}
        <p className="meta">
          Confidence: {latest ? fmtPct(latest.confidence) : '—'}
        </p>
        
        {/* Stats Grid */}
        <div className="stats">
          <div className="stat">
            <div className="stat-label-landing">Latency</div>
            <div className="stat-value-landing">
              {latest ? `${latest.latency_ms.toFixed(1)}ms` : '—'}
            </div>
          </div>
          <div className="stat border-l border-[var(--border)]">
            <div className="stat-label-landing">Uptime</div>
            <div className="stat-value-landing">
              {fmtTime(uptime)}
            </div>
          </div>
        </div>

        {/* Footer Link */}
        <div className="link">
          <Link href="/terminal">
            Open Kyoto Terminal →
          </Link>
        </div>

      </div>
    </main>

  );
}
