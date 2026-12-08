import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  GitBranch,
  Layers,
  PiggyBank,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Zap,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const API_BASE_URL = "http://127.0.0.1:8000";

const BASELINE_LABELS = {
  always_strong: "Always Strong",
  always_small: "Always Small",
  plain_router: "Plain Router",
  cascade: "Cascade",
  neuroroute: "NeuroRoute",
};

const TIER_COLORS = {
  small: "#22C55E",
  medium: "#F59E0B",
  strong: "#4FDBC8",
};

function formatPct(value, digits = 2) {
  return `${(Number(value || 0) * 100).toFixed(digits)}%`;
}

export default function App() {
  const [metrics, setMetrics] = useState(null);
  const [recent, setRecent] = useState([]);
  const [error, setError] = useState("");
  const [slaSlider, setSlaSlider] = useState(0.02);
  const [isTriggeringDrift, setIsTriggeringDrift] = useState(false);
  const [isResetting, setIsResetting] = useState(false);

  const fetchDashboard = useCallback(async () => {
    try {
      const [metricsRes, recentRes] = await Promise.all([
        fetch(`${API_BASE_URL}/metrics`),
        fetch(`${API_BASE_URL}/recent`),
      ]);
      if (!metricsRes.ok || !recentRes.ok) {
        throw new Error(`Backend returned HTTP ${metricsRes.status}/${recentRes.status}`);
      }
      const [metricsJson, recentJson] = await Promise.all([
        metricsRes.json(),
        recentRes.json(),
      ]);
      setMetrics(metricsJson);
      setRecent(Array.isArray(recentJson) ? recentJson : []);
      if (typeof metricsJson.sla === "number") {
        setSlaSlider(metricsJson.sla);
      }
      setError("");
    } catch (err) {
      setError(
        `Backend unreachable at ${API_BASE_URL}. Start the FastAPI server with: python -m uvicorn src.api:app --port 8000 (${err.message})`
      );
    }
  }, []);

  useEffect(() => {
    fetchDashboard();
    const timer = setInterval(fetchDashboard, 2000);
    return () => clearInterval(timer);
  }, [fetchDashboard]);

  const handleTriggerDrift = async () => {
    setIsTriggeringDrift(true);
    try {
      const res = await fetch(`${API_BASE_URL}/simulate/drift`, { method: "POST" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      await fetchDashboard();
    } catch (err) {
      setError(`Failed to trigger drift simulation: ${err.message}`);
    } finally {
      setIsTriggeringDrift(false);
    }
  };

  const handleSlaChange = async (newValue) => {
    const clamped = Math.max(0.005, Math.min(0.1, Number(newValue)));
    setSlaSlider(clamped);
    try {
      const res = await fetch(`${API_BASE_URL}/sla`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sla: clamped }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      await fetchDashboard();
    } catch (err) {
      setError(`Failed to update SLA: ${err.message}`);
    }
  };

  const handleReset = async () => {
    setIsResetting(true);
    try {
      const res = await fetch(`${API_BASE_URL}/reset`, { method: "POST" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      await fetchDashboard();
    } catch (err) {
      setError(`Failed to reset metrics: ${err.message}`);
    } finally {
      setIsResetting(false);
    }
  };

  const slaPct = ((metrics?.sla ?? slaSlider) * 100);
  const boundPct = ((metrics?.regret_upper_bound ?? 0) * 100);
  const marginPct = slaPct - boundPct;

  const boundSeries = useMemo(() => {
    const arr = metrics?.bound_history ?? [];
    return arr.map((val, idx) => ({
      step: idx + 1,
      boundPct: Number((val * 100).toFixed(3)),
    }));
  }, [metrics]);

  const tauSeries = useMemo(() => {
    const arr = metrics?.tau_history ?? [];
    return arr.map((val, idx) => ({
      step: idx + 1,
      tau: Number(val.toFixed(4)),
    }));
  }, [metrics]);

  const tierData = useMemo(() => {
    const counts = metrics?.tier_counts ?? { small: 0, medium: 0, strong: 0 };
    const total = Math.max(1, counts.small + counts.medium + counts.strong);
    return [
      {
        key: "small",
        name: "Small",
        value: counts.small,
        pct: ((counts.small / total) * 100).toFixed(1),
        color: TIER_COLORS.small,
      },
      {
        key: "medium",
        name: "Medium",
        value: counts.medium,
        pct: ((counts.medium / total) * 100).toFixed(1),
        color: TIER_COLORS.medium,
      },
      {
        key: "strong",
        name: "Strong",
        value: counts.strong,
        pct: ((counts.strong / total) * 100).toFixed(1),
        color: TIER_COLORS.strong,
      },
    ];
  }, [metrics]);

  const baselineData = useMemo(() => {
    const raw = metrics?.baselines ?? {};
    return Object.entries(BASELINE_LABELS).map(([key, label]) => ({
      key,
      name: label,
      cost: Number((raw[key]?.cost ?? 0).toFixed(3)),
      accuracy: Number((raw[key]?.accuracy ?? 0).toFixed(1)),
      highlight: key === "neuroroute",
    }));
  }, [metrics]);

  const smallPct = tierData[0]?.pct ?? "0.0";
  const regretCountInFeed = recent.filter((r) => r.regret).length;
  const isConnected = !error && metrics !== null;
  const isDrift = Boolean(metrics?.drift_active);
  const isRealMode = (metrics?.data_mode ?? "").includes("REAL");

  return (
    <div className="page-shell">
      {error && (
        <div className="error-banner" role="alert">
          <AlertTriangle size={18} />
          <span>{error}</span>
        </div>
      )}

      {/* Top Bar */}
      <header className="topbar">
        <div className="topbar-left">
          <div className="brand-mark">
            <GitBranch size={20} />
          </div>
          <h1 className="font-display brand-title">NeuroRoute</h1>
          <div className="divider" />

          <span className="pill pill-sla tabular-nums" role="status">
            <ShieldCheck size={15} color="#4FDBC8" />
            Max quality loss: {slaPct.toFixed(1)}%
          </span>

          <span
            className={`pill ${
              !isConnected ? "pill-offline" : isDrift ? "pill-drift" : "pill-live"
            }`}
            role="status"
          >
            <span
              className={`dot ${
                !isConnected ? "dot-offline" : isDrift ? "dot-drift" : "dot-live"
              }`}
            />
            {!isConnected ? "Offline" : isDrift ? "Live (Drift)" : "Live"}
          </span>

          <span
            className={`pill font-mono ${isRealMode ? "pill-mode-real" : "pill-mode-sim"}`}
          >
            {metrics?.data_mode ?? "SIMULATED"}
          </span>
        </div>

        <div className="topbar-controls">
          <label className="sla-slider-box">
            <span className="sla-slider-label tabular-nums">
              SLA {(slaSlider * 100).toFixed(1)}%
            </span>
            <input
              type="range"
              min="0.005"
              max="0.10"
              step="0.005"
              value={slaSlider}
              onChange={(e) => handleSlaChange(e.target.value)}
              className="sla-range"
              aria-label="Max quality loss SLA slider"
            />
          </label>

          <button
            type="button"
            className="btn btn-primary"
            onClick={handleTriggerDrift}
            disabled={isTriggeringDrift || !isConnected}
          >
            <Zap size={16} />
            {isDrift ? "Drift active (~30s)" : "Simulate hard queries (drift)"}
          </button>

          <button
            type="button"
            className="btn btn-secondary"
            onClick={handleReset}
            disabled={isResetting || !isConnected}
            title="Reset all simulated counters and history"
          >
            <RotateCcw size={15} />
            Reset
          </button>
        </div>
      </header>

      {/* 4 Stat Cards */}
      <section className="kpi-grid" aria-label="Key routing metrics">
        <article className="card kpi-card">
          <div className="kpi-head">
            <span>Cost saved</span>
            <PiggyBank size={18} color="#4FDBC8" />
          </div>
          <div className="kpi-row">
            <span className="font-display kpi-value tabular-nums">
              {metrics ? `${metrics.cost_saved_pct.toFixed(1)}%` : "--"}
            </span>
            <span className="kpi-sub" style={{ color: "#22C55E" }}>
              vs always-strong
            </span>
          </div>
        </article>

        <article className="card kpi-card">
          <div className="kpi-head">
            <span>Queries routed</span>
            <Layers size={18} color="#4FDBC8" />
          </div>
          <div className="kpi-row">
            <span className="font-display kpi-value tabular-nums">
              {metrics ? metrics.queries.toLocaleString() : "--"}
            </span>
            <span className="kpi-sub font-mono tabular-nums">
              {metrics
                ? `p50 ${metrics.latency_p50.toFixed(2)}s · p95 ${metrics.latency_p95.toFixed(2)}s`
                : "--"}
            </span>
          </div>
        </article>

        <article className="card kpi-card">
          <div className="kpi-head">
            <span>Audited answers</span>
            <CheckCircle2 size={18} color="#4FDBC8" />
          </div>
          <div className="kpi-row">
            <span className="font-display kpi-value tabular-nums">
              {metrics ? metrics.audited.toLocaleString() : "--"}
            </span>
            <span className="kpi-sub" style={{ color: "#4FDBC8" }}>
              5% shadow sample
            </span>
          </div>
        </article>

        <article className="card kpi-card">
          <div className="kpi-head">
            <span>Current threshold (tau)</span>
            <SlidersHorizontal size={18} color="#4FDBC8" />
          </div>
          <div className="kpi-row">
            <span className="font-display kpi-value tabular-nums">
              {metrics ? metrics.tau.toFixed(3) : "--"}
            </span>
            <span className="kpi-sub">
              {isDrift ? "adapting to drift" : "auto-calibrated"}
            </span>
          </div>
        </article>
      </section>

      {/* Primary Telemetry Row */}
      <section className="telemetry-grid" aria-label="Quality loss and routing telemetry">
        {/* Big Chart: Quality loss vs SLA */}
        <article className="card" style={{ display: "flex", flexDirection: "column" }}>
          <div className="card-header">
            <div>
              <h2 className="font-display card-title">Quality loss vs SLA</h2>
              <p className="card-subtitle">
                Wilson regret upper bound (%) against {slaPct.toFixed(1)}% max quality loss limit
              </p>
            </div>
            <div className="legend-row">
              <span className="legend-item">
                <span
                  style={{
                    width: 12,
                    height: 3,
                    background: "#4FDBC8",
                    display: "inline-block",
                    borderRadius: 2,
                  }}
                />
                Upper bound (%)
              </span>
              <span className="legend-item" style={{ color: "#FECACA" }}>
                <span
                  style={{
                    width: 16,
                    borderTop: "2px dashed #EF4444",
                    display: "inline-block",
                  }}
                />
                SLA ({slaPct.toFixed(1)}%)
              </span>
            </div>
          </div>

          <div style={{ width: "100%", height: 290 }}>
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={boundSeries} margin={{ top: 12, right: 16, left: 0, bottom: 4 }}>
                <defs>
                  <linearGradient id="boundGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#4FDBC8" stopOpacity={0.32} />
                    <stop offset="95%" stopColor="#4FDBC8" stopOpacity={0.0} />
                  </linearGradient>
                </defs>
                <CartesianGrid stroke="#3C4947" strokeOpacity={0.4} vertical={false} />
                <XAxis
                  dataKey="step"
                  stroke="#859490"
                  tick={{ fontSize: 11, fontFamily: "Source Code Pro" }}
                  tickLine={false}
                />
                <YAxis
                  stroke="#859490"
                  tick={{ fontSize: 11, fontFamily: "Source Code Pro" }}
                  tickFormatter={(v) => `${v.toFixed(1)}%`}
                  domain={[0, (dataMax) => Math.max(slaPct * 1.4, dataMax * 1.15, 3)]}
                  tickLine={false}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#161D1B",
                    border: "1px solid #3C4947",
                    borderRadius: 10,
                    color: "#DDE4E1",
                    fontSize: 12,
                  }}
                  formatter={(value) => [`${Number(value).toFixed(2)}%`, "Upper bound"]}
                  labelFormatter={(lbl) => `Update #${lbl}`}
                />
                <ReferenceLine
                  y={slaPct}
                  stroke="#EF4444"
                  strokeDasharray="6 4"
                  strokeWidth={2}
                  label={{
                    value: `SLA ${slaPct.toFixed(1)}%`,
                    position: "insideTopRight",
                    fill: "#FECACA",
                    fontSize: 11,
                    fontWeight: 600,
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="boundPct"
                  stroke="#4FDBC8"
                  strokeWidth={2.5}
                  fill="url(#boundGrad)"
                  isAnimationActive={false}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>

          <div className="chart-footer">
            <span>
              Current upper bound:{" "}
              <strong
                className="font-mono tabular-nums"
                style={{ color: marginPct >= 0 ? "#22C55E" : "#EF4444" }}
              >
                {boundPct.toFixed(2)}%
              </strong>{" "}
              ({marginPct >= 0 ? `${marginPct.toFixed(2)}% below SLA` : `${Math.abs(marginPct).toFixed(2)}% above SLA`})
            </span>
            <span className="font-mono tabular-nums">
              Empirical regret: {metrics ? formatPct(metrics.regret_rate, 2) : "--"}
            </span>
          </div>
        </article>

        {/* Right Column: Tau over time + Tier Donut */}
        <div className="right-stack">
          <article className="card">
            <div className="card-header" style={{ marginBottom: 8 }}>
              <div>
                <h2 className="font-display card-title">Threshold (tau) over time</h2>
                <p className="card-subtitle">Confidence cutoff adapted from audits</p>
              </div>
              <span
                className="font-mono tabular-nums"
                style={{
                  background: "#252B2A",
                  color: "#4FDBC8",
                  padding: "4px 10px",
                  borderRadius: 8,
                  fontSize: 13,
                  fontWeight: 600,
                }}
              >
                {metrics ? metrics.tau.toFixed(3) : "--"}
              </span>
            </div>

            <div style={{ width: "100%", height: 130 }}>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={tauSeries} margin={{ top: 8, right: 8, left: -12, bottom: 0 }}>
                  <CartesianGrid stroke="#3C4947" strokeOpacity={0.35} vertical={false} />
                  <XAxis dataKey="step" hide />
                  <YAxis
                    domain={[0.5, 1.0]}
                    stroke="#859490"
                    tick={{ fontSize: 10, fontFamily: "Source Code Pro" }}
                    tickLine={false}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#161D1B",
                      border: "1px solid #3C4947",
                      borderRadius: 10,
                      color: "#DDE4E1",
                      fontSize: 12,
                    }}
                    formatter={(value) => [Number(value).toFixed(3), "tau"]}
                    labelFormatter={(lbl) => `Update #${lbl}`}
                  />
                  <Line
                    type="monotone"
                    dataKey="tau"
                    stroke="#4FDBC8"
                    strokeWidth={2.5}
                    dot={false}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </article>

          <article className="card" style={{ flex: 1 }}>
            <div className="card-header" style={{ marginBottom: 8 }}>
              <div>
                <h2 className="font-display card-title">Where queries went</h2>
                <p className="card-subtitle">Distribution across model tiers</p>
              </div>
            </div>

            <div className="donut-wrap">
              <div className="donut-box">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={tierData}
                      dataKey="value"
                      nameKey="name"
                      cx="50%"
                      cy="50%"
                      innerRadius={44}
                      outerRadius={64}
                      paddingAngle={2}
                      stroke="none"
                      isAnimationActive={false}
                    >
                      {tierData.map((entry) => (
                        <Cell key={entry.key} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#161D1B",
                        border: "1px solid #3C4947",
                        borderRadius: 10,
                        color: "#DDE4E1",
                        fontSize: 12,
                      }}
                    />
                  </PieChart>
                </ResponsiveContainer>
                <div className="donut-center">
                  <span className="font-display tabular-nums" style={{ fontSize: 19, fontWeight: 700 }}>
                    {smallPct}%
                  </span>
                  <span style={{ fontSize: 11, color: "#859490", fontWeight: 600 }}>Small</span>
                </div>
              </div>

              <div className="donut-legend">
                {tierData.map((t) => (
                  <div className="donut-legend-row" key={t.key}>
                    <span className="legend-item">
                      <span
                        className="dot"
                        style={{ backgroundColor: t.color, width: 10, height: 10 }}
                      />
                      <span>{t.name}</span>
                    </span>
                    <span className="font-mono tabular-nums" style={{ color: "#DDE4E1" }}>
                      {t.pct}%{" "}
                      <span style={{ color: "#859490", fontSize: 11 }}>
                        ({t.value.toLocaleString()})
                      </span>
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </article>
        </div>
      </section>

      {/* NeuroRoute vs Baselines Bar Chart */}
      <section className="card" aria-label="NeuroRoute vs baselines comparison">
        <div className="card-header">
          <div>
            <h2 className="font-display card-title">NeuroRoute vs baselines</h2>
            <p className="card-subtitle">
              Cost per 1k queries ($) and accuracy relative to always-strong (%)
            </p>
          </div>
          <div className="legend-row">
            <span className="legend-item">
              <Activity size={14} color="#4FDBC8" />
              Same simulated query stream
            </span>
          </div>
        </div>

        <div className="baselines-wrap">
          <div style={{ width: "100%", height: 220 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={baselineData} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                <CartesianGrid stroke="#3C4947" strokeOpacity={0.4} vertical={false} />
                <XAxis
                  dataKey="name"
                  stroke="#BBCAC6"
                  tick={{ fontSize: 11 }}
                  tickLine={false}
                />
                <YAxis
                  yAxisId="acc"
                  orientation="left"
                  domain={[0, 100]}
                  stroke="#4FDBC8"
                  tick={{ fontSize: 11, fontFamily: "Source Code Pro" }}
                  tickFormatter={(v) => `${v}%`}
                  tickLine={false}
                />
                <YAxis
                  yAxisId="cost"
                  orientation="right"
                  stroke="#859490"
                  tick={{ fontSize: 11, fontFamily: "Source Code Pro" }}
                  tickFormatter={(v) => `$${v.toFixed(2)}`}
                  tickLine={false}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#161D1B",
                    border: "1px solid #3C4947",
                    borderRadius: 10,
                    color: "#DDE4E1",
                    fontSize: 12,
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar
                  yAxisId="acc"
                  dataKey="accuracy"
                  name="Accuracy (%)"
                  fill="#4FDBC8"
                  radius={[6, 6, 0, 0]}
                  isAnimationActive={false}
                />
                <Bar
                  yAxisId="cost"
                  dataKey="cost"
                  name="Cost ($ / 1k)"
                  fill="#859490"
                  radius={[6, 6, 0, 0]}
                  isAnimationActive={false}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="baselines-cards">
            {baselineData.map((item) => (
              <div
                key={item.key}
                className={`baseline-mini ${item.highlight ? "active" : ""}`}
              >
                <div
                  style={{
                    fontSize: 12,
                    fontWeight: 700,
                    color: item.highlight ? "#4FDBC8" : "#DDE4E1",
                  }}
                >
                  {item.name}
                </div>
                <div>
                  <div style={{ fontSize: 11, color: "#859490" }}>Accuracy</div>
                  <div className="font-mono tabular-nums" style={{ fontSize: 15, fontWeight: 600 }}>
                    {item.accuracy.toFixed(1)}%
                  </div>
                </div>
                <div>
                  <div style={{ fontSize: 11, color: "#859490" }}>Cost / 1k</div>
                  <div className="font-mono tabular-nums" style={{ fontSize: 14, color: "#BBCAC6" }}>
                    ${item.cost.toFixed(3)}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Small Net Savings & Audit Overhead Card */}
        <div
          style={{
            marginTop: 14,
            paddingTop: 14,
            borderTop: "1px solid #3C4947",
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 16,
          }}
        >
          <div style={{ display: "flex", flexWrap: "wrap", gap: 24, alignItems: "center" }}>
            <div>
              <div style={{ fontSize: 11, color: "#859490", fontWeight: 600 }}>
                Net savings (after audit)
              </div>
              <div
                className="font-mono tabular-nums"
                style={{ fontSize: 18, fontWeight: 700, color: "#22C55E" }}
              >
                {metrics ? `$${Number(metrics.net_savings ?? 0).toFixed(4)}` : "--"}
              </div>
            </div>
            <div>
              <div style={{ fontSize: 11, color: "#859490", fontWeight: 600 }}>
                Audit overhead cost
              </div>
              <div
                className="font-mono tabular-nums"
                style={{ fontSize: 18, fontWeight: 700, color: "#F59E0B" }}
              >
                {metrics ? `$${Number(metrics.audit_overhead_cost ?? 0).toFixed(4)}` : "--"}
              </div>
            </div>
            <div>
              <div style={{ fontSize: 11, color: "#859490", fontWeight: 600 }}>
                SLA violation rate
              </div>
              <div
                className="font-mono tabular-nums"
                style={{ fontSize: 18, fontWeight: 700, color: "#DDE4E1" }}
              >
                {metrics ? formatPct(metrics.sla_violation_rate ?? 0, 2) : "--"}
              </div>
            </div>
          </div>
          <span style={{ fontSize: 12, color: "#859490" }}>
            {metrics?.prices_note ?? "Prices are simulated reference rates per 1M tokens."}
          </span>
        </div>
      </section>

      {/* Live Feed Table */}
      <section className="card table-card" aria-label="Live request feed">
        <div className="table-head-bar">
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <h2 className="font-display card-title">Live feed</h2>
            <span className="pill pill-sla tabular-nums">Last 20 requests</span>
          </div>
          <span className="font-mono tabular-nums" style={{ fontSize: 12, color: "#BBCAC6" }}>
            {regretCountInFeed} regret {regretCountInFeed === 1 ? "event" : "events"} in window
          </span>
        </div>

        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th style={{ width: "48%" }}>Query</th>
                <th>Model tier</th>
                <th className="text-right">Latency</th>
                <th className="text-right">Tokens</th>
                <th className="text-right">Cost</th>
                <th className="text-right">Audit &amp; Regret</th>
              </tr>
            </thead>
            <tbody>
              {recent.length === 0 ? (
                <tr>
                  <td colSpan={6} style={{ textAlign: "center", color: "#859490", padding: 24 }}>
                    Waiting for live routed queries...
                  </td>
                </tr>
              ) : (
                recent.map((row) => (
                  <tr key={row.id}>
                    <td>{row.query}</td>
                    <td>
                      <span className={`chip chip-${row.tier}`}>
                        {row.tier.charAt(0).toUpperCase() + row.tier.slice(1)}
                      </span>
                    </td>
                    <td className="text-right font-mono tabular-nums">
                      {Number(row.latency).toFixed(2)}s
                    </td>
                    <td className="text-right font-mono tabular-nums" style={{ color: "#BBCAC6" }}>
                      {row.tokens}
                    </td>
                    <td className="text-right font-mono tabular-nums" style={{ color: "#BBCAC6" }}>
                      ${Number(row.cost).toFixed(5)}
                    </td>
                    <td className="text-right">
                      <div style={{ display: "inline-flex", gap: 6, alignItems: "center" }}>
                        {row.audited ? (
                          <span className="chip chip-audited">Audited</span>
                        ) : (
                          <span className="font-mono" style={{ color: "#859490" }}>
                            —
                          </span>
                        )}
                        {row.regret && <span className="chip chip-regret">Regret</span>}
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
