import { useCallback, useEffect, useRef, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "";
const WS_BASE = API_BASE.replace(/^http/, "ws");

const ALERT_COLORS: Record<string, string> = {
  "out-of-bound": "#f97316",
  spike: "#ef4444",
  glitch: "#3b82f6",
  anomaly: "#a855f7",
};

const SENSOR_COLORS = [
  "#2563eb",
  "#059669",
  "#d97706",
  "#7c3aed",
  "#db2777",
  "#0891b2",
];

const MAX_POINTS = 150;
const MAX_ALERTS = 50;

type ObsPoint = { t: number } & Record<string, number>;
type AlertEntry = { t: number; sensor: string; kind: string };

type Props = {
  loopId: number;
  sensorNames: string[];
  onAlert?: (alert: { sensor: string; kind: string; timestamp: string }) => void;
};

function formatTime(t: number): string {
  const d = new Date(t);
  return (
    d.getHours().toString().padStart(2, "0") +
    ":" +
    d.getMinutes().toString().padStart(2, "0") +
    ":" +
    d.getSeconds().toString().padStart(2, "0")
  );
}

// ── Legend for alert kinds ────────────────────────────────────────────────────

function AlertKindLegend() {
  return (
    <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap", alignItems: "center" }}>
      {Object.entries(ALERT_COLORS).map(([kind, color]) => (
        <span
          key={kind}
          style={{ display: "flex", alignItems: "center", gap: "0.3rem", fontSize: "0.78rem", color: "var(--muted)" }}
        >
          <span
            style={{ display: "inline-block", width: 14, height: 3, background: color, borderRadius: 2, flexShrink: 0 }}
          />
          {kind}
        </span>
      ))}
    </div>
  );
}

// ── Single sensor chart ───────────────────────────────────────────────────────

type SensorChartProps = {
  sensorName: string;
  color: string;
  points: ObsPoint[];
  alerts: AlertEntry[];
};

function SensorChart({ sensorName, color, points, alerts }: SensorChartProps) {
  const tMin = points.at(0)?.t ?? 0;
  const tMax = points.at(-1)?.t ?? 0;
  const visible = alerts.filter((a) => a.t >= tMin && a.t <= tMax);

  return (
    <div style={{ marginBottom: "1rem" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.35rem" }}>
        <span style={{ fontSize: "0.85rem", fontWeight: 600, color: "var(--text)" }}>
          <span style={{ display: "inline-block", width: 10, height: 10, borderRadius: "50%", background: color, marginRight: "0.4rem", verticalAlign: "middle" }} />
          {sensorName}
        </span>
        {visible.length > 0 && (
          <span style={{ fontSize: "0.75rem", color: "var(--muted)" }}>
            {visible.length} алерт{visible.length === 1 ? "" : "а"}
          </span>
        )}
      </div>

      <ResponsiveContainer width="100%" height={220}>
        <LineChart data={points} margin={{ top: 4, right: 20, left: 0, bottom: 4 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
          <XAxis
            dataKey="t"
            type="number"
            scale="time"
            domain={["dataMin", "dataMax"]}
            tickFormatter={formatTime}
            tick={{ fontSize: 11, fill: "var(--muted)" }}
            tickCount={6}
          />
          <YAxis tick={{ fontSize: 11, fill: "var(--muted)" }} width={50} />
          <Tooltip
            labelFormatter={(v) => formatTime(v as number)}
            formatter={(v) => [(v as number).toFixed(4), sensorName]}
            contentStyle={{
              fontSize: "0.82rem",
              borderRadius: 8,
              border: "1px solid var(--border)",
              background: "var(--surface)",
            }}
          />
          <Line
            type="monotone"
            dataKey={sensorName}
            stroke={color}
            dot={false}
            isAnimationActive={false}
            strokeWidth={1.5}
            connectNulls
          />
          {visible.map((a, i) => (
            <ReferenceLine
              key={`${a.t}-${i}`}
              x={a.t}
              stroke={ALERT_COLORS[a.kind] ?? "#94a3b8"}
              strokeDasharray="4 3"
              strokeWidth={1.5}
              label={{
                value: a.kind === "out-of-bound" ? "OOB" : a.kind.slice(0, 3),
                position: "top",
                fontSize: 10,
                fill: ALERT_COLORS[a.kind] ?? "#94a3b8",
              }}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

// ── Main component ────────────────────────────────────────────────────────────

export default function LiveAlertChart({ loopId, sensorNames, onAlert }: Props) {
  const [status, setStatus] = useState<"idle" | "live" | "error">("idle");
  const [wsError, setWsError] = useState<string | null>(null);
  const [points, setPoints] = useState<ObsPoint[]>([]);
  const [alerts, setAlerts] = useState<AlertEntry[]>([]);
  const wsRef = useRef<WebSocket | null>(null);

  const stop = useCallback(() => {
    const ws = wsRef.current;
    wsRef.current = null;
    ws?.close();
    setStatus("idle");
  }, []);

  const start = useCallback(() => {
    stop();
    setWsError(null);
    setPoints([]);
    setAlerts([]);

    const url = `${WS_BASE}/api/ws/chart?loop_id=${loopId}`;
    const ws = new WebSocket(url);
    wsRef.current = ws;
    setStatus("live");

    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data as string) as Record<string, unknown>;
        if (msg.error) {
          setWsError(msg.error as string);
          return;
        }
        if (msg.type === "obs") {
          const t = Date.parse(msg.timestamp as string);
          const point: ObsPoint = { t };
          (msg.sensor_names as string[]).forEach((name, i) => {
            point[name] = (msg.values as number[])[i];
          });
          setPoints((prev) => {
            const next = [...prev, point];
            return next.length > MAX_POINTS ? next.slice(next.length - MAX_POINTS) : next;
          });
        } else if (msg.type === "alert") {
          const t = Date.parse(msg.timestamp as string);
          const entry: AlertEntry = { t, sensor: msg.sensor as string, kind: msg.kind as string };
          setAlerts((prev) => {
            const next = [...prev, entry];
            return next.length > MAX_ALERTS ? next.slice(-MAX_ALERTS) : next;
          });
          onAlert?.({ sensor: entry.sensor, kind: entry.kind, timestamp: msg.timestamp as string });
        }
      } catch {
        // ignore parse errors
      }
    };

    ws.onerror = () => {
      setWsError("Соединение прервано");
      setStatus("error");
    };

    ws.onclose = () => {
      if (wsRef.current !== null) return;
      setStatus((s) => (s === "live" ? "idle" : s));
    };
  }, [loopId, stop, onAlert]);

  useEffect(() => () => { wsRef.current?.close(); }, []);

  const sensors = sensorNames.length > 0 ? sensorNames : ["value"];

  return (
    <div>
      {/* Toolbar */}
      <div className="flex-between" style={{ marginBottom: "1rem" }}>
        <AlertKindLegend />
        <div className="row-actions">
          {status === "live" && <span className="badge ok">live</span>}
          {status === "live" ? (
            <button type="button" className="btn btn-danger btn-sm" onClick={stop}>
              Остановить
            </button>
          ) : (
            <button type="button" className="btn btn-primary btn-sm" onClick={start}>
              Запустить
            </button>
          )}
        </div>
      </div>

      {wsError && (
        <div className="error-banner" style={{ marginBottom: "0.75rem" }}>
          {wsError}
        </div>
      )}

      {points.length === 0 ? (
        <p className="empty" style={{ padding: "2rem" }}>
          {status === "idle"
            ? "Нажмите «Запустить» для просмотра графика в реальном времени"
            : "Ожидание данных…"}
        </p>
      ) : (
        sensors.map((name, i) => (
          <SensorChart
            key={name}
            sensorName={name}
            color={SENSOR_COLORS[i % SENSOR_COLORS.length]}
            points={points}
            alerts={alerts.filter((a) => a.sensor === name)}
          />
        ))
      )}
    </div>
  );
}
