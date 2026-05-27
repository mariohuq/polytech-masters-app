import { memo, useCallback, useEffect, useRef, useState } from "react";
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
const SYNC_MS = 250;

type SeriesPoint = { t: number; v: number };
type AlertMark = { t: number; kind: string };

type ChartStore = {
  series: Record<string, SeriesPoint[]>;
  alerts: Record<string, AlertMark[]>;
};

function emptyStore(sensorNames: string[]): ChartStore {
  const series: Record<string, SeriesPoint[]> = {};
  const alerts: Record<string, AlertMark[]> = {};
  for (const name of sensorNames) {
    series[name] = [];
    alerts[name] = [];
  }
  return { series, alerts };
}

function pushPoint(arr: SeriesPoint[], t: number, v: number) {
  arr.push({ t, v });
  if (arr.length > MAX_POINTS) {
    arr.splice(0, arr.length - MAX_POINTS);
  }
}

function pushAlert(arr: AlertMark[], mark: AlertMark) {
  arr.push(mark);
  if (arr.length > MAX_ALERTS) {
    arr.splice(0, arr.length - MAX_ALERTS);
  }
}

function seriesChanged(prev: SeriesPoint[] | undefined, next: SeriesPoint[]): boolean {
  if (!prev || prev.length !== next.length) return true;
  if (next.length === 0) return false;
  const p = prev[prev.length - 1];
  const n = next[next.length - 1];
  return p.t !== n.t || p.v !== n.v;
}

function syncPoints(
  prev: Record<string, SeriesPoint[]>,
  store: ChartStore,
  sensors: string[],
): Record<string, SeriesPoint[]> {
  let changed = false;
  const out: Record<string, SeriesPoint[]> = { ...prev };
  for (const name of sensors) {
    const next = store.series[name] ?? [];
    if (!seriesChanged(prev[name], next)) continue;
    changed = true;
    out[name] = [...next];
  }
  return changed ? out : prev;
}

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

function AlertKindLegend() {
  return (
    <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap", alignItems: "center" }}>
      {Object.entries(ALERT_COLORS).map(([kind, color]) => (
        <span
          key={kind}
          style={{ display: "flex", alignItems: "center", gap: "0.3rem", fontSize: "0.78rem", color: "var(--muted)" }}
        >
          <span
            style={{ display: "inline-block", width: 14, height: 3, background: color, borderRadius: 2 }}
          />
          {kind}
        </span>
      ))}
    </div>
  );
}

type SensorRechartsProps = {
  sensorName: string;
  color: string;
  points: SeriesPoint[];
  alerts: AlertMark[];
};

const SensorRecharts = memo(
  function SensorRecharts({ sensorName, color, points, alerts }: SensorRechartsProps) {
    const tMin = points[0]?.t ?? 0;
    const tMax = points[points.length - 1]?.t ?? 0;
    const visibleAlerts = alerts.filter((a) => a.t >= tMin && a.t <= tMax);

    return (
      <div className="sensor-chart" style={{ marginBottom: "1rem" }}>
        <div className="flex-between" style={{ marginBottom: "0.35rem" }}>
          <span style={{ fontSize: "0.85rem", fontWeight: 600, color: "var(--text)" }}>
            <span
              style={{
                display: "inline-block",
                width: 10,
                height: 10,
                borderRadius: "50%",
                background: color,
                marginRight: "0.4rem",
                verticalAlign: "middle",
              }}
            />
            {sensorName}
          </span>
          {visibleAlerts.length > 0 && (
            <span style={{ fontSize: "0.75rem", color: "var(--muted)" }}>
              {visibleAlerts.length} алерт{visibleAlerts.length === 1 ? "" : "а"}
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
              dataKey="v"
              stroke={color}
              dot={false}
              isAnimationActive={false}
              animationDuration={0}
              strokeWidth={1.5}
              connectNulls
            />
            {visibleAlerts.map((a) => (
              <ReferenceLine
                key={`${a.t}-${a.kind}`}
                x={a.t}
                ifOverflow="extendDomain"
                stroke={ALERT_COLORS[a.kind] ?? "#94a3b8"}
                strokeDasharray="4 3"
                strokeWidth={1.5}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    );
  },
  (prev, next) => prev.points === next.points && prev.alerts === next.alerts,
);

type Props = {
  loopId: number;
  sensorNames: string[];
  onAlert?: (alert: { sensor: string; kind: string; timestamp: string }) => void;
};

function LiveAlertChart({ loopId, sensorNames, onAlert }: Props) {
  const [status, setStatus] = useState<"idle" | "live" | "error">("idle");
  const [wsError, setWsError] = useState<string | null>(null);
  const [hasData, setHasData] = useState(false);
  const [pointsBySensor, setPointsBySensor] = useState<Record<string, SeriesPoint[]>>({});
  const [alertsBySensor, setAlertsBySensor] = useState<Record<string, AlertMark[]>>({});

  const wsRef = useRef<WebSocket | null>(null);
  const storeRef = useRef<ChartStore>(emptyStore(sensorNames));
  const onAlertRef = useRef(onAlert);
  const hasDataRef = useRef(false);
  onAlertRef.current = onAlert;

  const sensors = sensorNames.length > 0 ? sensorNames : ["value"];
  const sensorsKey = sensors.join("\0");

  useEffect(() => {
    storeRef.current = emptyStore(sensors);
    hasDataRef.current = false;
    setPointsBySensor({});
    setAlertsBySensor({});
  }, [sensorsKey]);

  const stop = useCallback(() => {
    wsRef.current?.close();
    wsRef.current = null;
    setStatus("idle");
  }, []);

  const start = useCallback(() => {
    stop();
    setWsError(null);
    setHasData(false);
    hasDataRef.current = false;
    setPointsBySensor({});
    setAlertsBySensor({});
    storeRef.current = emptyStore(sensors);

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

        const store = storeRef.current;

        if (msg.type === "obs") {
          const t = Date.parse(msg.timestamp as string);
          const names = msg.sensor_names as string[];
          const values = msg.values as number[];
          names.forEach((name, i) => {
            const arr = store.series[name] ?? (store.series[name] = []);
            pushPoint(arr, t, values[i] ?? 0);
          });
          if (!hasDataRef.current) {
            hasDataRef.current = true;
            setHasData(true);
          }
        } else if (msg.type === "alert") {
          const t = Date.parse(msg.timestamp as string);
          const sensor = msg.sensor as string;
          const kind = msg.kind as string;
          const arr = store.alerts[sensor] ?? (store.alerts[sensor] = []);
          pushAlert(arr, { t, kind });
          setAlertsBySensor((prev) => ({
            ...prev,
            [sensor]: [...arr],
          }));
          onAlertRef.current?.({
            sensor,
            kind,
            timestamp: msg.timestamp as string,
          });
        }
      } catch {
        /* ignore */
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
  }, [loopId, stop, sensorsKey, sensors]);

  useEffect(() => {
    if (status !== "live") return;
    const id = window.setInterval(() => {
      setPointsBySensor((prev) => syncPoints(prev, storeRef.current, sensors));
    }, SYNC_MS);
    return () => window.clearInterval(id);
  }, [status, sensorsKey, sensors]);

  useEffect(() => () => wsRef.current?.close(), []);

  return (
    <div>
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

      {wsError && <div className="error-banner" style={{ marginBottom: "0.75rem" }}>{wsError}</div>}

      {!hasData ? (
        <p className="empty" style={{ padding: "2rem" }}>
          {status === "idle"
            ? "Нажмите «Запустить» для просмотра графика в реальном времени"
            : "Ожидание данных…"}
        </p>
      ) : (
        sensors.map((name, i) => (
          <SensorRecharts
            key={name}
            sensorName={name}
            color={SENSOR_COLORS[i % SENSOR_COLORS.length]}
            points={pointsBySensor[name] ?? []}
            alerts={alertsBySensor[name] ?? []}
          />
        ))
      )}
    </div>
  );
}

export default memo(LiveAlertChart);
