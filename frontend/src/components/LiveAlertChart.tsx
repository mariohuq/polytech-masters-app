import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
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

const KIND_LABELS_RU: Record<string, string> = {
  "out-of-bound": "выход за границы",
  spike: "выброс",
  glitch: "зависание",
  anomaly: "аномалия",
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
/** Совпадает с интервалом mock-стрима (500 ms) — один тик на кадр графика и маркеров. */
const SYNC_MS = 500;
const CHART_HEIGHT = 220;
const CHART_MARGIN = { top: 4, right: 20, left: 0, bottom: 4 };
const CHART_Y_AXIS_WIDTH = 50;

type SeriesPoint = { t: number; v: number };
type AlertMark = { t: number; kind: string };
type EventMark = { t: number; sensor: string; kind: string };
type InexactStats = { tp: number; fp: number; fn: number; precision: number; recall: number };
type InexactBreakdown = {
  bySensorKind: Record<string, InexactStats>;
};
const INEXACT_WINDOW_MS = 10_000;

type ChartStore = {
  series: Record<string, SeriesPoint[]>;
  alerts: Record<string, AlertMark[]>;
  groundTruth: Record<string, AlertMark[]>;
};

function computeInexactStats(
  groundTruth: EventMark[],
  predicted: EventMark[],
  windowMs: number,
): InexactStats {
  const gtByKey = new Map<string, number[]>();
  const predByKey = new Map<string, number[]>();
  const keys = new Set<string>();

  for (const e of groundTruth) {
    const key = `${e.sensor}\u0000${e.kind}`;
    keys.add(key);
    const arr = gtByKey.get(key) ?? [];
    arr.push(e.t);
    gtByKey.set(key, arr);
  }
  for (const e of predicted) {
    const key = `${e.sensor}\u0000${e.kind}`;
    keys.add(key);
    const arr = predByKey.get(key) ?? [];
    arr.push(e.t);
    predByKey.set(key, arr);
  }

  let tp = 0;
  let fp = 0;
  let fn = 0;

  for (const key of keys) {
    const gt = (gtByKey.get(key) ?? []).slice().sort((a, b) => a - b);
    const pred = (predByKey.get(key) ?? []).slice().sort((a, b) => a - b);
    const matchedGt = new Set<number>();
    const matchedPred = new Set<number>();

    let i = 0;
    let j = 0;
    while (i < gt.length && j < pred.length) {
      const dt = pred[j] - gt[i];
      if (Math.abs(dt) <= windowMs) {
        matchedGt.add(i);
        matchedPred.add(j);
        i += 1;
        j += 1;
      } else if (dt < -windowMs) {
        j += 1;
      } else {
        i += 1;
      }
    }

    tp += matchedPred.size;
    fp += pred.length - matchedPred.size;
    fn += gt.length - matchedGt.size;
  }

  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  return { tp, fp, fn, precision, recall };
}

function computeInexactBreakdown(
  groundTruth: EventMark[],
  predicted: EventMark[],
  windowMs: number,
): InexactBreakdown {
  const sensorKinds = new Set<string>();
  for (const e of groundTruth) {
    sensorKinds.add(`${e.sensor}\u0000${e.kind}`);
  }
  for (const e of predicted) {
    sensorKinds.add(`${e.sensor}\u0000${e.kind}`);
  }
  const bySensorKind: Record<string, InexactStats> = {};
  for (const sk of sensorKinds) {
    const [sensor, kind] = sk.split("\u0000");
    const key = `${sensor}|${kind}`;
    bySensorKind[key] = computeInexactStats(
      groundTruth.filter((e) => e.sensor === sensor && e.kind === kind),
      predicted.filter((e) => e.sensor === sensor && e.kind === kind),
      windowMs,
    );
  }
  return { bySensorKind };
}

function emptyStore(sensorNames: string[]): ChartStore {
  const series: Record<string, SeriesPoint[]> = {};
  const alerts: Record<string, AlertMark[]> = {};
  const groundTruth: Record<string, AlertMark[]> = {};
  for (const name of sensorNames) {
    series[name] = [];
    alerts[name] = [];
    groundTruth[name] = [];
  }
  return { series, alerts, groundTruth };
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

function marksChanged(prev: AlertMark[] | undefined, next: AlertMark[]): boolean {
  if (!prev || prev.length !== next.length) return true;
  if (next.length === 0) return false;
  const p = prev[prev.length - 1];
  const n = next[next.length - 1];
  return p.t !== n.t || p.kind !== n.kind;
}

function syncMarks(
  prev: Record<string, AlertMark[]>,
  store: ChartStore,
  sensors: string[],
  key: "alerts" | "groundTruth",
): Record<string, AlertMark[]> {
  let changed = false;
  const out: Record<string, AlertMark[]> = { ...prev };
  const bucket = key === "alerts" ? store.alerts : store.groundTruth;
  for (const name of sensors) {
    const next = bucket[name] ?? [];
    if (!marksChanged(prev[name], next)) continue;
    changed = true;
    out[name] = [...next];
  }
  return changed ? out : prev;
}

function formatValue(v: number): string {
  if (!Number.isFinite(v)) return "";
  const abs = Math.abs(v);
  if (abs >= 100) return v.toFixed(0);
  if (abs >= 10) return v.toFixed(1);
  return v.toFixed(2);
}

/** Диапазон Y для segment ReferenceLine (верх / середина / низ области значений). */
function valueBand(points: SeriesPoint[]): { min: number; max: number; mid: number } {
  if (points.length === 0) return { min: 0, max: 1, mid: 0.5 };
  let min = points[0].v;
  let max = points[0].v;
  for (const p of points) {
    if (p.v < min) min = p.v;
    if (p.v > max) max = p.v;
  }
  if (min === max) {
    const pad = Math.abs(min) > 1 ? Math.abs(min) * 0.1 : 1;
    min -= pad;
    max += pad;
  }
  return { min, max, mid: (min + max) / 2 };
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

function AlertKindLegend({ showGroundTruth }: { showGroundTruth: boolean }) {
  const kinds = ["glitch", "spike", "out-of-bound"] as const;
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "0.35rem" }}>
      <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap", alignItems: "center" }}>
        {kinds.map((kind) => (
          <span
            key={kind}
            style={{
              display: "flex",
              alignItems: "center",
              gap: "0.3rem",
              fontSize: "0.78rem",
              color: "var(--muted)",
            }}
          >
            <span
              style={{
                display: "inline-block",
                width: 14,
                height: 3,
                background: ALERT_COLORS[kind],
                borderRadius: 2,
              }}
            />
            {KIND_LABELS_RU[kind]}
          </span>
        ))}
      </div>
      <div style={{ display: "flex", gap: "1rem", flexWrap: "wrap", fontSize: "0.75rem", color: "var(--muted)" }}>
        <span>
          <span style={{ display: "inline-block", width: 14, height: 0, borderTop: "2px dashed var(--text)", marginRight: 4, verticalAlign: "middle" }} />
          модель
        </span>
        {showGroundTruth && (
          <>
            <span>
              <span
                style={{
                  display: "inline-block",
                  width: 14,
                  height: 6,
                  borderLeft: "2px solid var(--text)",
                  marginRight: 4,
                  verticalAlign: "middle",
                }}
              />
              истина — верх
            </span>
            <span>
              <span
                style={{
                  display: "inline-block",
                  width: 14,
                  height: 6,
                  borderLeft: "2px dashed var(--text)",
                  marginRight: 4,
                  verticalAlign: "middle",
                  opacity: 0.75,
                }}
              />
              модель — низ
            </span>
          </>
        )}
      </div>
    </div>
  );
}

type SensorRechartsProps = {
  sensorName: string;
  color: string;
  points: SeriesPoint[];
  alerts: AlertMark[];
  groundTruth: AlertMark[];
  showGroundTruth: boolean;
};

const SensorRecharts = memo(
  function SensorRecharts({
    sensorName,
    color,
    points,
    alerts,
    groundTruth,
    showGroundTruth,
  }: SensorRechartsProps) {
    const tMin = points[0]?.t ?? 0;
    const tMax = points[points.length - 1]?.t ?? 0;
    const visibleAlerts = alerts.filter((a) => a.t >= tMin && a.t <= tMax);
    const visibleTruth = showGroundTruth
      ? groundTruth.filter((a) => a.t >= tMin && a.t <= tMax)
      : [];
    const band = useMemo(() => valueBand(points), [points]);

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
          {(visibleAlerts.length > 0 || visibleTruth.length > 0) && (
            <span style={{ fontSize: "0.75rem", color: "var(--muted)" }}>
              {visibleAlerts.length > 0 && `${visibleAlerts.length} модель`}
              {visibleAlerts.length > 0 && visibleTruth.length > 0 && " · "}
              {visibleTruth.length > 0 && `${visibleTruth.length} истина`}
            </span>
          )}
        </div>

        <ResponsiveContainer width="100%" height={CHART_HEIGHT}>
          <LineChart data={points} margin={CHART_MARGIN}>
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
            <YAxis
              tick={{ fontSize: 11, fill: "var(--muted)" }}
              tickFormatter={formatValue}
              width={CHART_Y_AXIS_WIDTH}
            />
            <Tooltip
              labelFormatter={(v: unknown) => formatTime(v as number)}
              formatter={(v: unknown) => [(v as number).toFixed(4), sensorName]}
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
            {showGroundTruth &&
              visibleTruth.map((a) => (
                <ReferenceLine
                  key={`gt-${a.t}-${a.kind}`}
                  ifOverflow="hidden"
                  segment={[
                    { x: a.t, y: band.max },
                    { x: a.t, y: band.mid },
                  ]}
                  stroke={ALERT_COLORS[a.kind] ?? "#94a3b8"}
                  strokeWidth={2.5}
                />
              ))}
            {visibleAlerts.map((a) =>
              showGroundTruth ? (
                <ReferenceLine
                  key={`pred-${a.t}-${a.kind}`}
                  ifOverflow="hidden"
                  segment={[
                    { x: a.t, y: band.mid },
                    { x: a.t, y: band.min },
                  ]}
                  stroke={ALERT_COLORS[a.kind] ?? "#94a3b8"}
                  strokeDasharray="5 4"
                  strokeWidth={1.5}
                  strokeOpacity={0.85}
                />
              ) : (
                <ReferenceLine
                  key={`pred-${a.t}-${a.kind}`}
                  x={a.t}
                  ifOverflow="hidden"
                  stroke={ALERT_COLORS[a.kind] ?? "#94a3b8"}
                  strokeDasharray="5 4"
                  strokeWidth={1.5}
                  strokeOpacity={0.85}
                />
              ),
            )}
          </LineChart>
        </ResponsiveContainer>
      </div>
    );
  },
  (prev, next) =>
    prev.points === next.points &&
    prev.alerts === next.alerts &&
    prev.groundTruth === next.groundTruth &&
    prev.showGroundTruth === next.showGroundTruth,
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
  const [groundTruthBySensor, setGroundTruthBySensor] = useState<Record<string, AlertMark[]>>({});
  const [showGroundTruth, setShowGroundTruth] = useState(true);
  const [inexactBreakdown, setInexactBreakdown] = useState<InexactBreakdown | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const storeRef = useRef<ChartStore>(emptyStore(sensorNames));
  const gtHistoryRef = useRef<EventMark[]>([]);
  const predHistoryRef = useRef<EventMark[]>([]);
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
    setGroundTruthBySensor({});
    gtHistoryRef.current = [];
    predHistoryRef.current = [];
    setInexactBreakdown(null);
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
    setGroundTruthBySensor({});
    gtHistoryRef.current = [];
    predHistoryRef.current = [];
    setInexactBreakdown(null);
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
          const gt = msg.ground_truth as { sensor: string; kind: string }[] | undefined;
          if (gt?.length) {
            for (const mark of gt) {
              const arr = store.groundTruth[mark.sensor] ?? (store.groundTruth[mark.sensor] = []);
              pushAlert(arr, { t, kind: mark.kind });
              gtHistoryRef.current.push({ t, sensor: mark.sensor, kind: mark.kind });
            }
          }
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
          predHistoryRef.current.push({ t, sensor, kind });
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
    const tick = () => {
      const store = storeRef.current;
      setPointsBySensor((prev) => syncPoints(prev, store, sensors));
      setAlertsBySensor((prev) => syncMarks(prev, store, sensors, "alerts"));
      setGroundTruthBySensor((prev) => syncMarks(prev, store, sensors, "groundTruth"));
      setInexactBreakdown(
        computeInexactBreakdown(
          gtHistoryRef.current,
          predHistoryRef.current,
          INEXACT_WINDOW_MS,
        ),
      );
    };
    tick();
    const id = window.setInterval(tick, SYNC_MS);
    return () => window.clearInterval(id);
  }, [status, sensorsKey, sensors]);

  useEffect(() => () => wsRef.current?.close(), []);

  return (
    <div>
      <div className="flex-between" style={{ marginBottom: "1rem" }}>
        <AlertKindLegend showGroundTruth={showGroundTruth} />
        <div className="row-actions" style={{ gap: "0.75rem", alignItems: "center" }}>
          <label
            style={{
              display: "flex",
              alignItems: "center",
              gap: "0.4rem",
              fontSize: "0.82rem",
              color: "var(--muted)",
              cursor: "pointer",
              userSelect: "none",
            }}
          >
            <input
              type="checkbox"
              checked={showGroundTruth}
              onChange={(e) => setShowGroundTruth(e.target.checked)}
            />
            Истинные метки
          </label>
          {showGroundTruth && inexactBreakdown && (
            <>
              {Object.entries(inexactBreakdown.bySensorKind).map(([sensorKind, s]) => (
                <span
                  key={`sensor-kind:${sensorKind}`}
                  className="badge neutral"
                  title={`${sensorKind}, TP=${s.tp}, FP=${s.fp}, FN=${s.fn}, window=${INEXACT_WINDOW_MS}ms`}
                >
                  {sensorKind} P {s.tp + s.fp > 0 ? s.precision.toFixed(2) : "-"} / R{" "}
                  {s.tp + s.fn > 0 ? s.recall.toFixed(2) : "-"}
                </span>
              ))}
            </>
          )}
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
            groundTruth={groundTruthBySensor[name] ?? []}
            showGroundTruth={showGroundTruth}
          />
        ))
      )}
    </div>
  );
}

export default memo(LiveAlertChart);
