import { FormEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, type LoopDetail, grafanaTemplateUrl } from "../api/client";
import LiveAlertChart from "../components/LiveAlertChart";
import TuningGridForm from "../components/TuningGridForm";
import type { TuningGridState, TuningRange } from "../lib/tuningGrid";
import { rangesToSearchGrid } from "../lib/tuningGrid";

const MAX_ALERTS = 50;

export default function ContourDetailPage() {
  const { contourId } = useParams<{ contourId: string }>();
  const loopId = Number(contourId);
  const [loop, setLoop] = useState<LoopDetail | null>(null);
  const [anomalies, setAnomalies] = useState<
    { id: number; sensor_id: string; kind: string; timestamp: string }[]
  >([]);
  const liveAlertIdRef = useRef(-1);
  const [freshIds, setFreshIds] = useState<Set<number>>(new Set());
  const [error, setError] = useState<string | null>(null);
  const [modelName, setModelName] = useState("");
  const [hyperJson, setHyperJson] = useState("{}");
  const [copyFrom, setCopyFrom] = useState<number | "">("");
  const [tuningGrid, setTuningGrid] = useState<TuningGridState | null>(null);
  const [tuningSaving, setTuningSaving] = useState(false);
  const [tunedModelName, setTunedModelName] = useState("");
  const [tuningTrials, setTuningTrials] = useState(32);
  const [tuningRunning, setTuningRunning] = useState(false);
  const [tuningSucceeded, setTuningSucceeded] = useState(false);

  const load = useCallback(async () => {
    if (!loopId) return;
    setError(null);
    try {
      const [l, a, tg] = await Promise.all([
        api.getLoop(loopId),
        api.listAnomalies(loopId, 24, MAX_ALERTS),
        api.getTuningGrid(loopId),
      ]);
      setLoop(l);
      setAnomalies(a.anomalies.slice(0, MAX_ALERTS));
      setTuningGrid({ params: tg.params, ranges: tg.ranges, search_grid: tg.search_grid });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Ошибка");
    }
  }, [loopId]);

  useEffect(() => {
    load();
    api.modelTemplate().then((t) => setHyperJson(JSON.stringify(t.hyperparameters, null, 2)));
  }, [load]);

  const alertDebounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const pendingLiveAlertRef = useRef<{
    sensor: string;
    kind: string;
    timestamp: string;
  } | null>(null);

  const handleLiveAlert = useCallback(
    (alert: { sensor: string; kind: string; timestamp: string }) => {
      pendingLiveAlertRef.current = alert;
      if (alertDebounceRef.current !== null) clearTimeout(alertDebounceRef.current);
      alertDebounceRef.current = setTimeout(() => {
        alertDebounceRef.current = null;
        const a = pendingLiveAlertRef.current;
        if (!a) return;
        const newId = liveAlertIdRef.current--;
        setAnomalies((prev) =>
          [
            { id: newId, sensor_id: a.sensor, kind: a.kind, timestamp: a.timestamp },
            ...prev,
          ].slice(0, MAX_ALERTS),
        );
        setFreshIds((prev) => new Set(prev).add(newId));
        setTimeout(() => {
          setFreshIds((prev) => {
            const next = new Set(prev);
            next.delete(newId);
            return next;
          });
        }, 1800);
      }, 400);
    },
    [],
  );

  useEffect(
    () => () => {
      if (alertDebounceRef.current !== null) clearTimeout(alertDebounceRef.current);
    },
    [],
  );

  async function saveTuningGrid() {
    if (!loop || !tuningGrid) return;
    setTuningSaving(true);
    setError(null);
    try {
      const saved = await api.saveTuningGrid(loop.id, tuningGrid.ranges);
      setTuningGrid({
        params: saved.params,
        ranges: saved.ranges,
        search_grid: saved.search_grid,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Ошибка сохранения сетки");
    } finally {
      setTuningSaving(false);
    }
  }

  function updateTuningRanges(ranges: Record<string, TuningRange>) {
    if (!tuningGrid) return;
    setTuningSucceeded(false);
    setTuningGrid({
      ...tuningGrid,
      ranges,
      search_grid: rangesToSearchGrid(tuningGrid.params, ranges),
    });
  }

  async function runTuning() {
    if (!loop) return;
    setTuningRunning(true);
    setTuningSucceeded(false);
    setError(null);
    try {
      await api.saveTuningGrid(loop.id, tuningGrid?.ranges ?? {});
      const name = tunedModelName.trim();
      await api.trainSynthetic(loop.id, {
        persist: true,
        ui_name: name || undefined,
        search_method: "random",
        n_trials: tuningTrials,
      });
      setTunedModelName("");
      setTuningSucceeded(true);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Ошибка подбора");
      setTuningSucceeded(false);
    } finally {
      setTuningRunning(false);
    }
  }

  async function addModel(e: FormEvent) {
    e.preventDefault();
    if (!loop) return;
    try {
      const hyperparameters = JSON.parse(hyperJson) as Record<string, unknown>;
      await api.addModel(loop.id, {
        ui_name: modelName,
        hyperparameters,
        copy_from_model_id: copyFrom === "" ? undefined : Number(copyFrom),
      });
      setModelName("");
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Ошибка JSON / API");
    }
  }

  const chartSensorNames = useMemo(
    () => loop?.sensors.map((s) => s.id_str) ?? [],
    [loop],
  );

  if (!loopId) return null;

  return (
    <>
      <header className="page-header">
        <p style={{ margin: 0 }}>
          <Link to="/contours">← Контуры</Link>
        </p>
        <h2>{loop?.ui_name ?? `Контур #${loopId}`}</h2>
      </header>

      {error && <div className="error-banner">{error}</div>}
      {!loop && !error && <p className="empty">Загрузка…</p>}

      {loop && (
        <>
          <div className="grid-2">
            <div className="card">
              <h3>Датчики (не редактируются)</h3>
              <table>
                <thead>
                  <tr>
                    <th>id</th>
                    <th>low</th>
                    <th>high</th>
                  </tr>
                </thead>
                <tbody>
                  {loop.sensors.map((s) => (
                    <tr key={s.id_str}>
                      <td>{s.id_str}</td>
                      <td>{s.low}</td>
                      <td>{s.high}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p style={{ fontSize: "0.8rem", color: "var(--muted)", marginTop: "0.75rem" }}>
                Источник: <span className="mono">{loop.source_uri}</span>
              </p>
            </div>
            <div className="card">
              <h3>Адреса</h3>
              <p style={{ fontSize: "0.85rem", color: "var(--muted)" }}>Алерты WS</p>
              <div className="url-box">{loop.urls.alerts_ws}</div>
              <a className="btn btn-ghost btn-sm" style={{ marginTop: "0.75rem" }} href={grafanaTemplateUrl(loop.id)}>
                Скачать шаблон Grafana
              </a>
            </div>
          </div>

          <div className="card">
            <h3>Сетка гиперпараметров (контур)</h3>
            {tuningGrid ? (
              <>
                <TuningGridForm
                  data={tuningGrid}
                  onChange={updateTuningRanges}
                  disabled={tuningSaving || tuningRunning}
                />
                <div className="row-actions" style={{ marginTop: "1rem" }}>
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    disabled={tuningSaving || tuningRunning}
                    onClick={() => void saveTuningGrid()}
                  >
                    {tuningSaving ? "Сохранение…" : "Сохранить сетку"}
                  </button>
                  <input
                    type="text"
                    placeholder="Имя новой модели (необязательно)"
                    value={tunedModelName}
                    onChange={(e) => setTunedModelName(e.target.value)}
                    disabled={tuningRunning}
                    style={{ minWidth: 180, flex: 1 }}
                  />
                  <label
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: "0.35rem",
                      fontSize: "0.82rem",
                      color: "var(--muted)",
                    }}
                  >
                    Trials
                    <input
                      type="number"
                      min={1}
                      max={500}
                      value={tuningTrials}
                      onChange={(e) =>
                        setTuningTrials(Math.max(1, Math.min(500, Number(e.target.value) || 32)))
                      }
                      disabled={tuningRunning}
                      className="tuning-num"
                      style={{ width: "4.5rem" }}
                    />
                  </label>
                  <button
                    type="button"
                    className={
                      tuningSucceeded
                        ? "btn btn-success btn-sm"
                        : "btn btn-primary btn-sm"
                    }
                    disabled={tuningRunning}
                    onClick={() => void runTuning()}
                  >
                    {tuningRunning
                      ? "Подбор…"
                      : tuningSucceeded
                        ? "Подобрано!"
                        : "Подобрать и добавить модель"}
                  </button>
                </div>
              </>
            ) : (
              <p className="empty">Загрузка сетки…</p>
            )}
          </div>

          <form className="card" onSubmit={addModel}>
            <h3>Добавить модель (composite, JSON)</h3>
            <div className="grid-2">
              <div className="field">
                <label>Имя</label>
                <input value={modelName} onChange={(e) => setModelName(e.target.value)} required />
              </div>
              <div className="field">
                <label>Скопировать гиперпараметры из model id</label>
                <select
                  value={copyFrom}
                  onChange={(e) =>
                    setCopyFrom(e.target.value === "" ? "" : Number(e.target.value))
                  }
                >
                  <option value="">—</option>
                  {loop.models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.ui_name} (#{m.id})
                    </option>
                  ))}
                </select>
              </div>
            </div>
            <div className="field">
              <label>hyperparameters (JSON)</label>
              <textarea
                value={hyperJson}
                onChange={(e) => setHyperJson(e.target.value)}
                rows={12}
                style={{ width: "100%", fontFamily: "ui-monospace, monospace", fontSize: "0.8rem" }}
              />
            </div>
            <button type="submit" className="btn btn-primary">
              Сохранить модель (pkl)
            </button>
          </form>

          <div className="card">
            <h3>Модели</h3>
            <table>
              <thead>
                <tr>
                  <th>Имя</th>
                  <th>id</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {loop.models.map((m) => (
                  <tr key={m.id}>
                    <td>
                      {m.ui_name}
                      {m.is_current && (
                        <span className="badge ok" style={{ marginLeft: 8 }}>
                          текущая
                        </span>
                      )}
                    </td>
                    <td>{m.id}</td>
                    <td>
                      <div className="row-actions">
                        {!m.is_current && (
                          <button
                            type="button"
                            className="btn btn-ghost btn-sm"
                            onClick={() => api.setCurrentModel(loop.id, m.id).then(load)}
                          >
                            Сделать текущей
                          </button>
                        )}
                        {!m.is_current && (
                          <button
                            type="button"
                            className="btn btn-danger btn-sm"
                            onClick={() => api.deleteModel(loop.id, m.id).then(load)}
                          >
                            Удалить
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {loop.current_model && (
            <div className="card">
              <h3>Live Graph</h3>
              <LiveAlertChart
                loopId={loopId}
                sensorNames={chartSensorNames}
                onAlert={handleLiveAlert}
              />
            </div>
          )}

          <div className="card">
            <h3>Алерты за 24 ч</h3>
            {anomalies.length === 0 && <p className="empty">Пока нет (запустите поток алертов).</p>}
            {anomalies.length > 0 && (
              <table>
                <thead>
                  <tr>
                    <th>время</th>
                    <th>датчик</th>
                    <th>тип</th>
                  </tr>
                </thead>
                <tbody>
                  {anomalies.map((a) => (
                    <tr key={a.id} className={freshIds.has(a.id) ? "alert-new" : undefined}>
                      <td className="mono">{a.timestamp}</td>
                      <td>{a.sensor_id}</td>
                      <td>
                        <span className="badge err">{a.kind}</span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </>
      )}
    </>
  );
}
