import { FormEvent, useCallback, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api, type LoopSummary, type SensorIn } from "../api/client";

const emptySensor = (): SensorIn => ({ id_str: "", low: 0, high: 100 });

export default function ContoursPage() {
  const [list, setList] = useState<LoopSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [showForm, setShowForm] = useState(false);

  const [uiName, setUiName] = useState("");
  const [seed, setSeed] = useState(42);
  const [windowSize, setWindowSize] = useState(50);
  const [stride, setStride] = useState(2);
  const [sensors, setSensors] = useState<SensorIn[]>([
    { id_str: "T1", low: -30, high: 30 },
    { id_str: "P1", low: -30, high: 30 },
  ]);
  const [sourceUri, setSourceUri] = useState("");
  const [sourceUriManual, setSourceUriManual] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [createdUrls, setCreatedUrls] = useState<Record<string, string> | null>(null);

  const activeSensors = useMemo(
    () => sensors.filter((s) => s.id_str.trim()),
    [sensors],
  );

  useEffect(() => {
    if (!showForm || sourceUriManual || activeSensors.length === 0) return;
    let cancelled = false;
    api
      .defaultSourceUri(seed, activeSensors)
      .then(({ source_uri }) => {
        if (!cancelled) setSourceUri(source_uri);
      })
      .catch(() => {
        /* preview optional */
      });
    return () => {
      cancelled = true;
    };
  }, [showForm, seed, activeSensors, sourceUriManual]);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.listLoops();
      setList(data.loops);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Ошибка");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    setSubmitting(true);
    setError(null);
    setCreatedUrls(null);
    try {
      const trimmedUri = sourceUri.trim();
      const loop = await api.createLoop({
        ui_name: uiName,
        seed,
        sensors: activeSensors,
        ...(trimmedUri ? { source_uri: trimmedUri } : {}),
        infer_config: {
          buffer: { window_size: windowSize, stride },
          filters: {
            chain: [
              { class: "duplicates", params: { window_size_seconds: 47 } },
              { class: "alert_fatigue", params: { window_size_seconds: 15 } },
            ],
          },
        },
      });
      setCreatedUrls(loop.urls);
      setShowForm(false);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Ошибка");
    } finally {
      setSubmitting(false);
    }
  }

  async function onDelete(id: number) {
    if (!confirm(`Скрыть контур #${id}?`)) return;
    await api.deleteLoop(id);
    await load();
  }

  return (
    <>
      <header className="page-header flex-between">
        <div>
          <h2>Контуры датчиков</h2>
          <p>
            Создание контура: имя, seed, source URI (можно изменить), датчики с границами, буфер
            инференса.
          </p>
        </div>
        <button
          type="button"
          className="btn btn-primary"
          onClick={() => {
            setShowForm((v) => {
              if (!v) {
                setSourceUriManual(false);
                setSourceUri("");
              }
              return !v;
            });
          }}
        >
          {showForm ? "Отмена" : "+ Контур"}
        </button>
      </header>

      {error && <div className="error-banner">{error}</div>}

      {createdUrls && (
        <div className="card" style={{ marginBottom: "1rem" }}>
          <h3>Адреса для Grafana</h3>
          <p style={{ fontSize: "0.85rem", color: "var(--muted)" }}>Источник (WS)</p>
          <div className="url-box">{createdUrls.source_ws}</div>
          <p style={{ fontSize: "0.85rem", color: "var(--muted)", marginTop: "0.75rem" }}>
            Алерты (WS)
          </p>
          <div className="url-box">{createdUrls.alerts_ws}</div>
          <a className="btn btn-ghost btn-sm" style={{ marginTop: "0.75rem" }} href={createdUrls.grafana_template}>
            Скачать шаблон Grafana
          </a>
        </div>
      )}

      {showForm && (
        <form className="card" onSubmit={onSubmit}>
          <h3>Новый контур</h3>
          <div className="grid-2">
            <div className="field">
              <label>Имя</label>
              <input value={uiName} onChange={(e) => setUiName(e.target.value)} required />
            </div>
            <div className="field">
              <label>Seed источника</label>
              <input
                type="number"
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value))}
                required
              />
            </div>
            <div className="field">
              <label>Окно буфера</label>
              <input
                type="number"
                value={windowSize}
                onChange={(e) => setWindowSize(Number(e.target.value))}
              />
            </div>
            <div className="field">
              <label>Stride</label>
              <input type="number" value={stride} onChange={(e) => setStride(Number(e.target.value))} />
            </div>
          </div>
          <div className="field" style={{ marginTop: "0.75rem" }}>
            <label htmlFor="source-uri">Source URI (WebSocket)</label>
            <input
              id="source-uri"
              className="mono"
              value={sourceUri}
              onChange={(e) => {
                setSourceUriManual(true);
                setSourceUri(e.target.value);
              }}
              placeholder="/api/ws/mock/sensors?seed=…"
              spellCheck={false}
            />
            <p style={{ fontSize: "0.8rem", color: "var(--muted)", margin: "0.35rem 0 0" }}>
              Подставляется автоматически из seed и датчиков. Очистите поле — при создании снова
              возьмётся значение по умолчанию.
            </p>
            {sourceUriManual && (
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                style={{ marginTop: "0.35rem" }}
                onClick={() => setSourceUriManual(false)}
              >
                Вернуть по умолчанию
              </button>
            )}
          </div>
          <h4 style={{ margin: "0.5rem 0" }}>Датчики (id + границы)</h4>
          {sensors.map((s, i) => (
            <div key={i} className="sensor-row">
              <input
                placeholder="id"
                value={s.id_str}
                onChange={(e) => {
                  const n = [...sensors];
                  n[i] = { ...s, id_str: e.target.value };
                  setSensors(n);
                }}
              />
              <input
                type="number"
                value={s.low}
                onChange={(e) => {
                  const n = [...sensors];
                  n[i] = { ...s, low: Number(e.target.value) };
                  setSensors(n);
                }}
              />
              <input
                type="number"
                value={s.high}
                onChange={(e) => {
                  const n = [...sensors];
                  n[i] = { ...s, high: Number(e.target.value) };
                  setSensors(n);
                }}
              />
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => setSensors(sensors.filter((_, j) => j !== i))}
                disabled={sensors.length <= 1}
              >
                ×
              </button>
            </div>
          ))}
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => setSensors([...sensors, emptySensor()])}
          >
            + датчик
          </button>
          <button type="submit" className="btn btn-primary" disabled={submitting} style={{ marginTop: "1rem" }}>
            {submitting ? "Создаём…" : "Создать"}
          </button>
        </form>
      )}

      <div className="card">
        <h3>Список контуров</h3>
        {loading && <p className="empty">Загрузка…</p>}
        {!loading && list.length === 0 && <p className="empty">Контуров пока нет.</p>}
        {!loading && list.length > 0 && (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Имя</th>
                  <th>Датчиков</th>
                  <th>Модель</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {list.map((c) => (
                  <tr key={c.id}>
                    <td>{c.id}</td>
                    <td>{c.ui_name}</td>
                    <td>{c.sensors?.length ?? 0}</td>
                    <td>{c.current_model?.ui_name ?? "—"}</td>
                    <td>
                      <div className="row-actions">
                        <Link to={`/contours/${c.id}`} className="btn btn-ghost btn-sm">
                          Открыть
                        </Link>
                        <button
                          type="button"
                          className="btn btn-danger btn-sm"
                          onClick={() => onDelete(c.id)}
                        >
                          Удалить
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </>
  );
}
