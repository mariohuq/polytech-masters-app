import { useMemo, useState } from "react";

type SensorRow = { id_str: string; low: number; high: number };

const emptySensor = (): SensorRow => ({ id_str: "", low: -30, high: 30 });

function buildBounds(sensors: SensorRow[]): Record<string, [number, number]> {
  const out: Record<string, [number, number]> = {};
  for (const s of sensors) {
    const id = s.id_str.trim();
    if (!id) continue;
    out[id] = [Number(s.low), Number(s.high)];
  }
  return out;
}

function buildBaseParams(seed: number, sensors: SensorRow[]): URLSearchParams {
  const active = sensors.filter((s) => s.id_str.trim());
  const names = active.map((s) => s.id_str.trim());
  const params = new URLSearchParams();
  params.set("seed", String(seed));
  params.set("n_features", String(Math.max(1, names.length)));
  params.set("sensor_names", names.join(","));
  params.set("bounds", JSON.stringify(buildBounds(active)));
  return params;
}

export default function SourceUriBuilderPage() {
  const [seed, setSeed] = useState(42);
  const [sensors, setSensors] = useState<SensorRow[]>([
    { id_str: "T1", low: -30, high: 30 },
  ]);

  const [rwStepSigma, setRwStepSigma] = useState(0.75);
  const [rwSpikeProb, setRwSpikeProb] = useState(0.03);
  const [rwSpikeScale, setRwSpikeScale] = useState(9.5);
  const [rwPlateauProb, setRwPlateauProb] = useState(0.01);
  const [rwPlateauLen, setRwPlateauLen] = useState(25);
  const [rwSleepMs, setRwSleepMs] = useState(500);

  const [sineAmp, setSineAmp] = useState(10);
  const [sineFreqHz, setSineFreqHz] = useState(0.04);
  const [sineNoiseSigma, setSineNoiseSigma] = useState(0.7);
  const [sineSpikeProb, setSineSpikeProb] = useState(0.02);
  const [sineSpikeScale, setSineSpikeScale] = useState(8);
  const [sinePlateauProb, setSinePlateauProb] = useState(0.01);
  const [sinePlateauLen, setSinePlateauLen] = useState(20);
  const [sineSleepMs, setSineSleepMs] = useState(500);

  const randomWalkUri = useMemo(() => {
    const p = buildBaseParams(seed, sensors);
    p.set("step_sigma", String(rwStepSigma));
    p.set("spike_prob", String(rwSpikeProb));
    p.set("spike_scale", String(rwSpikeScale));
    p.set("plateau_prob", String(rwPlateauProb));
    p.set("plateau_len", String(rwPlateauLen));
    p.set("sleep_ms", String(rwSleepMs));
    return `/api/ws/mock/sensors?${p.toString()}`;
  }, [seed, sensors, rwStepSigma, rwSpikeProb, rwSpikeScale, rwPlateauProb, rwPlateauLen, rwSleepMs]);

  const sineUri = useMemo(() => {
    const p = buildBaseParams(seed, sensors);
    p.set("sine_amp", String(sineAmp));
    p.set("sine_freq_hz", String(sineFreqHz));
    p.set("noise_sigma", String(sineNoiseSigma));
    p.set("spike_prob", String(sineSpikeProb));
    p.set("spike_scale", String(sineSpikeScale));
    p.set("plateau_prob", String(sinePlateauProb));
    p.set("plateau_len", String(sinePlateauLen));
    p.set("sleep_ms", String(sineSleepMs));
    return `/api/ws/mock/sine-sensors?${p.toString()}`;
  }, [
    seed,
    sensors,
    sineAmp,
    sineFreqHz,
    sineNoiseSigma,
    sineSpikeProb,
    sineSpikeScale,
    sinePlateauProb,
    sinePlateauLen,
    sineSleepMs,
  ]);

  return (
    <>
      <header className="page-header">
        <h2>Генератор Source URI</h2>
        <p>Соберите URI для двух mock-генераторов: random walk и sinusoid.</p>
      </header>

      <div className="card">
        <h3>Общие параметры</h3>
        <div className="grid-2">
          <div className="field">
            <label>Seed</label>
            <input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} />
          </div>
        </div>
        <h4 style={{ marginTop: "0.8rem" }}>Датчики и границы</h4>
        {sensors.map((s, i) => (
          <div key={i} className="sensor-row">
            <input
              placeholder="id"
              value={s.id_str}
              onChange={(e) => {
                const next = [...sensors];
                next[i] = { ...s, id_str: e.target.value };
                setSensors(next);
              }}
            />
            <input
              type="number"
              value={s.low}
              onChange={(e) => {
                const next = [...sensors];
                next[i] = { ...s, low: Number(e.target.value) };
                setSensors(next);
              }}
            />
            <input
              type="number"
              value={s.high}
              onChange={(e) => {
                const next = [...sensors];
                next[i] = { ...s, high: Number(e.target.value) };
                setSensors(next);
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
        <button type="button" className="btn btn-ghost btn-sm" onClick={() => setSensors([...sensors, emptySensor()])}>
          + датчик
        </button>
      </div>

      <div className="grid-2" style={{ marginTop: "1rem" }}>
        <div className="card">
          <h3>Random Walk + spikes/plateau</h3>
          <div className="grid-2">
            <div className="field"><label>step_sigma</label><input type="number" step="0.01" value={rwStepSigma} onChange={(e) => setRwStepSigma(Number(e.target.value))} /></div>
            <div className="field"><label>spike_prob</label><input type="number" step="0.001" value={rwSpikeProb} onChange={(e) => setRwSpikeProb(Number(e.target.value))} /></div>
            <div className="field"><label>spike_scale</label><input type="number" step="0.1" value={rwSpikeScale} onChange={(e) => setRwSpikeScale(Number(e.target.value))} /></div>
            <div className="field"><label>plateau_prob</label><input type="number" step="0.001" value={rwPlateauProb} onChange={(e) => setRwPlateauProb(Number(e.target.value))} /></div>
            <div className="field"><label>plateau_len</label><input type="number" value={rwPlateauLen} onChange={(e) => setRwPlateauLen(Number(e.target.value))} /></div>
            <div className="field"><label>sleep_ms</label><input type="number" value={rwSleepMs} onChange={(e) => setRwSleepMs(Number(e.target.value))} /></div>
          </div>
          <p style={{ marginTop: "0.8rem", fontSize: "0.85rem", color: "var(--muted)" }}>URI</p>
          <div className="url-box" style={{ wordBreak: "break-all" }}>{randomWalkUri}</div>
        </div>

        <div className="card">
          <h3>Sinusoid + noise + spikes/plateau</h3>
          <div className="grid-2">
            <div className="field"><label>sine_amp</label><input type="number" step="0.1" value={sineAmp} onChange={(e) => setSineAmp(Number(e.target.value))} /></div>
            <div className="field"><label>sine_freq_hz</label><input type="number" step="0.001" value={sineFreqHz} onChange={(e) => setSineFreqHz(Number(e.target.value))} /></div>
            <div className="field"><label>noise_sigma</label><input type="number" step="0.01" value={sineNoiseSigma} onChange={(e) => setSineNoiseSigma(Number(e.target.value))} /></div>
            <div className="field"><label>spike_prob</label><input type="number" step="0.001" value={sineSpikeProb} onChange={(e) => setSineSpikeProb(Number(e.target.value))} /></div>
            <div className="field"><label>spike_scale</label><input type="number" step="0.1" value={sineSpikeScale} onChange={(e) => setSineSpikeScale(Number(e.target.value))} /></div>
            <div className="field"><label>plateau_prob</label><input type="number" step="0.001" value={sinePlateauProb} onChange={(e) => setSinePlateauProb(Number(e.target.value))} /></div>
            <div className="field"><label>plateau_len</label><input type="number" value={sinePlateauLen} onChange={(e) => setSinePlateauLen(Number(e.target.value))} /></div>
            <div className="field"><label>sleep_ms</label><input type="number" value={sineSleepMs} onChange={(e) => setSineSleepMs(Number(e.target.value))} /></div>
          </div>
          <p style={{ marginTop: "0.8rem", fontSize: "0.85rem", color: "var(--muted)" }}>URI</p>
          <div className="url-box" style={{ wordBreak: "break-all" }}>{sineUri}</div>
        </div>
      </div>
    </>
  );
}

