import { useMemo } from "react";
import type { TuningGridState, TuningParamSpec, TuningRange } from "../lib/tuningGrid";
import { rangesToSearchGrid } from "../lib/tuningGrid";

type Props = {
  data: TuningGridState;
  onChange: (ranges: Record<string, TuningRange>) => void;
  disabled?: boolean;
};

function NumInput({
  value,
  onChange,
  step,
  disabled,
}: {
  value: number;
  onChange: (v: number) => void;
  step?: number | "any";
  disabled?: boolean;
}) {
  return (
    <input
      type="number"
      step={step ?? "any"}
      value={Number.isFinite(value) ? value : ""}
      disabled={disabled}
      onChange={(e) => onChange(Number(e.target.value))}
      className="tuning-num"
    />
  );
}

function ParamRow({
  spec,
  row,
  onChange,
  disabled,
}: {
  spec: TuningParamSpec;
  row: TuningRange;
  onChange: (next: TuningRange) => void;
  disabled?: boolean;
}) {
  const preview = useMemo(
    () => rangesToSearchGrid([spec], { [spec.key]: row })[spec.key] ?? [],
    [spec, row],
  );
  const step = spec.kind === "int" ? 1 : 0.1;

  return (
    <tr>
      <td>
        <span className="tuning-param-label">{spec.label}</span>
        <div className="mono tuning-param-key">{spec.key}</div>
      </td>
      <td>
        <NumInput
          value={row.min}
          step={step}
          disabled={disabled}
          onChange={(min) => onChange({ ...row, min })}
        />
      </td>
      <td>
        <NumInput
          value={row.max}
          step={step}
          disabled={disabled}
          onChange={(max) => onChange({ ...row, max })}
        />
      </td>
      <td>
        <NumInput
          value={row.points}
          step={1}
          disabled={disabled}
          onChange={(points) => onChange({ ...row, points: Math.max(1, Math.floor(points)) })}
        />
      </td>
      <td className="mono tuning-preview">{preview.join(", ") || "—"}</td>
    </tr>
  );
}

export default function TuningGridForm({ data, onChange, disabled }: Props) {
  const totalCombos = useMemo(() => {
    const grid = rangesToSearchGrid(data.params, data.ranges);
    return Object.values(grid).reduce((acc, vals) => acc * Math.max(1, vals.length), 1);
  }, [data.params, data.ranges]);

  const setRow = (key: string, next: TuningRange) => {
    onChange({ ...data.ranges, [key]: next });
  };

  return (
    <div className="tuning-grid-form">
      <p className="tuning-grid-hint">
        Для каждого гиперпараметра задайте границы диапазона и число точек сетки (равномерная выборка).
        Настройки сохраняются отдельно для этого контура.
      </p>
      <div className="table-wrap">
        <table className="tuning-grid-table">
          <thead>
            <tr>
              <th>Параметр</th>
              <th>Мин</th>
              <th>Макс</th>
              <th>Точек</th>
              <th>Предпросмотр значений</th>
            </tr>
          </thead>
          <tbody>
            {data.params.map((spec) => (
              <ParamRow
                key={spec.key}
                spec={spec}
                row={data.ranges[spec.key] ?? spec.default}
                disabled={disabled}
                onChange={(next) => setRow(spec.key, next)}
              />
            ))}
          </tbody>
        </table>
      </div>
      <p className="tuning-grid-meta">
        Полный перебор: <strong>{totalCombos}</strong> комбинаций · при подборе используется
        случайный поиск по этой сетке на одном размеченном эпизоде
      </p>
    </div>
  );
}
