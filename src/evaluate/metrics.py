from collections import defaultdict
from datetime import datetime
from typing import Iterable

from data import Alert, AlertKind, Timestamp


def _to_tick_series(alerts: Iterable[Timestamp]) -> list[float]:
    xs = list(alerts)
    if not xs:
        return []
    if all(isinstance(x, (int, float)) for x in xs):
        return [float(x) for x in xs]
    if all(isinstance(x, datetime) for x in xs):
        t0 = min(xs)
        return [(x - t0).total_seconds() for x in xs]
    raise TypeError(
        "Timestamps must be all int/float ticks or all datetime, "
        f"got mixed types: {type(xs[0])!r}"
    )


def _group_alerts(alerts: Iterable[Alert]) -> dict[tuple[str, AlertKind], list[Timestamp]]:
    """Группирует таймстампы алертов по ключу (sensorname, kind) и сортирует их."""
    groups = defaultdict(list)
    for a in alerts:
        groups[(a.sensorname, a.kind)].append(a.timestamp)
    
    # Сортируем таймстампы для корректной работы алгоритмов сопоставления
    for key in groups:
        groups[key].sort()
    return groups


def match_exact(alerts_true: Iterable[Timestamp], alerts_pred: Iterable[Timestamp]) -> tuple[list[Timestamp], list[Timestamp], list[Timestamp]]:
    """
    Точное совпадение (окно допуска = 0).
    Возвращает кортеж из трех списков таймстампов: (TP, FP, FN)
    """
    return match_inexact(alerts_true, alerts_pred, window=0)


def match_inexact(alerts_true: Iterable[Timestamp], alerts_pred: Iterable[Timestamp], window: int) -> tuple[list[Timestamp], list[Timestamp], list[Timestamp]]:
    """
    Неточное совпадение с окном допуска `window` тактов.
    Возвращает списки таймстампов:
        - true_positives: обнаруженные алерты (из выборки pred)
        - false_positives: ложные срабатывания (из выборки pred)
        - false_negatives: пропущенные аномалии (из выборки true)
    """
    true_raw = sorted(list(alerts_true))
    pred_raw = sorted(list(alerts_pred))
    if true_raw and pred_raw:
        if isinstance(true_raw[0], datetime):
            t0 = min(true_raw[0], pred_raw[0])
            true_ticks = [(x - t0).total_seconds() for x in true_raw]
            pred_ticks = [(x - t0).total_seconds() for x in pred_raw]
        else:
            true_ticks = [float(x) for x in true_raw]
            pred_ticks = [float(x) for x in pred_raw]
    else:
        true_ticks = _to_tick_series(true_raw)
        pred_ticks = _to_tick_series(pred_raw)

    true_sorted = true_ticks
    pred_sorted = pred_ticks

    tp_list: list[float] = []
    
    # Чтобы эффективно понять, какие элементы НЕ совпали, 
    # будем хранить индексы успешно сопоставленных элементов
    matched_true_indices = set()
    matched_pred_indices = set()
    
    t_idx = 0
    p_idx = 0
    
    # Линейное сопоставление методом двух указателей
    while t_idx < len(true_sorted) and p_idx < len(pred_sorted):
        t_val = true_sorted[t_idx]
        p_val = pred_sorted[p_idx]
        
        # Попали в окно допуска
        if abs(t_val - p_val) <= window:
            tp_list.append(p_val)  # Добавляем предсказанный момент в TP
            matched_true_indices.add(t_idx)
            matched_pred_indices.add(p_idx)
            
            t_idx += 1
            p_idx += 1
            
        # Предсказанный алерт слишком сильно отстал от истинного
        elif p_val < t_val - window:
            p_idx += 1
            
        # Истинный алерт остался далеко позади предсказанного
        else:
            t_idx += 1
            
    # Собираем элементы, которые не нашли себе пару
    fp_list = [pred_sorted[i] for i in range(len(pred_sorted)) if i not in matched_pred_indices]
    fn_list = [true_sorted[i] for i in range(len(true_sorted)) if i not in matched_true_indices]

    if true_raw and isinstance(true_raw[0], datetime):
        def _map_back(tick: float, source: list[Timestamp], ticks: list[float]) -> Timestamp:
            idx = ticks.index(tick)
            return source[idx]

        tp_out = [_map_back(t, pred_raw, pred_ticks) for t in tp_list]
        fp_out = [_map_back(t, pred_raw, pred_ticks) for t in fp_list]
        fn_out = [_map_back(t, true_raw, true_ticks) for t in fn_list]
        return tp_out, fp_out, fn_out

    return tp_list, fp_list, fn_list


def evaluate(
    alerts_true: Iterable[Alert], 
    alerts_pred: Iterable[Alert], 
    window: int = 50
) -> dict[tuple[str, AlertKind], dict[str, float]]:
    """
    Рассчитывает метрики сопоставления отдельно для каждой пары (sensorname, kind).
    
    Возвращает словарь, где:
        Ключ: (sensorname, kind)
        Значение: словарь со списками TP, FP, FN и рассчитанными Precision, Recall
    """
    # Используем готовую функцию группировки
    true_groups = _group_alerts(alerts_true)
    pred_groups = _group_alerts(alerts_pred)
    
    # Собираем все уникальные комбинации (sensorname, kind), которые есть в данных
    all_keys = set(true_groups.keys()).union(pred_groups.keys())
    
    # Карта результатов по каждой паре
    metrics_map = {}
    
    for key in all_keys:
        g_true = true_groups.get(key, [])
        g_pred = pred_groups.get(key, [])
        
        # match_inexact теперь возвращает списки таймстампов: (tp_list, fp_list, fn_list)
        tp_list, fp_list, fn_list = match_inexact(g_true, g_pred, window)
        
        # Считаем метрики на основе длин полученных списков
        tp = len(tp_list)
        fp = len(fp_list)
        fn = len(fn_list)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        
        # Записываем все детальные метрики для конкретной группы
        metrics_map[key] = {
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "Precision": precision,
            "Recall": recall
        }
        
    return metrics_map


def aggregate_metrics(
    metrics_map: dict[tuple[str, AlertKind], dict[str, float]],
) -> dict[str, float]:
    """Сводные TP/FP/FN, Precision, Recall и F1 по всем группам."""
    tp = sum(m["TP"] for m in metrics_map.values())
    fp = sum(m["FP"] for m in metrics_map.values())
    fn = sum(m["FN"] for m in metrics_map.values())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "TP": float(tp),
        "FP": float(fp),
        "FN": float(fn),
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }