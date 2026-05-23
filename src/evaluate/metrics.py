from collections import defaultdict
from typing import Iterable

from data import Alert, AlertKind, Timestamp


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
    # Сортируем списки по времени для корректного линейного прохода
    true_sorted: list[Timestamp] = sorted(list(alerts_true))
    pred_sorted: list[Timestamp] = sorted(list(alerts_pred))
    
    tp_list: list[Timestamp] = []
    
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