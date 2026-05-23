import pytest

from evaluate.metrics import match_inexact


def test_provided_example_inexact():
    """
    Тест на примере из технического задания.
    True: 100, 200, 400, 424
    Pred: 100, 110, 120, 190, 300, 310, 412
    Window: 50
    Ожидается: 
      TP = [100, 190, 412]
      FP = [110, 120, 300, 310]
      FN = [424]
    """
    true_alerts = [100, 200, 400, 424]
    pred_alerts = [100, 110, 120, 190, 300, 310, 412]
    window = 50

    tp, fp, fn = match_inexact(true_alerts, pred_alerts, window)

    assert tp == [100, 190, 412]
    assert fp == [110, 120, 300, 310]
    assert fn == [424]

def test_empty_inputs():
    """Проверка краевых условий с пустыми списками алертов."""
    # Оба списка пустые
    assert match_inexact([], [], window=50) == ([], [], [])
    
    # Нет предсказаний (все истинные уходят в пропущенные FN)
    assert match_inexact([100, 200], [], window=50) == ([], [], [100, 200])
    
    # Нет истинных аномалий (все предсказания уходят в ложные FP)
    assert match_inexact([], [100, 200], window=50) == ([], [100, 200], [])


def test_one_to_one_greedy_protection():
    """
    Важный тест на "прожорливость" алертов.
    Один предсказанный алерт НЕ должен закрывать собой два истинных.
    """
    true_alerts = [100, 105]
    pred_alerts = [102] 
    window = 10

    tp, fp, fn = match_inexact(true_alerts, pred_alerts, window)

    # 102 должен сопоставиться с кем-то ОДНИМ (с ближайшим, т.е. 100)
    # Второй истинный (105) должен остаться непокрытым и уйти в FN
    assert tp == [102]
    assert len(fp) == 0
    assert fn == [105]


@pytest.mark.parametrize("window, expected_tp_len", [
    (0, 1),   # Только идеальное совпадение 100-100
    (10, 2),  # Добавится пара 190-200 (diff 10)
    (15, 3),  # Добавится пара 412-400 (diff 12)
])
def test_window_size_influence(window, expected_tp_len):
    """Параметризованный тест: проверяем, как ширина окна влияет на количество TP."""
    true_alerts = [100, 200, 400]
    pred_alerts = [100, 190, 412]
    
    tp, _, _ = match_inexact(true_alerts, pred_alerts, window)
    assert len(tp) == expected_tp_len