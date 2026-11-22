"""Лучший проверенный режим боевого прогона (отчёт docs/verification/summary_2026-11-22.md).

Применяется при запуске `cli.py` как программы (вручную, из scripts/run_round.sh и из интерфейса): переменная
задаётся, только если её нет в окружении, поэтому любую можно переопределить, например `VINITI_PART_WORKERS=1`.
В самом коде флаги по умолчанию выключены — на этом построены тесты; импорт модулей окружение не меняет.
"""
from __future__ import annotations

import os

BEST = {
    "VINITI_TOLERANT": "1",        # сбой части или этапа не останавливает статью
    "VINITI_CHARTS": "on",         # чтение значений с графиков (кэш data/cache/charts/)
    "VINITI_RECALL": "1",          # результаты из ячеек таблиц и добор пропущенных чисел
    "VINITI_PART_WORKERS": "4",    # части этапа — параллельно
    "VINITI_PRESUME_SCOPE": "1",   # приём статьи, если не найдены только признаки presumed
    "KIE_NO_THINK_STAGES": "publication_materials,publication_datasets_tasks,configurations",
}


def apply(environ=None) -> dict[str, str]:
    """Задать недостающие переменные лучшего режима; вернуть те, что были заданы."""
    environ = os.environ if environ is None else environ
    applied = {}
    for name, value in BEST.items():
        if name not in environ:
            environ[name] = value
            applied[name] = value
    return applied
