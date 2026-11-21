# Паспорт полей: rag

Источник: domains/rag/rules.yaml. Генерируется автоматически.

| Поле | Тип | Назначение | Приведённая единица / шкала | Нужно для | Контекст сравнения |
|---|---|---|---|---|---|
| Recall | number \| null | Доля найденных релевантных объектов | dimensionless | rag.scale, rag.recall_monotonicity | task_id, dataset_id, dataset_split, protocol_id, metric_variant, k |
| Recall: подтверждение шкалы | text/header | Исходная единица либо scale + scale_evidence; иначе ambiguous | fraction | нормализация | источник записи |
| Precision | number \| null | Доля релевантных среди найденных объектов | dimensionless | rag.scale | task_id, dataset_id, dataset_split, protocol_id, metric_variant, k |
| Precision: подтверждение шкалы | text/header | Исходная единица либо scale + scale_evidence; иначе ambiguous | fraction | нормализация | источник записи |
| F1 | number \| null | Гармоническое среднее precision и recall | dimensionless | rag.scale | task_id, dataset_id, dataset_split, protocol_id, metric_variant, k |
| F1: подтверждение шкалы | text/header | Исходная единица либо scale + scale_evidence; иначе ambiguous | fraction | нормализация | источник записи |
| MRR | number \| null | Средний обратный ранг | dimensionless | rag.scale | task_id, dataset_id, dataset_split, protocol_id, metric_variant, k |
| MRR: подтверждение шкалы | text/header | Исходная единица либо scale + scale_evidence; иначе ambiguous | fraction | нормализация | источник записи |
| nDCG | number \| null | Нормализованный дисконтированный накопленный выигрыш | dimensionless | rag.scale | task_id, dataset_id, dataset_split, protocol_id, metric_variant, k |
| nDCG: подтверждение шкалы | text/header | Исходная единица либо scale + scale_evidence; иначе ambiguous | fraction | нормализация | источник записи |
| Accuracy | number \| null | Доля правильных ответов в явно заданной задаче и варианте оценки | dimensionless | rag.scale | task_id, metric_variant, configuration_id, k, statistic |
| Accuracy: подтверждение шкалы | text/header | Исходная единица либо scale + scale_evidence; иначе ambiguous | fraction | нормализация | источник записи |
| chunk_size | number \| null | Размер чанка в явно указанной единице | явно заданная единица | rag.chunk_overlap | configuration_id, tokenizer |
| chunk_overlap | number \| null | Размер перекрытия соседних чанков | явно заданная единица | rag.chunk_overlap | configuration_id, tokenizer |
| latency | number \| null | Задержка при указанных условиях измерения | ms |  | protocol_id, configuration_id |

## Контекст обязательных проверок

- `rag.scale`: поля см. назначение полей; контекст одна запись. Источник: Определения нормированных метрик; план, Роль 4.
- `rag.k`: поля см. назначение полей; контекст одна запись. Источник: План: k=0 допускается в явно указанной абляции без контекста.
- `rag.recall_monotonicity`: поля см. назначение полей; контекст task_id, dataset_id, dataset_version, dataset_split, protocol_id, metric_variant, configuration_id, experiment_id, query_set_id, relevance_definition. Источник: План: Recall@k при одинаковых внутренних условиях.
- `rag.chunk_overlap`: поля см. назначение полей; контекст configuration_id. Источник: План: chunk_overlap < chunk_size при известных единицах.

Для сопоставления обязательны: task_id, dataset_id, dataset_version, dataset_split, protocol_id, metric_variant, metric_direction.

Идентификаторы сущностей разрешает вызывающий код; неизвестные значения остаются null. Составной ключ записи: (domain, publication_id, record_id).
