# Паспорт полей: solar

Источник: domains/solar/rules.yaml. Генерируется автоматически.

| Поле | Тип | Назначение | Приведённая единица / шкала | Нужно для | Контекст сравнения |
|---|---|---|---|---|---|
| Voc | number \| null | Напряжение холостого хода | V | solar.pce_consistency | device_id, measurement_id, scan_direction, illumination |
| Jsc | number \| null | Плотность тока короткого замыкания | mA/cm^2 | solar.pce_consistency | device_id, measurement_id, scan_direction, illumination |
| FF | number \| null | Фактор заполнения | percent | solar.pce_consistency | device_id, measurement_id, scan_direction, illumination |
| FF: подтверждение шкалы | text/header | Исходная единица либо scale + scale_evidence; иначе ambiguous | percent | нормализация | источник записи |
| PCE | number \| null | Эффективность преобразования энергии | percent | solar.pce_consistency, solar.champion_mean | device_id, measurement_id, scan_direction, illumination, statistic |
| PCE: подтверждение шкалы | text/header | Исходная единица либо scale + scale_evidence; иначе ambiguous | percent | нормализация | источник записи |
| Pin | number \| null | Плотность мощности падающего излучения | mW/cm^2 | solar.pce_consistency | device_id, measurement_id, illumination |
| Eg | number \| null | Ширина запрещённой зоны | eV |  | material_id |
| thickness | number \| null | Толщина слоя | nm |  | device_id |
| area | number \| null | Площадь прибора | cm^2 |  | device_id, area_definition |
| time | number \| null | Момент измерения стабильности | hour |  | device_id, stability_protocol |
| T80 | number \| null | Время до 80% исходной PCE; требуется протокол стабильности | hour |  | device_id, stability_protocol |
| Rs | number \| null | Последовательное сопротивление | ohm*cm^2 |  | device_id, measurement_id |
| Rsh | number \| null | Шунтирующее сопротивление | ohm*cm^2 |  | device_id, measurement_id |
| HI | number \| null | Индекс гистерезиса | percent |  | device_id, measurement_id |
| HI: подтверждение шкалы | text/header | Исходная единица либо scale + scale_evidence; иначе ambiguous | percent | нормализация | источник записи |
| retained_PCE | number \| null | Доля сохранённой PCE после старения | percent |  | device_id, measurement_id, stability_protocol |
| retained_PCE: подтверждение шкалы | text/header | Исходная единица либо scale + scale_evidence; иначе ambiguous | percent | нормализация | источник записи |
| Voc_deficit | number \| null | Дефицит напряжения холостого хода; вне списка оценки организаторов | V |  | device_id, material_id |
| stabilized_PCE | number \| null | Стабилизированная эффективность при MPP; отдельно от J-V PCE | percent |  | device_id, measurement_id |
| stabilized_PCE: подтверждение шкалы | text/header | Исходная единица либо scale + scale_evidence; иначе ambiguous | percent | нормализация | источник записи |
| Jmpp | number \| null | Плотность тока в рабочей точке MPP; не Jsc | mA/cm^2 |  | device_id, measurement_id |
| Vmpp | number \| null | Напряжение в рабочей точке MPP; не Voc | V |  | device_id, measurement_id |
| Jsc_EQE | number \| null | Интегральная плотность фототока из EQE; отдельно от J-V Jsc | mA/cm^2 |  | device_id, measurement_id |
| relative_PCE_improvement | number \| null | Относительный прирост эффективности; не абсолютная PCE | percent |  | device_id, measurement_id |
| relative_PCE_improvement: подтверждение шкалы | text/header | Исходная единица либо scale + scale_evidence; иначе ambiguous | percent | нормализация | источник записи |

## Контекст обязательных проверок

- `solar.pce_consistency`: поля Voc, Jsc, FF, Pin, PCE; контекст scan_direction, statistic. Источник: ВИНИТИ+ЮФУ.pdf, стр. 6: порог 3% отн..
- `solar.champion_mean`: поля PCE; контекст одна запись. Источник: План: champion ≥ mean для одного прибора/партии при одинаковых условиях.

Для сопоставления обязательны: material_class, device_type, spectrum, light_intensity, intensity_unit, active_area, area_unit, area_definition, statistic, scan_direction, certified, measurement_type.

Идентификаторы сущностей разрешает вызывающий код; неизвестные значения остаются null. Составной ключ записи: (domain, publication_id, record_id).
