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
| time | number \| null | Время; для T80 требуется протокол стабильности | hour |  | device_id, stability_protocol |
| stabilized_PCE | number \| null | Стабилизированная эффективность при MPP; отдельно от J-V PCE | percent |  | device_id, measurement_id |
| stabilized_PCE: подтверждение шкалы | text/header | Исходная единица либо scale + scale_evidence; иначе ambiguous | percent | нормализация | источник записи |
| J_MPP | number \| null | Плотность тока в рабочей точке MPP; не Jsc | mA/cm^2 |  | device_id, measurement_id |
| V_MPP | number \| null | Напряжение в рабочей точке MPP; не Voc | V |  | device_id, measurement_id |
| Jsc_EQE | number \| null | Интегральная плотность фототока из EQE; отдельно от J-V Jsc | mA/cm^2 |  | device_id, measurement_id |
| relative_PCE_improvement | number \| null | Относительный прирост эффективности; не абсолютная PCE | percent |  | device_id, measurement_id |
| relative_PCE_improvement: подтверждение шкалы | text/header | Исходная единица либо scale + scale_evidence; иначе ambiguous | percent | нормализация | источник записи |

## Контекст обязательных проверок

- `solar.pce_consistency`: поля Voc, Jsc, FF, Pin, PCE; контекст device_id, measurement_id, scan_direction, statistic. Источник: ВИНИТИ+ЮФУ.pdf, стр. 6: порог 3% отн..
- `solar.champion_mean`: поля PCE; контекст batch_id, scan_direction, spectrum, light_intensity, certified, measurement_type. Источник: План: champion и mean в одной партии.

Для сопоставления обязательны: material_class, device_type, spectrum, light_intensity, active_area, area_unit, area_definition, statistic, scan_direction, certified, measurement_type.

Идентификаторы сущностей разрешает вызывающий код; неизвестные значения остаются null. Составной ключ записи: (domain, publication_id, record_id).
