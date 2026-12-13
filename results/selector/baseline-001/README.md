# Оценка baseline selector

- MLflow run: `bb6627a1405f4d99a7f3f861b502d4d8`
- Commit: `8ecee28ac1d6082bbdc5419d2b9f4ac8cd7f0874`
- Configuration: `configs\selector-evaluation.yaml`
- Seed: `42`
- Tasks: 20
- Micro precision: 0.917
- Micro recall: 0.478
- Micro F1: 0.629
- Exact match: 0.000

`comparisons.json` содержит предсказание и ручной набор шаблонов для каждого ТЗ.

## Интерпретация

Baseline намеренно консервативен: его высокая micro-precision (0.917) означает,
что лишние шаблоны выбираются редко, но micro-recall (0.478) показывает, что он
пропускает значительную часть применимых шаблонов. В среднем выбрано 3.0 шаблона
на ТЗ при 5.75 в ручной разметке; ни одно ТЗ не совпало с ручным набором полностью.

Наиболее частые пропуски: `collection.browse` (10), `entity.update` (5),
`history.view` (5), `result.input_traceability` (4) и `ui.component_color` (4).
Пять ложных срабатываний связаны с неоднозначными словами: `input`, `real-time`,
`appointment`, `payment methods` и `shopping`. Например, «multiple payment methods»
описывает управление способами оплаты, а не обязательную возможность оплатить заказ.

Это измерение baseline, а не настройка selector: правила и порог после просмотра
этих 20 ТЗ не менялись. Следующий вариант selector следует сравнивать с тем же
контрольным набором; для обучения классификатора потребуется отдельная разметка.
