# Batch smoke: пять приложений WebGen-Bench test

Дата запуска: 2026-12-16. Batch проверяет, что pipeline способен последовательно
обрабатывать несколько уже сгенерированных приложений: извлечь ТЗ из
зафиксированного `test.jsonl`, подобрать карточки банка, провести статическое
судейство и при необходимости отправить только `FAIL` на исправление.

| Поле | Значение |
| --- | --- |
| Commit | `2f71000740a92e9c08b750662bfa6539fbaaa363` |
| Конфигурация | `configs/webgen-batch.yaml` |
| ТЗ | `data/webgen-handoff/source/test.jsonl` |
| Приложения | `data/generated-apps/webgen-qwen-test101/task-000001` … `task-000005` |
| Seed | 42 |
| Batch MLflow run | `6534f22fbad14c3aa1c36d2bd3ebe868` |

## Результаты задач

| WebGen ID | Выбранные карточки | Итоговый FAIL | Токены судьи | Секунды судьи | Parent run |
| --- | --- | ---: | ---: | ---: | --- |
| `000001` | `collection.search`, `report.generate`, `result.input_traceability`, `ui.background_color`, `ui.component_color` | 0 | 94 495 | 35,12 | `4c4b873f070341fc899c2fa009f4592b` |
| `000002` | `ui.background_color`, `ui.component_color` | 0 | 28 846 | 18,96 | `12ec5e51f4a24979a5be83f3559ed5d7` |
| `000003` | `ui.background_color`, `ui.component_color`, `view.drilldown` | 0 | 133 217 | 56,65 | `4432b0fd01d440519093403cfe39d20f` |
| `000004` | `ui.background_color`, `ui.component_color` | 0 | 39 357 | 35,49 | `89746dc8297b4f27867d952cf129a74d` |
| `000005` | `ui.background_color`, `ui.component_color`, `ui.responsive` | 0 | 41 282 | 28,31 | `a81a07e1a86d41138b69e7db49edfc44` |

Все пять задач завершились, и итоговые судейские вердикты не содержали `FAIL`.
Поэтому Qwen-кодер не запускался и исходные приложения не менялись. Это
подтверждает работу batch и связки selector→judge на пяти задачах, но не
подтверждает эффективность стадии исправления: для неё нужен отдельный набор
случаев, где судья находит хотя бы одно невыполненное требование.

Токены означают сумму `step_finish` событий OpenCode, а не полный счёт
провайдера. Сырые ответы, кэши, извлечённые ТЗ и папки результатов остаются в
игнорируемой `data/webgen-batch-runs/test-five-001/`.
