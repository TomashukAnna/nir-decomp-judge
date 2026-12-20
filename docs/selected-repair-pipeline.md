# Pipeline с подбором требований из банка

`decomp_judge.selected_repair_pipeline` связывает три независимые части:

```text
ТЗ → Qwen + facet + E5 selector → фиксированный чек-лист →
судья → Qwen-кодер → повторный судья
```

На вход подаются только текст ТЗ и папка уже сгенерированного приложения.
Selector использует английский текст ТЗ, train-derived банк и функциональную
таксономию. Он не читает ручные требования или результаты WebGen-Bench test.

## Что сохраняется

В новой папке `--output` сначала создаётся `selection/`:

- `selected-requirements.json` — полный след выбора: ID карточек, критерии,
  правило проверки, сходство и выбранные Qwen фасеты;
- `judge-requirements.json` — только `requirement_id` и `criteria`. Этот файл
  становится неизменяемым чек-листом для всех последующих итераций одного
  приложения.
- `tokens.json` — отдельно usage E5 и Qwen-router, cache hits и их сумма.
  При cache hit токены не добавляются: сохраняется только счётчик попаданий.

Далее в `repair/` лежат результаты ограниченного цикла из
[`repair-pipeline.md`](repair-pipeline.md). В корневом `pipeline-summary.json`
сведены ID родительского запуска, число выбранных требований, итоговая версия
приложения и четыре раздельные метрики: `selector_tokens`, `judge_tokens`,
`selector_and_judge_tokens` и `repair_tokens`. Все три уровня записываются в
MLflow как вложенные запуски.

## Запуск одного приложения

Без `--execute` команда проверяет пути и конфигурации; ключ и модели не нужны:

```powershell
uv run python -m decomp_judge.selected_repair_pipeline `
  --spec data/judge-input/task26/spec.txt `
  --app data/generated-apps/webgen-qwen-test101/task-000027/app `
  --task webgen-000027
```

Реальный запуск требует OpenCode 1.19.4, `LITELLM_API_KEY` и новую папку
результата:

```powershell
$env:LITELLM_API_KEY = [Environment]::GetEnvironmentVariable('LITELLM_API_KEY', 'User')

uv run python -m decomp_judge.selected_repair_pipeline `
  --executable data/tools/opencode/1.19.4/opencode.exe `
  --spec data/judge-input/task26/spec.txt `
  --app data/generated-apps/webgen-qwen-test101/task-000027/app `
  --task webgen-000027 `
  --output data/selected-pipeline-runs/webgen-000027-001 `
  --execute
```

## Небольшой batch WebGen

`decomp_judge.webgen_batch` извлекает ТЗ по `id` из зафиксированного `test.jsonl`
и сопоставляет его с `task-<id>/app`. Задачи идут последовательно: каждая
получает отдельный вложенный MLflow run и собственную папку результата, а в
`batch-summary.json` остаётся одна строка на задачу.

Сначала можно проверить пять задач без вызова моделей:

```powershell
uv run python -m decomp_judge.webgen_batch `
  --test-jsonl data/webgen-handoff/source/test.jsonl `
  --apps-root data/generated-apps/webgen-qwen-test101 `
  --task-id 000001 --task-id 000002 --task-id 000003 `
  --task-id 000004 --task-id 000005
```

Для реального запуска добавляются `--executable`, `--output` и `--execute`.
Пять задач — это техническая проверка перед экспериментом на всём наборе; не
следует запускать 101 задачу до согласования бюджета, лимита исправлений и
протокола сравнения.
