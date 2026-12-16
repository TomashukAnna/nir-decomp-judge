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

Далее в `repair/` лежат результаты ограниченного цикла из
[`repair-pipeline.md`](repair-pipeline.md). В корневом `pipeline-summary.json`
сведены ID родительского запуска, число выбранных требований и итоговая версия
приложения. Все три уровня записываются в MLflow как вложенные запуски.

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

Команда работает с одним приложением. Массовый запуск 101 задач будет отдельным
orchestrator-ом: он должен извлечь соответствующее ТЗ из зафиксированного
`test.jsonl`, запускать задачи последовательно и собрать таблицу с MLflow run
ID, токенами, секундами и итоговыми вердиктами. Такой запуск пока не следует
начинать до согласования бюджета и протокола сравнения.
