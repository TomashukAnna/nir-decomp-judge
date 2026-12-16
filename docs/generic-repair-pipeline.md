# Вариант 2: общий судья без банка требований

`decomp_judge.generic_repair_pipeline` — контрольный вариант для сравнения с
судьёй, который получает требования из банка. Он получает только ТЗ и папку
приложения. Ни selector, ни банк, ни WebGen приёмочные кейсы в него не входят.

```text
ТЗ + приложение → общий критик → замечания G1, G2, … →
Qwen-кодер → повторный общий критик
```

Общий критик сам выбирает, что искать в ТЗ. Он возвращает только конкретные
`FAIL`-замечания, подтверждённые кодом и строками файлов. Если явных нарушений
не найдено, возвращается пустой список и кодер не вызывается. Замечания с
некорректными ID, лишними полями, несуществующими файлами или неверными строками
не передаются кодеру: critic получает до трёх попыток исправить JSON.

Кодер создаёт изолированную копию приложения и исправляет только замечания
критика. Максимум — две итерации исправления и три проверки критика. Исходная
папка приложения не меняется.

## Запуск

Без `--execute` проверяются пути и конфигурация:

```powershell
uv run python -m decomp_judge.generic_repair_pipeline `
  --spec data/judge-input/task26/spec.txt `
  --app data/generated-apps/webgen-qwen-test101/task-000027/app
```

Для реального запуска нужны OpenCode 1.19.4, `LITELLM_API_KEY` и новая папка
результата:

```powershell
$env:LITELLM_API_KEY = [Environment]::GetEnvironmentVariable('LITELLM_API_KEY', 'User')

uv run python -m decomp_judge.generic_repair_pipeline `
  --executable data/tools/opencode/1.19.4/opencode.exe `
  --config configs/generic-repair-pipeline.yaml `
  --spec data/judge-input/task26/spec.txt `
  --app data/generated-apps/webgen-qwen-test101/task-000027/app `
  --output data/generic-pipeline-runs/webgen-000027-001 `
  --execute
```

В `pipeline-summary.json` находятся число замечаний и ссылки на дочерние
MLflow-запуски. Сырые логи и исправленные приложения остаются в игнорируемой
`data/`; в Git добавляются код, тесты, конфигурации и воспроизводимые сводки с
MLflow run ID.
