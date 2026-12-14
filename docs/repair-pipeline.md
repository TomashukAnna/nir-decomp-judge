# Цикл «судья → исправление → повторная проверка»

`decomp_judge.repair_pipeline` связывает уже готовые компоненты в один
ограниченный цикл. Он получает ТЗ, заранее подобранный список требований и
первую версию приложения. На этом этапе selector не вызывается внутри скрипта:
его результат передаётся через `--requirements`. Это позволяет отдельно
проверять качество подбора требований и качество исправлений.

## Что делает один запуск

1. Статический агентный судья оценивает текущую версию приложения.
2. Из его отчёта берутся только требования с вердиктом `FAIL`.
3. Qwen-кодер получает ТЗ, эти требования и свидетельства, создаёт новую
   изолированную копию приложения и исправляет её.
4. Судья проверяет именно новую копию. Цикл прекращается, когда `FAIL` не
   осталось либо исчерпан лимит исправлений.

Исходная папка приложения не изменяется. Каждая версия находится внутри папки
результата, например `iteration-00/repair/app/`. В `pipeline-summary.json`
сохраняются номера дочерних MLflow-запусков, количество `FAIL` и путь к
последней версии приложения. В MLflow создаётся родительский запуск pipeline и
вложенные запуски судьи и кодера.

## Запуск

Без `--execute` проверяются пути, ТЗ и список требований; ключ и модель не
нужны:

```powershell
uv run python -m decomp_judge.repair_pipeline `
  --spec data/cases/26/specification.txt `
  --requirements data/cases/26/requirements.json `
  --app data/generated-apps/webgen-qwen-test101/<task-directory>
```

Настоящий запуск требует `LITELLM_API_KEY`, OpenCode 1.19.4 и новую папку
результата вне исходного приложения:

```powershell
$env:LITELLM_API_KEY = [Environment]::GetEnvironmentVariable('LITELLM_API_KEY', 'User')

uv run python -m decomp_judge.repair_pipeline `
  --executable data/tools/opencode/1.19.4/opencode.exe `
  --spec data/cases/26/specification.txt `
  --requirements data/cases/26/requirements.json `
  --app data/generated-apps/webgen-qwen-test101/<task-directory> `
  --output data/pipeline-runs/task-26-001 `
  --execute
```

Параметр `max_repair_iterations` в
[`configs/repair-pipeline.yaml`](../configs/repair-pipeline.yaml) по умолчанию
равен двум: следовательно, судья может выполниться не более трёх раз — до
первого исправления, после первого и после второго.

Результаты приложения и трассы остаются в игнорируемой `data/`. В Git попадают
код, конфигурация, тесты и короткая сводка эксперимента с MLflow run ID.
