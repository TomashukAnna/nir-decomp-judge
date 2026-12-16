# Qwen-кодер для исправления требований

`decomp_judge.repair_coder` — отдельный компонент будущего pipeline. Он не
генерирует исходное приложение: на вход уже подаётся `app-v0`, созданное
кодером. Компонент создаёт изолированную копию `app-v1` и просит Qwen исправить
только требования, для которых судья вернул `FAIL`.

## Вход

- `--spec` — UTF-8 файл исходного ТЗ;
- `--repair-request` — JSON со списком невыполненных требований;
- `--app` — неизменяемая исходная папка приложения;
- `--output` — новая папка результата вне исходного приложения.

Минимальный `repair-request.json`:

```json
{
  "failed_requirements": [
    {
      "requirement_id": "R1",
      "criteria": "Пользователь может создать запись через форму",
      "reason": "В форме нет обработчика отправки",
      "evidence": [
        {"file": "src/Form.jsx", "line_start": 12, "line_end": 28}
      ]
    }
  ]
}
```

Для функционального судьи `evidence` может содержать номера наблюдений, например
`[3]`. Формат сохраняется для Qwen без подмены или интерпретации.

## Безопасные границы

OpenCode получает доступ только к копии в `<output>/app/`. Ему разрешены чтение,
поиск и редактирование; shell, `npm`, тесты, запуск приложения, сеть, доступ к
файлам окружения и внешним каталогам запрещены. `.env`, `node_modules` и
кэши Python не копируются. После
запуска runner проверяет контрольные суммы: исходная папка обязана остаться
неизменной, а копия должна содержать хотя бы одно изменение.

## Запуск

Без `--execute` выполняется проверка входов: ключ и модель не нужны.

```powershell
uv run python -m decomp_judge.repair_coder `
  --spec data/cases/26/specification.txt `
  --repair-request data/cases/26/repair-request.json `
  --app data/generated-apps/webgen-qwen-test101/<task-directory>
```

Настоящий запуск требует `LITELLM_API_KEY`, OpenCode 1.19.4 и новую папку
результата:

```powershell
uv run python -m decomp_judge.repair_coder `
  --executable data/tools/opencode/1.19.4/opencode.exe `
  --spec data/cases/26/specification.txt `
  --repair-request data/cases/26/repair-request.json `
  --app data/generated-apps/webgen-qwen-test101/<task-directory> `
  --output data/repair-runs/task-26-001 `
  --execute
```

В `<output>/` сохраняются рабочая копия `app/`, контрольные суммы до и после,
`changes.json`, трасса, ответ Qwen, токены, секунды и `repair-result.json`.
Тот же запуск записывается в MLflow. Результаты запуска и приложения остаются в
игнорируемой `data/`; в Git добавляются только конфигурации, код, тесты и
сводки с MLflow run ID.
