# Исследование selector-а требований

## Цель

Selector получает **только текст нового англоязычного ТЗ** и выбирает применимые
карточки из [банка требований](../../configs/requirement-bank.json). Ручная
разметка используется лишь после выбора — для оценки качества. Цель selector-а
не ограничивается явными функциями: он должен также подбирать обоснованные
неявные требования, которые полезно проверить у слабого генератора приложений.

## Что сравнивалось

| Вариант | Механизм |
| --- | --- |
| `rules_tfidf` | Правила применимости карточек и лексическое сопоставление. |
| `global_e5` | Семантическая близость ТЗ и английского `selector_text` карточек с E5. |
| `facet_e5` | E5 с предварительной маршрутизацией по функциональным граням. |
| `qwen_facet_e5` | Qwen выбирает функциональные грани, затем E5 выбирает карточки банка. |

Код вариантов: [rules selector](../../src/decomp_judge/requirement_selector.py),
[E5 selector](../../src/decomp_judge/embedding_selector.py),
[facet router](../../src/decomp_judge/facet_router.py),
[Qwen router](../../src/decomp_judge/qwen_router.py),
[общий runner](../../src/decomp_judge/selector_study.py). Настройки зафиксированы
в [selector-study.yaml](../../configs/selector-study.yaml). Вызовы Qwen и E5
кэшируются только локально и в Git не сохраняются.

## Как пришли к финальному сравнению

1. Сначала сравнили правила, E5, facet-E5 и Qwen + facet + E5 на development.
   Qwen выбирал больше кандидатов и имел лучший F1, но часть его дополнительных
   карточек отсутствовала в первой ручной разметке.
2. Эти карточки были вручную просмотрены. Принятые обоснованные карточки внесены
   в development-эталон; ход аудита сохранён в
   [qwen-candidates-review.md](qwen-candidates-review.md).
3. В правила применимости добавили две прозрачные охранные проверки:
   `result.input_traceability` и `data.persistence`. Они помогают находить
   логически следующие, а не только дословно названные требования. Правила и
   тесты находятся в [requirement_selector.py](../../src/decomp_judge/requirement_selector.py)
   и [test_requirement_selector.py](../../tests/test_requirement_selector.py).
4. После этого из чистого коммита выполнены один development-запуск и один
   финальный запуск на отложенной разметке. После финального запуска параметры,
   банк и правила не менялись.

## Результаты с MLflow

Все числа ниже имеют воспроизводимый запуск MLflow и сохранённый JSON-артефакт.
`Precision` отвечает за отсутствие лишних карточек, `recall` — за полноту,
`F1` объединяет оба свойства. `Implicit recall` — полнота только по вручную
помеченным неявным карточкам.

### Development: 36 ТЗ

Коммит `dea43942a5dbe4a2eb4ce274be1ea8063e146c08`, seed `42`,
MLflow run `a175829a09b54f89a2b39f172a1ff64c`,
артефакт [study-development-qwen-reviewed.json](study-development-qwen-reviewed.json).

| Вариант | Precision | Recall | F1 | Implicit recall | Карточек/ТЗ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rules + TF-IDF | 0.769 | 0.403 | 0.528 | 0.200 | 3.36 |
| Global E5 | 0.769 | 0.403 | 0.528 | 0.200 | 3.36 |
| Facet E5 | 0.769 | 0.403 | 0.528 | 0.200 | 3.36 |
| **Qwen + facet + E5** | **0.808** | **0.511** | **0.626** | **0.733** | 4.06 |

### Отложенная проверка: 20 ТЗ

Коммит `dea43942a5dbe4a2eb4ce274be1ea8063e146c08`, seed `42`,
MLflow run `913603b82679413d80ef9539f4dbd5c6`,
артефакт [study-test-qwen-final.json](study-test-qwen-final.json).

| Вариант | Precision | Recall | F1 | Карточек/ТЗ |
| --- | ---: | ---: | ---: | ---: |
| Rules + TF-IDF | **0.833** | 0.478 | 0.608 | 3.30 |
| Global E5 | **0.833** | 0.478 | 0.608 | 3.30 |
| Facet E5 | **0.833** | 0.478 | 0.608 | 3.30 |
| **Qwen + facet + E5** | 0.806 | **0.504** | **0.620** | 3.60 |

В отложенной разметке не были отдельно помечены неявные карточки, поэтому
`implicit_recall = 0` в JSON означает нулевой знаменатель, а не нулевую
способность Qwen находить неявные требования.

## Решение и ограничение вывода

Финальным selector-ом для следующего эксперимента выбран **Qwen + facet + E5**.
Он лидирует по F1 и recall как на development, так и на отложенной разметке;
на development он также заметно лучше на вручную отмеченных неявных карточках.
Цена выбора — чуть больше карточек и несколько ниже precision на отложенной
проверке. Это осознанный компромисс: задача банка — подсветить судье
неочевидные места, а не выбрать минимальное число требований.

Этот результат оценивает только корректность подбора карточек из банка. Он ещё
не доказывает рост качества приложений. Следующий отдельный эксперимент
сравнит генератор без судьи, с обычным судьёй и с декомпозиционным судьёй;
там будут измерены независимое качество WebGen и стоимость в токенах.

## Воспроизведение

Нужен `LITELLM_API_KEY` в окружении. Запуски делают сетевые вызовы к E5 и Qwen;
ответы кэшируются в игнорируемом `data/selector-cache/`.

```powershell
uv run python -m decomp_judge.selector_study `
  --config configs/selector-study.yaml `
  --split development `
  --output results/selector/study-development-qwen-reviewed.json

uv run python -m decomp_judge.selector_study `
  --config configs/selector-study.yaml `
  --split test `
  --output results/selector/study-test-qwen-final.json
```
