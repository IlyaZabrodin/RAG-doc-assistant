# RAG Doc Assistant — ассистент по документам с измеримым качеством ответов

Production-ориентированный RAG-сервис (Retrieval-Augmented Generation): загружаете
PDF/TXT/MD документы, задаёте вопросы на естественном языке, получаете ответы
**со ссылками на источники** — и, что важнее всего, можете **измерить** качество
этих ответов через автоматизированный пайплайн оценки RAGAS, который сравнивает
разные конфигурации ретривала между собой.

Смысл проекта не в "ещё одном чате с PDF". Смысл — в инженерии вокруг него: чистая
слоистая архитектура, всё конфигурируется через переменные окружения, Docker, тесты,
и evaluation-харнесс, который превращает «мне кажется, стало лучше» в «context
precision выросла с X до Y».

## Возможности

- **Пайплайн загрузки**: PDF (постранично) / TXT / MD → рекурсивный chunking с
  перекрытием → мультиязычные эмбеддинги → Qdrant
- **Обоснованные ответы**: каждый ответ цитирует пронумерованные источники `[1]`,
  `[2]` с привязкой к файлу и странице; модель проинструктирована отказываться
  отвечать, если в контексте нет ответа
- **Автоматизированная оценка**: метрики RAGAS (faithfulness, answer relevancy,
  context precision) на воспроизводимом eval-наборе, сравнение нескольких
  конфигураций ретривала
- **Независимость от провайдера**: по умолчанию локальный стек (Ollama +
  open-source эмбеддинги + self-hosted Qdrant), переключение на OpenAI одной
  переменной окружения
- **Разворачивается одной командой**: `docker compose up`
- Работает с русско- и англоязычными документами (multilingual-e5)

## Архитектура

```
                    ┌─────────────────────────────────────────────┐
  PDF/TXT/MD ──────►│ loaders ─► chunker ─► embedder ─► Qdrant    │  загрузка
                    └─────────────────────────────────────────────┘
                    ┌─────────────────────────────────────────────┐
  вопрос ──────────►│ embed query ─► vector search ─► top-k chunks│  ретривал
                    │      └─► numbered context ─► LLM ─► answer  │  генерация
                    └─────────────────────────────────────────────┘
                    ┌─────────────────────────────────────────────┐
  configs/eval/*.yaml ─► isolated index per config ─► RAGAS judge │  оценка
                    │  ─► faithfulness / relevancy / precision    │
                    └─────────────────────────────────────────────┘
```

Слои: `ingestion/` и `vectorstore.py`/`embeddings.py`/`llm.py` — независимые
адаптеры; `pipeline.py` — корень композиции; `api/` — тонкая FastAPI-обёртка.
Evaluation-скрипт использует **тот же самый** класс `RAGPipeline`, что и API —
то, что измеряется, то и работает в проде.

## Быстрый старт

Требуется: Python 3.11+, Docker, [Ollama](https://ollama.com) на хосте.

```bash
# 1. LLM (локально, бесплатно)
ollama pull qwen2.5:7b

# 2. Векторная БД
docker compose up -d qdrant

# 3. Python-окружение
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 4. Запуск API + UI  →  http://localhost:8000
make run
```

Загрузить документы можно через UI или CLI/API:

```bash
python scripts/ingest.py data/docs            # индексация директории
curl -X POST localhost:8000/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "Сколько дней отпуска положено сотруднику?"}'
```

### Полностью в Docker

```bash
docker compose up --build            # qdrant + api, Ollama остаётся на хосте
# либо полностью в контейнерах (CPU inference):
docker compose --profile ollama up --build
docker compose exec ollama ollama pull qwen2.5:7b
```

### Переключение на облачную LLM

```bash
export RAG_LLM_PROVIDER=openai RAG_OPENAI_API_KEY=sk-...   # и всё
```

## Оценка качества

В репозитории есть готовый воспроизводимый eval-набор: синтетический корпус
(`data/eval/corpus/`, документы вымышленной компании) и 10 фактологических
вопросов с эталонными ответами (`data/eval/questions.jsonl`). Для каждого конфига
из `configs/eval/` создаётся изолированная коллекция в Qdrant, корпус
переиндексируется с нуля, все вопросы прогоняются через реальный пайплайн, а
ответы оцениваются через RAGAS:

| метрика | что показывает |
|---|---|
| **faithfulness** | обоснован ли ответ найденным контекстом (нет ли галлюцинаций)? |
| **answer relevancy** | отвечает ли ответ на заданный вопрос? |
| **context precision** | попали ли релевантные чанки в топ выдачи ретривала? |

```bash
make eval          # или: python scripts/evaluate.py
```

На выходе: сравнительная таблица в консоли + `eval_results/report.md` + CSV с
детализацией по каждому вопросу.

### Результаты

Judge: `ollama/qwen2.5:7b` (локально), 10 вопросов на конфиг, 2026-07-09:

| config | faithfulness | answer_relevancy | context_precision |
|---|---|---|---|
| baseline (chunk 800 / overlap 150 / k=3) | 0.883 | **0.901** | **1.000** |
| small_chunks_k5 (chunk 400 / overlap 80 / k=5) | **1.000** | 0.881 | 0.992 |

Вывод: мелкие чанки с более широким ретривалом дают идеальную faithfulness —
каждое утверждение в ответах обосновано найденным контекстом. Просадка
answer_relevancy/context_precision (−0.02/−0.008) на выборке из 10 вопросов —
в пределах шума судьи.

Примечания:
- Если задан `RAG_OPENAI_API_KEY`, судьёй выступает `gpt-4o-mini` (рекомендуется
  для финальных цифр, стоит центы за прогон). Без него судит локальная модель
  через Ollama — бесплатно, но шумнее.
- Чтобы добавить свой эксперимент: положите YAML в `configs/eval/` (chunk size,
  overlap, top-k, embedding model) и перезапустите.

## API

| метод | путь | описание |
|---|---|---|
| `GET` | `/api/health` | liveness-проверка |
| `GET` | `/api/stats` | размер индекса, активные модели |
| `POST` | `/api/documents` | multipart-загрузка → chunking → эмбеддинги → индексация |
| `POST` | `/api/ask` | `{question, top_k?}` → `{answer, sources[]}` |

Интерактивная документация: `http://localhost:8000/docs` (OpenAPI).

## Конфигурация

Все настройки — переменные окружения с префиксом `RAG_` (см. `.env.example`):
провайдер (`ollama`/`openai`), названия моделей, URL Qdrant, размер/перекрытие
чанков, top-k.

## Структура проекта

```
src/ragdoc/          основной пакет (src-layout)
  ingestion/         загрузчики (pdf/txt/md) + рекурсивный chunker
  embeddings.py      обёртка над sentence-transformers (обработка e5-префиксов)
  vectorstore.py     адаптер Qdrant — смена БД = переписать один файл
  llm.py             протокол BaseLLM: Ollama / OpenAI-совместимые
  prompts.py         построение промпта с обоснованием и цитированием
  pipeline.py        RAGPipeline: единственный корень композиции
  api/               FastAPI-приложение и роуты
  static/            чат-интерфейс без зависимостей
scripts/             ingest.py (CLI), evaluate.py (сравнение через RAGAS)
configs/eval/        описания экспериментов (YAML)
data/eval/           воспроизводимый eval-корпус и вопросы
tests/               юнит-тесты pytest (chunker, prompts, loaders)
```

## Разработка

```bash
make test     # юнит-тесты
make lint     # ruff
```

## Планы развития

Кратко:

- **v2** — гибридный поиск (BM25 + dense) и reranker — повышение качества ретривала
- **v3** — agentic-роутинг запросов и observability — умнее и прозрачнее в проде
- **v4** — CI/CD с evaluation как quality gate, масштабирование

Подробный план по каждому пункту (проблема, реализация в этой кодовой базе,
как проверить через eval, оценка сложности) — в [ROADMAP.md](ROADMAP.md).
