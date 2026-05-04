# AI Waste Sorting Assistant

Полноценный full-stack проект с нуля:
- современный русский frontend
- backend на FastAPI
- интеграция с AI (OpenRouter как основной провайдер)
- резервная логика, если AI временно недоступен
- единый деплой: один backend-сервис отдает и API, и frontend

## Структура
- `frontend/index.html` - интерфейс приложения
- `backend/main.py` - API с endpoint `/analyze`
- `backend/.env.example` - пример переменных окружения
- `requirements.txt` - Python зависимости
- `render.yaml` - конфиг деплоя на Render

## Быстрый старт
1. Открой терминал в папке проекта.
2. Установи зависимости:
   - `pip install -r requirements.txt`
3. Создай `backend/.env` на основе `backend/.env.example`.
4. Добавь ключи в `backend/.env`:
   - `OPENROUTER_API_KEY=...`
   - `OPENROUTER_MODEL=openai/gpt-4o-mini` (или другой совместимый)
   - `HF_TOKEN=...` (опционально, резерв)
5. Запусти сервер:
   - `uvicorn backend.main:app --reload`
6. Открой в браузере:
   - `http://127.0.0.1:8000/`

## Проверка
- Health: `http://127.0.0.1:8000/health`
- Frontend и API работают с одного домена
- POST endpoint: `http://127.0.0.1:8000/analyze`

Пример body:
```json
{
  "item": "батарейка"
}
```

## Важно
- Если AI не ответил, backend все равно вернет полезный результат через `local-fallback`.
- В ответе есть поле `source` (`ai-model` или `local-fallback`) и `debug` для диагностики.
- Для публикации удобнее OpenRouter: единый OpenAI-совместимый endpoint и стабильная работа в продакшене.

## Публикация (Render, одна ссылка)
1. Залей проект в GitHub.
2. Открой [Render](https://render.com/), нажми **New +** -> **Blueprint**.
3. Выбери репозиторий. Render автоматически прочитает `render.yaml`.
4. Укажи переменные окружения:
   - `OPENROUTER_API_KEY=...`
   - (опционально) `OPENROUTER_MODEL=openai/gpt-4o-mini`
5. Нажми Deploy.
6. После деплоя открой выданную ссылку вида:
   - `https://ai-waste-sorting-assistant.onrender.com`

Это и будет готовый публичный сайт.
