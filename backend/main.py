import json
import os
from pathlib import Path
from typing import Any

import requests
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="AI Waste Sorting Assistant API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
INDEX_HTML = FRONTEND_DIR / "index.html"

DEFAULT_MODEL_IDS = [
    "HuggingFaceH4/zephyr-7b-beta",
    "mistralai/Mistral-7B-Instruct-v0.2",
    "google/flan-t5-large",
]
HF_LEGACY_BASE = "https://api-inference.huggingface.co/models"
HF_ROUTER_BASE = "https://router.huggingface.co/hf-inference/models"
HF_ROUTER_CHAT_URL = "https://router.huggingface.co/v1/chat/completions"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_OPENROUTER_MODEL = "openai/gpt-4o-mini"


class AnalyzeRequest(BaseModel):
    item: str = Field(..., min_length=2, max_length=120)


class AnalyzeResponse(BaseModel):
    item: str
    category: str
    recyclable: str
    disposal: str
    recommendation: str
    source: str
    debug: str | None = None


def _read_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    env_data: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env_data[key.strip()] = value.strip().strip("'\"")
    return env_data


def _get_hf_token() -> str:
    token = os.getenv("HF_TOKEN", "").strip()
    if token:
        return token

    backend_dir = Path(__file__).resolve().parent
    env_candidates = [backend_dir / ".env", backend_dir.parent / ".env"]
    for env_file in env_candidates:
        token = _read_env_file(env_file).get("HF_TOKEN", "").strip()
        if token:
            return token
    return ""


def _get_env_value(key: str) -> str:
    value = os.getenv(key, "").strip()
    if value:
        return value

    backend_dir = Path(__file__).resolve().parent
    env_candidates = [backend_dir / ".env", backend_dir.parent / ".env"]
    for env_file in env_candidates:
        value = _read_env_file(env_file).get(key, "").strip()
        if value:
            return value
    return ""


def _fallback_analysis(item: str) -> dict[str, str]:
    value = item.lower()

    if any(word in value for word in ["батарей", "аккумулятор", "battery", "зарядка", "электрон"]):
        return {
            "category": "Опасные отходы / Электроотходы",
            "recyclable": "Да, но только через специальные пункты приема.",
            "disposal": "Не выбрасывайте в обычный мусор. Сдайте в пункт приема батареек или электроники.",
            "recommendation": "Храните отработанные батарейки отдельно в сухой емкости и сдавайте их партиями.",
        }

    if any(word in value for word in ["стекл", "glass", "бутыл"]):
        return {
            "category": "Стекло",
            "recyclable": "Обычно перерабатывается, если чистое.",
            "disposal": "Ополосните и положите в контейнер для стекла.",
            "recommendation": "По возможности используйте стеклянную тару повторно перед сдачей в переработку.",
        }

    if any(word in value for word in ["еда", "food", "кожур", "органик", "остатк"]):
        return {
            "category": "Органические отходы",
            "recyclable": "Не в обычной переработке, но подходит для компоста.",
            "disposal": "Отправьте в контейнер для органики или в домашний компост.",
            "recommendation": "Сокращайте пищевые отходы: планируйте покупки и используйте остатки блюд.",
        }

    if any(word in value for word in ["пластик", "plastic", "пакет", "упаковк", "бутылк"]):
        return {
            "category": "Пластик",
            "recyclable": "Зависит от типа пластика и правил вашего города.",
            "disposal": "Проверьте маркировку, промойте упаковку и сдайте в пластик, если это разрешено локально.",
            "recommendation": "Переходите на многоразовые сумки и бутылки, чтобы снизить одноразовый пластик.",
        }

    return {
        "category": "Смешанные / Неопределенные отходы",
        "recyclable": "Требуется проверка местных правил утилизации.",
        "disposal": "Проверьте рекомендации муниципального оператора по вашему типу отходов.",
        "recommendation": "При сомнениях уточняйте правила сортировки, чтобы не загрязнять поток переработки.",
    }


def _extract_json(generated_text: str) -> dict[str, Any] | None:
    start = generated_text.find("{")
    end = generated_text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(generated_text[start : end + 1])
    except json.JSONDecodeError:
        return None


def _ask_ai(item: str) -> tuple[dict[str, str] | None, str | None]:
    required_keys = {"category", "recyclable", "disposal", "recommendation"}

    def _parse_or_none(text: str) -> dict[str, str] | None:
        parsed = _extract_json(text)
        if not parsed or not required_keys.issubset(parsed.keys()):
            return None
        return {
            "category": str(parsed["category"]).strip(),
            "recyclable": str(parsed["recyclable"]).strip(),
            "disposal": str(parsed["disposal"]).strip(),
            "recommendation": str(parsed["recommendation"]).strip(),
        }

    system_prompt = (
        "Ты AI-ассистент по сортировке отходов. "
        "Отвечай только валидным JSON с ключами: "
        "category, recyclable, disposal, recommendation."
    )
    user_prompt = f'Предмет: "{item}". Ответ на русском языке.'
    errors: list[str] = []

    # 1) Primary provider for production deploys: OpenRouter
    openrouter_key = _get_env_value("OPENROUTER_API_KEY")
    if openrouter_key:
        openrouter_model = _get_env_value("OPENROUTER_MODEL") or DEFAULT_OPENROUTER_MODEL
        openrouter_headers = {
            "Authorization": f"Bearer {openrouter_key}",
            "Content-Type": "application/json",
        }
        openrouter_payload = {
            "model": openrouter_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 260,
        }
        try:
            response = requests.post(
                OPENROUTER_CHAT_URL, headers=openrouter_headers, json=openrouter_payload, timeout=45
            )
            response.raise_for_status()
            body = response.json()
            choices = body.get("choices", []) if isinstance(body, dict) else []
            message = choices[0].get("message", {}) if choices else {}
            content = str(message.get("content", ""))
            parsed = _parse_or_none(content)
            if parsed:
                return parsed, None
            errors.append("OpenRouter: ответ не содержит корректный JSON")
        except requests.RequestException as exc:
            errors.append(f"OpenRouter: {exc}")
        except ValueError:
            errors.append("OpenRouter: некорректный JSON от API")
    else:
        errors.append("OPENROUTER_API_KEY не найден")

    # 2) Secondary provider: Hugging Face (optional fallback)
    hf_token = _get_hf_token()
    if hf_token:
        model_ids = []
        env_model = _get_env_value("HF_MODEL_ID")
        if env_model:
            model_ids.append(env_model)
        model_ids.extend(DEFAULT_MODEL_IDS)

        hf_headers = {
            "Authorization": f"Bearer {hf_token}",
            "Content-Type": "application/json",
        }
        legacy_payload = {
            "inputs": f"{system_prompt}\n{user_prompt}",
            "parameters": {"max_new_tokens": 220, "temperature": 0.2},
            "options": {"wait_for_model": True},
        }

        for model_id in model_ids:
            chat_payload = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.2,
                "max_tokens": 220,
            }
            try:
                response = requests.post(
                    HF_ROUTER_CHAT_URL, headers=hf_headers, json=chat_payload, timeout=45
                )
                response.raise_for_status()
                body = response.json()
                choices = body.get("choices", []) if isinstance(body, dict) else []
                message = choices[0].get("message", {}) if choices else {}
                content = str(message.get("content", ""))
                parsed = _parse_or_none(content)
                if parsed:
                    return parsed, None
                errors.append(f"HF Router ({model_id}): ответ не содержит корректный JSON")
            except requests.RequestException as exc:
                errors.append(f"HF Router ({model_id}): {exc}")
            except ValueError:
                errors.append(f"HF Router ({model_id}): некорректный JSON от API")

            for ai_url in [f"{HF_ROUTER_BASE}/{model_id}", f"{HF_LEGACY_BASE}/{model_id}"]:
                try:
                    response = requests.post(
                        ai_url, headers=hf_headers, json=legacy_payload, timeout=45
                    )
                    response.raise_for_status()
                    body = response.json()
                    text = ""
                    if isinstance(body, list) and body:
                        text = str(body[0].get("generated_text", ""))
                    elif isinstance(body, dict) and "generated_text" in body:
                        text = str(body.get("generated_text", ""))
                    parsed = _parse_or_none(text)
                    if parsed:
                        return parsed, None
                except requests.RequestException:
                    continue
                except ValueError:
                    continue
    else:
        errors.append("HF_TOKEN не найден")

    return None, "AI недоступен: " + " | ".join(errors[:3])


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def serve_frontend() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(data: AnalyzeRequest) -> AnalyzeResponse:
    ai_result, debug_message = _ask_ai(data.item)
    source = "ai-model" if ai_result else "local-fallback"
    result = ai_result if ai_result else _fallback_analysis(data.item)

    return AnalyzeResponse(
        item=data.item,
        category=result["category"],
        recyclable=result["recyclable"],
        disposal=result["disposal"],
        recommendation=result["recommendation"],
        source=source,
        debug=debug_message,
    )


if FRONTEND_DIR.exists():
    app.mount("/frontend", StaticFiles(directory=FRONTEND_DIR), name="frontend")
