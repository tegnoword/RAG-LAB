"""Cliente mínimo para generar embeddings con Ollama.

No depende de Postgres ni de librerías de terceros: usa solo la stdlib
(urllib) para hablar con la API HTTP de Ollama.

Variables de entorno:
    OLLAMA_HOST   URL base de Ollama (default: http://localhost:11434)
    EMBED_MODEL   Modelo de embeddings (default: nomic-embed-text)
    OLLAMA_TIMEOUT  Timeout en segundos (default: 30)
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import urllib.error
import urllib.request
from typing import Any, Mapping

DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_TIMEOUT = 30.0

# Campos que se concatenan para construir el texto fuente del embedding.
SOURCE_FIELDS = ("nombre", "categoria", "marca", "descripcion")


class OllamaError(RuntimeError):
    """Error genérico al comunicarse con Ollama."""


class OllamaTimeoutError(OllamaError):
    """La petición a Ollama excedió el timeout configurado."""


class OllamaHTTPError(OllamaError):
    """Ollama respondió con un código HTTP de error."""

    def __init__(self, status: int, url: str, body: str = "") -> None:
        self.status = status
        self.url = url
        self.body = body
        detalle = body.strip() or "sin cuerpo de respuesta"
        super().__init__(f"Ollama respondió HTTP {status} en {url}: {detalle}")


def get_ollama_host() -> str:
    """Devuelve la URL base de Ollama desde OLLAMA_HOST."""
    host = os.getenv("OLLAMA_HOST", "").strip() or DEFAULT_OLLAMA_HOST
    return host.rstrip("/")


def get_embed_model() -> str:
    """Devuelve el modelo de embeddings desde EMBED_MODEL."""
    model = os.getenv("EMBED_MODEL", "").strip() or DEFAULT_EMBED_MODEL
    return model


def get_timeout() -> float:
    """Devuelve el timeout en segundos desde OLLAMA_TIMEOUT."""
    raw = os.getenv("OLLAMA_TIMEOUT", "").strip()
    if not raw:
        return DEFAULT_TIMEOUT
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_TIMEOUT
    return value if value > 0 else DEFAULT_TIMEOUT


def _get_field(producto: Any, field: str) -> str:
    """Lee un campo de un dict/Mapping o de un objeto (atributo)."""
    if producto is None:
        return ""
    if isinstance(producto, Mapping):
        value = producto.get(field)
    else:
        value = getattr(producto, field, None)
    if value is None:
        return ""
    return str(value).strip()


def build_source_text(producto: Any) -> str:
    """Construye el texto fuente: `nombre | categoria | marca | descripcion`.

    Acepta un dict/Mapping o un objeto con atributos. Los campos vacíos o
    None se omiten para no generar separadores redundantes.
    """
    partes = [_get_field(producto, field) for field in SOURCE_FIELDS]
    return " | ".join(parte for parte in partes if parte)


def sha256_text(texto: str) -> str:
    """Devuelve el SHA-256 (hex) del texto codificado en UTF-8."""
    if not isinstance(texto, str):
        raise TypeError("texto debe ser str")
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def _post_json(url: str, payload: Mapping[str, Any], timeout: float) -> dict[str, Any]:
    """POST JSON a `url` y devuelve el JSON de respuesta, con errores explícitos."""
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:  # pragma: no cover - lectura defensiva del cuerpo
            body = ""
        raise OllamaHTTPError(exc.code, url, body) from exc
    except (socket.timeout, TimeoutError) as exc:
        raise OllamaTimeoutError(
            f"Timeout de {timeout}s esperando respuesta de {url}"
        ) from exc
    except urllib.error.URLError as exc:
        reason = exc.reason
        if isinstance(reason, (socket.timeout, TimeoutError)):
            raise OllamaTimeoutError(
                f"Timeout de {timeout}s esperando respuesta de {url}"
            ) from exc
        raise OllamaError(f"No se pudo conectar con {url}: {reason}") from exc
    except OSError as exc:
        raise OllamaError(f"Error de red al llamar a {url}: {exc}") from exc

    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OllamaError(f"Respuesta no es JSON válido desde {url}: {exc}") from exc

    if not isinstance(parsed, dict):
        raise OllamaError(f"Respuesta inesperada desde {url}: {parsed!r}")
    return parsed


def embed_text(
    texto: str,
    *,
    model: str | None = None,
    host: str | None = None,
    timeout: float | None = None,
) -> list[float]:
    """Genera el embedding de `texto` usando POST /api/embed de Ollama.

    Lanza:
        ValueError: si `texto` está vacío.
        OllamaTimeoutError: si se excede el timeout.
        OllamaHTTPError: si Ollama responde con un código HTTP de error.
        OllamaError: para cualquier otro fallo de red o de formato.
    """
    if not isinstance(texto, str) or not texto.strip():
        raise ValueError("texto no puede estar vacío")

    base_url = (host or get_ollama_host()).rstrip("/")
    modelo = model or get_embed_model()
    tiempo_limite = timeout if timeout is not None else get_timeout()
    url = f"{base_url}/api/embed"

    payload = _post_json(url, {"model": modelo, "input": texto}, tiempo_limite)

    embeddings = payload.get("embeddings")
    if isinstance(embeddings, list) and embeddings and isinstance(embeddings[0], list):
        return [float(valor) for valor in embeddings[0]]

    # Compatibilidad con respuestas que traen un único "embedding".
    single = payload.get("embedding")
    if isinstance(single, list):
        return [float(valor) for valor in single]

    raise OllamaError(f"Respuesta inesperada de {url}: {payload!r}")
