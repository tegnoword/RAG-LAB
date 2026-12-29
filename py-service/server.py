"""Servicio HTTP ligero para analizar productos y generar embeddings.

Expone:
    POST /analyze   Calcula content_hash y embedding de cada producto.
    GET  /health    Comprueba que el servicio está vivo.

Escucha por defecto en 0.0.0.0:8090 (SERVICE_HOST / SERVICE_PORT).
Usa solo la stdlib (http.server) y ollama_client.py.
"""

from __future__ import annotations

import json
import logging
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import ollama_client

logger = logging.getLogger("rag_service")

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8090


class AnalyzeError(ValueError):
    """Error de validación de la petición /analyze."""


class AnalyzeRequest:
    """VO válido: payload JSON -> items tipados + modelo resuelto."""

    def __init__(self, payload: Any):
        self.payload = payload
        self.items = self._parse_items()
        self.model = self._resolve_model()

    def _parse_items(self) -> list[dict[str, Any]]:
        if not isinstance(self.payload, dict):
            raise AnalyzeError("el cuerpo debe ser un objeto JSON")
        items = self.payload.get("items")
        if not isinstance(items, list) or not items:
            raise AnalyzeError("'items' debe ser una lista no vacía")
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                raise AnalyzeError(f"items[{idx}] debe ser un objeto")
        return items

    def _resolve_model(self) -> str:
        model = self.payload.get("model")
        if model is None or (isinstance(model, str) and not model.strip()):
            return ollama_client.get_embed_model()
        if not isinstance(model, str):
            raise AnalyzeError("'model' debe ser una cadena")
        return model.strip()


class Analyzer:
    """Lógica de negocio (SRP): items -> content_hash + embedding."""

    @staticmethod
    def analyze(request: AnalyzeRequest) -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        for idx, item in enumerate(request.items):
            texto_fuente = ollama_client.build_source_text(item)
            if not texto_fuente:
                raise AnalyzeError(
                    f"items[{idx}] no tiene campos de texto para generar el embedding"
                )
            content_hash = ollama_client.sha256_text(texto_fuente)
            embedding = ollama_client.embed_text(texto_fuente, model=request.model)
            results.append(
                {
                    "producto_id": item.get("id"),
                    "sku": item.get("sku"),
                    "modelo": request.model,
                    "content_hash": content_hash,
                    "texto_fuente": texto_fuente,
                    "embedding": embedding,
                    "dimension": len(embedding),
                }
            )
        return {
            "ok": True,
            "model": request.model,
            "total": len(results),
            "results": results,
        }


class RAGHandler(BaseHTTPRequestHandler):
    """Adapter HTTP: traduce requests/JSON a Analyzer y errores a status."""

    server_version = "RAGService/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.info("%s - %s", self.address_string(), format % args)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json(200, {"ok": True, "service": "rag-service"})
            return
        self._send_json(404, {"ok": False, "error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/analyze":
            self._send_json(404, {"ok": False, "error": "not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError:
            self._send_json(400, {"ok": False, "error": "Content-Length inválido"})
            return

        if length <= 0:
            self._send_json(400, {"ok": False, "error": "cuerpo vacío"})
            return

        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(400, {"ok": False, "error": f"JSON inválido: {exc}"})
            return

        try:
            result = Analyzer.analyze(AnalyzeRequest(payload))
        except AnalyzeError as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
            return
        except ollama_client.OllamaTimeoutError as exc:
            self._send_json(504, {"ok": False, "error": str(exc)})
            return
        except ollama_client.OllamaHTTPError as exc:
            self._send_json(
                502,
                {"ok": False, "error": str(exc), "ollama_status": exc.status},
            )
            return
        except ollama_client.OllamaError as exc:
            self._send_json(502, {"ok": False, "error": str(exc)})
            return
        except Exception as exc:  # pragma: no cover - red de seguridad
            logger.exception("error inesperado en /analyze")
            self._send_json(500, {"ok": False, "error": f"error interno: {exc}"})
            return

        self._send_json(200, result)


class RAGServer(ThreadingHTTPServer):
    """Servidor HTTP del servicio RAG."""

    daemon_threads = True

    def __init__(self, host: str, port: int):
        super().__init__((host, port), RAGHandler)
        self.host = host
        self.port = port


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    host = os.getenv("SERVICE_HOST", DEFAULT_HOST)
    try:
        port = int(os.getenv("SERVICE_PORT", str(DEFAULT_PORT)))
    except ValueError:
        port = DEFAULT_PORT

    httpd = RAGServer(host, port)
    logger.info("escuchando en http://%s:%d", host, port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("deteniendo servidor")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
