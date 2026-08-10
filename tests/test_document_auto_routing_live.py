from __future__ import annotations

import asyncio
import os
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient
from openpyxl import Workbook
from PIL import Image, ImageDraw

from docling_jobkit.convert import manager as manager_module
from docling_jobkit.convert.document_routing import DocumentRoute

from docling_serve import app as app_module
from docling_serve.orchestrator_factory import get_async_orchestrator

_LIVE_VLM_URL = os.getenv("DOCLING_SERVE_LIVE_VLM_URL")
_LIVE_VLM_MODEL = os.getenv("DOCLING_SERVE_LIVE_VLM_MODEL", "chandra")

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.live_vlm,
    pytest.mark.skipif(
        not _LIVE_VLM_URL,
        reason="set DOCLING_SERVE_LIVE_VLM_URL to run the external VLM smoke test",
    ),
]


def _make_scan_pdf() -> bytes:
    image = Image.new("RGB", (1000, 1400), "white")
    ImageDraw.Draw(image).text((80, 100), "Scanned page routed through Chandra", fill="black")
    output = BytesIO()
    image.save(output, "PDF", resolution=150.0)
    return output.getvalue()


def _make_image() -> bytes:
    image = Image.new("RGB", (900, 500), "white")
    ImageDraw.Draw(image).text((60, 80), "Image routed through Chandra", fill="black")
    output = BytesIO()
    image.save(output, "PNG")
    return output.getvalue()


def _make_xlsx() -> bytes:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Data"
    sheet.append(["Name", "Value"])
    sheet.append(["alpha", 42])
    output = BytesIO()
    workbook.save(output)
    return output.getvalue()


async def test_open_webui_mixed_batch_with_chandra_continues_after_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Exercise the real LocalOrchestrator through the multipart async endpoint."""

    settings = app_module.docling_serve_settings
    monkeypatch.setattr(settings, "enable_document_auto_routing", True)
    monkeypatch.setattr(settings, "enable_remote_services", True)
    monkeypatch.setattr(settings, "default_vlm_preset", "chandra_ocr2")
    monkeypatch.setattr(settings, "allowed_vlm_engines", ["api_openai"])
    monkeypatch.setattr(
        settings,
        "default_vlm_engine_options",
        {
            "url": _LIVE_VLM_URL,
            "params": {"model": _LIVE_VLM_MODEL},
            "timeout": 600.0,
            "concurrency": 1,
        },
    )
    monkeypatch.setattr(settings, "max_sources_per_request", 8)
    monkeypatch.setattr(settings, "load_models_at_boot", False)
    monkeypatch.setattr(settings, "scratch_path", tmp_path / "scratch")

    decisions: list[tuple[str, DocumentRoute]] = []
    original_route_document = manager_module.route_document

    def record_route(source, thresholds):
        decision = original_route_document(source, thresholds)
        decisions.append((Path(source.name).name, decision.route))
        return decision

    monkeypatch.setattr(manager_module, "route_document", record_route)

    get_async_orchestrator.cache_clear()
    app = app_module.create_app()
    native_pdf = (Path(__file__).parent / "2206.01062v1.pdf").read_bytes()
    files = [
        ("files", ("native.pdf", native_pdf, "application/pdf")),
        ("files", ("scan.pdf", _make_scan_pdf(), "application/pdf")),
        (
            "files",
            (
                "table.xlsx",
                _make_xlsx(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ),
        ),
        (
            "files",
            (
                "broken.docx",
                b"not a valid office document",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ),
        ),
        ("files", ("image.png", _make_image(), "image/png")),
    ]

    try:
        async with LifespanManager(app) as manager:
            async with AsyncClient(
                transport=ASGITransport(app=manager.app),
                base_url="http://app.io",
                timeout=900.0,
            ) as client:
                response = await client.post(
                    "/v1/convert/file/async",
                    files=files,
                    data={"abort_on_error": "false", "to_formats": "md"},
                )
                assert response.status_code == 200, response.text
                task = response.json()
                task_id = task["task_id"]
                assert task_id

                for _ in range(450):
                    status_response = await client.get(f"/v1/status/poll/{task_id}")
                    assert status_response.status_code == 200, status_response.text
                    task = status_response.json()
                    if task["task_status"] in {"success", "failure"}:
                        break
                    await asyncio.sleep(2)
                else:
                    pytest.fail("mixed document task did not finish within 900 seconds")

                assert task["task_status"] == "success", task
                task_result = await get_async_orchestrator().task_result(task_id)
                assert task_result.num_converted == 5
                assert task_result.num_failed == 1
                assert task_result.num_succeeded + task_result.num_partially_succeeded == 4

                result_response = await client.get(f"/v1/result/{task_id}")
                assert result_response.status_code == 200, result_response.text
                assert result_response.headers["content-type"].startswith(
                    "application/zip"
                )

        assert decisions == [
            ("native.pdf", DocumentRoute.STANDARD),
            ("scan.pdf", DocumentRoute.VLM),
            ("table.xlsx", DocumentRoute.PASSTHROUGH),
            ("broken.docx", DocumentRoute.PASSTHROUGH),
            ("image.png", DocumentRoute.VLM),
        ]
        with ZipFile(BytesIO(result_response.content)) as archive:
            markdown_stems = [
                Path(name).stem
                for name in archive.namelist()
                if name.lower().endswith(".md")
            ]
        assert markdown_stems == ["native", "scan", "table", "image"]
    finally:
        get_async_orchestrator.cache_clear()
