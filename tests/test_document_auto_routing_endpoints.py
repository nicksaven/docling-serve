from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient

from docling.datamodel.service.responses import (
    ChunkedDocumentResult,
    DoclingTaskResult,
    ZipArchiveResult,
)
from docling_jobkit.datamodel.task import Task
from docling_jobkit.datamodel.task_meta import TaskStatus


class _FakeOrchestrator:
    def __init__(self) -> None:
        self.enqueued: list[dict] = []

    async def enqueue(self, **kwargs):
        self.enqueued.append(kwargs)
        return Task.model_construct(
            task_id="routing-task",
            task_type=kwargs["task_type"],
            task_status=TaskStatus.PENDING,
            sources=kwargs["sources"],
            convert_options=kwargs["convert_options"],
            metadata=kwargs["metadata"],
        )

    async def get_queue_position(self, task_id: str):
        assert task_id == "routing-task"
        return 1

    async def task_status(self, task_id: str):
        assert task_id == "routing-task"
        task = self.enqueued[-1]
        return Task.model_construct(
            task_id=task_id,
            task_type=task["task_type"],
            task_status=TaskStatus.SUCCESS,
            sources=task["sources"],
            convert_options=task["convert_options"],
            metadata=task["metadata"],
        )

    async def task_result(self, task_id: str):
        assert task_id == "routing-task"
        task = self.enqueued[-1]
        if task["task_type"].value == "chunk":
            result = ChunkedDocumentResult(chunks=[], documents=[])
        else:
            result = ZipArchiveResult(content=b"zip")
        return DoclingTaskResult(
            result=result,
            processing_time=0.1,
            num_converted=4,
            num_succeeded=4,
            num_failed=0,
        )

    async def on_result_fetched(self, task_id: str):
        assert task_id == "routing-task"


@pytest.fixture
def routing_app(monkeypatch):
    from docling_serve import app as app_module

    orchestrator = _FakeOrchestrator()
    monkeypatch.setattr(
        app_module.docling_serve_settings, "enable_document_auto_routing", True
    )
    monkeypatch.setattr(
        app_module.docling_serve_settings, "max_sources_per_request", 10
    )
    monkeypatch.setattr(app_module, "get_async_orchestrator", lambda: orchestrator)
    with patch.object(app_module, "setup_otel_instrumentation"):
        app = app_module.create_app()
    return app, orchestrator


def _open_webui_batch():
    return [
        ("files", ("native.pdf", b"native", "application/pdf")),
        ("files", ("scan.pdf", b"scan", "application/pdf")),
        (
            "files",
            (
                "table.xlsx",
                b"spreadsheet",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ),
        ),
        ("files", ("image.png", b"image", "image/png")),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("endpoint", "pipeline_field"),
    [
        ("/v1/convert/file", "pipeline"),
        ("/v1/convert/file/async", "pipeline"),
        ("/v1/chunk/hybrid/file", "convert_pipeline"),
        ("/v1/chunk/hybrid/file/async", "convert_pipeline"),
    ],
)
async def test_open_webui_batch_enables_routing_and_preserves_source_order(
    routing_app, endpoint, pipeline_field
):
    app, orchestrator = routing_app
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://app.io"
    ) as client:
        response = await client.post(endpoint, files=_open_webui_batch())

    assert response.status_code == 200, response.text
    if endpoint.endswith("/async"):
        assert response.json()["task_id"] == "routing-task"
    enqueue = orchestrator.enqueued[-1]
    assert enqueue["document_auto_routing"] is True
    assert [source.name for source in enqueue["sources"]] == [
        "native.pdf",
        "scan.pdf",
        "table.xlsx",
        "image.png",
    ]

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://app.io"
    ) as client:
        response = await client.post(
            endpoint,
            files=_open_webui_batch(),
            data={pipeline_field: "standard"},
        )

    assert response.status_code == 200, response.text
    assert orchestrator.enqueued[-1]["document_auto_routing"] is False


@pytest.mark.asyncio
async def test_chunk_file_enforces_batch_limit(routing_app, monkeypatch):
    _app, _ = routing_app

    # The policy is built with the settings value at create_app time.
    from docling_serve import app as app_module

    monkeypatch.setattr(app_module.docling_serve_settings, "max_sources_per_request", 3)
    with patch.object(app_module, "setup_otel_instrumentation"):
        limited_app = app_module.create_app()

    async with AsyncClient(
        transport=ASGITransport(app=limited_app), base_url="http://app.io"
    ) as client:
        response = await client.post(
            "/v1/chunk/hybrid/file/async", files=_open_webui_batch()
        )

    assert response.status_code == 422
    assert response.json()["detail"] == "Too many files: 4 exceeds the maximum of 3."
