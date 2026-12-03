import io
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from threading import Lock
from typing import Annotated, Literal
from xml.sax.saxutils import escape

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate
from starlette.exceptions import HTTPException as StarletteHTTPException

from ml.preprocessing.document import crop_line, document_regions, prepare_document, rotate_boxes
from ml.recognition.engine import RecognitionEngine

from . import analytics, samples, storage
from .images import MAX_UPLOAD, encode, flatten, load_image

logger = logging.getLogger(__name__)
Mode = Literal["all", "digits", "uppercase", "lowercase", "letters"]
Kind = Literal["character", "image", "document", "batch"]
Model = Literal["mnist_v1", "emnist_v2", "emnist_v3", "emnist_v5"]
Dataset = Literal["mnist", "emnist"]
Sort = Literal["newest", "oldest"]
predict_lock, text_lock = Lock(), Lock()


@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    cv2.setNumThreads(1)
    app.state.engine = RecognitionEngine()
    app.state.text_engine = None
    yield


app = FastAPI(title="InkSense Studio API", version="5.2.0", lifespan=lifespan)
class BodyLimitMiddleware:
    """Limit streaming multipart bodies before Starlette writes them to disk."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in {"POST", "PUT"}:
            await self.app(scope, receive, send)
            return
        limit = 5 * MAX_UPLOAD if scope["path"] == "/api/batch" else MAX_UPLOAD + 131072
        length = dict(scope["headers"]).get(b"content-length")
        if length and length.isdigit() and int(length) > limit:
            await JSONResponse({"detail": "Request body is too large.", "code": "request_too_large"},
                               status_code=413)(scope, receive, send)
            return
        total = 0

        async def limited_receive():
            nonlocal total
            message = await receive()
            total += len(message.get("body", b""))
            if total > limit:
                raise HTTPException(413, "Request body is too large.")
            return message

        await self.app(scope, limited_receive, send)


# Keep CORS outside the body limiter so upload errors are visible to the browser.
app.add_middleware(BodyLimitMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[f"http://{host}:{port}" for host in ("localhost", "127.0.0.1")
                   for port in (5173, 4173)],
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Content-Type"],
)


@app.exception_handler(StarletteHTTPException)
async def http_error(request, error):
    return JSONResponse({"detail": error.detail, "code": f"http_{error.status_code}"},
                        status_code=error.status_code, headers=error.headers)


@app.exception_handler(RequestValidationError)
async def validation_error(request, error):
    issues = [{"field": ".".join(map(str, issue["loc"])), "message": issue["msg"]}
              for issue in error.errors()]
    return JSONResponse({"detail": "Check the request fields.", "code": "validation_error",
                         "issues": issues}, status_code=422)


@app.get("/api/health")
def health():
    engine = app.state.engine
    installed = ["MNIST V1", "EMNIST V3"] + (["EMNIST V5"] if "v5" in engine.models else [])
    return {"status": "online", "application": "InkSense Studio", "device": "cpu", "classes": 62,
            "recognition_version": "v5", "release_marker": "inksense-recognition-v5.2", "app_version": app.version, "production_model": engine.release["production"],
            "models": installed,
            "ocr": "loaded" if app.state.text_engine is not None else "lazy"}


def prediction(image, mode, diagnostics, profile="production", *, scan_cleanup=None):
    engine = app.state.engine
    with predict_lock:
        try:
            result = engine.predict(image, mode, profile, scan_cleanup=scan_cleanup)
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        processed = result.pop("preprocessing")
        if diagnostics:
            cam = engine.explain_prediction(processed, result)
    result.pop("explanation", None)
    result["normalized_input"] = encode(processed["normalized"])
    if diagnostics:
        heatmap = cv2.cvtColor(cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET),
                               cv2.COLOR_BGR2RGB)
        normalized = cv2.cvtColor(processed["normalized"], cv2.COLOR_GRAY2RGB)
        if scan_cleanup is not None and "stroke_adjustment" in processed:
            result["stroke_adjustment"] = processed["stroke_adjustment"]
        result.update(
            heatmap=encode(heatmap),
            overlay=encode(cv2.addWeighted(normalized, .62, heatmap, .38, 0)),
            preprocessing={key: encode(processed[key], limit=960)
                           for key in ("grayscale", "cleaned", "inverted", "binary", "cropped", "normalized")
                           if key in processed},
            bounding_box=processed["bounding_box"],
            dimensions=list(image.size),
            threshold=processed["threshold"],
            foreground_ratio=processed["foreground_ratio"],
        )
    return result


def remember(image, kind, result, enabled, filename=None):
    result["filename"] = filename
    result["history_id"] = storage.save(kind, result, encode(flatten(image), "WEBP", 160)) if enabled else None
    return result


@app.post("/api/predict")
def predict(file: UploadFile, mode: Mode = Form("all"),
            kind: Literal["character", "image"] = Form("image"),
            save: bool = Form(False), diagnostics: bool = Form(True),
            profile: Literal["production", "baseline", "v4_production", "v5_candidate"] = Form("production"),
            scan_cleanup: Literal["auto", "frame", "off"] = Form("auto")):
    image = load_image(file)
    cleanup = scan_cleanup if kind == "image" else None
    result = prediction(image, mode, diagnostics, profile, scan_cleanup=cleanup)
    return remember(image, kind, result, save, file.filename)


@app.get("/api/samples")
def sample_summary():
    return samples.sample_counts()


@app.post("/api/samples", status_code=201)
def collect_sample(file: UploadFile, label: str = Form(min_length=1, max_length=1),
                   split: Literal["development", "heldout"] = Form("development")):
    if label not in analytics.CLASSES:
        raise HTTPException(422, "Choose one of the 62 supported labels.")
    image = load_image(file)
    try:
        from ml.preprocessing.character_v4 import CharacterPreprocessorV4

        CharacterPreprocessorV4().preprocess(image)
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    return {"id": samples.save_sample(image, label, split), "label": label, "split": split}


@app.post("/api/batch")
def batch(files: Annotated[list[UploadFile], File(min_length=1, max_length=20)],
          mode: Mode = Form("all"), save: bool = Form(False)):
    items = []
    for file in files:
        try:
            image = load_image(file)
            result = remember(image, "batch", prediction(image, mode, False), save, file.filename)
            items.append({"filename": file.filename, "result": result})
        except HTTPException as error:
            items.append({"filename": file.filename, "error": error.detail})
    return {"items": items}


def validated_boxes(value, size):
    try:
        boxes = json.loads(value)
        if not isinstance(boxes, list) or not 1 <= len(boxes) <= 24:
            raise ValueError
        for box in boxes:
            if not isinstance(box, list) or len(box) != 4 or any(type(i) is not int for i in box):
                raise ValueError
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= size[0] and 0 <= y1 < y2 <= size[1]):
                raise ValueError
        return sorted(boxes, key=lambda box: (box[1], box[0]))
    except (ValueError, TypeError):
        raise HTTPException(422, "Supply 1 to 24 valid line rectangles inside the image.") from None


def detected_document_boxes(document):
    boxes = document_regions(document.mask)
    if not boxes:
        raise HTTPException(422, "No lines found. Try a higher-contrast image or add a line region.")
    if len(boxes) > 24:
        raise HTTPException(422, "More than 24 lines detected. Crop the page into smaller sections.")
    return boxes


def document_preview(document):
    return {"cleaned_preview": encode(document.image, "WEBP", 1600),
            "cleanup": {"frame": list(document.frame), "ruling_lines": document.rules,
                        "rotation_degrees": round(document.angle, 2)}}


@app.post("/api/text/segments")
def segments(file: UploadFile):
    image = flatten(load_image(file))
    document = prepare_document(image)
    return {"dimensions": list(image.size), "boxes": detected_document_boxes(document),
            "preview": encode(image, "WEBP", 1600), **document_preview(document)}


@app.post("/api/text")
def recognize_text(file: UploadFile, layout: Literal["line", "page"] = Form("line"),
                   regions: str | None = Form(None, max_length=4096), save: bool = Form(False),
                   region_space: Literal["original", "cleaned"] = Form("original")):
    start = time.perf_counter()
    image = load_image(file)
    rgb = flatten(image)
    document = prepare_document(rgb)
    boxes = validated_boxes(regions, image.size) if regions is not None else detected_document_boxes(document)
    if regions is not None and region_space == "original" and document.angle:
        boxes = rotate_boxes(boxes, image.size, document.angle)
        if not boxes:
            raise HTTPException(422, "The selected regions are outside the straightened page.")
    auto_page = layout == "line" and regions is None and len(boxes) > 1
    inputs = [crop_line(document, box) for box in boxes]
    try:
        with text_lock:
            if app.state.text_engine is None:
                from ml.recognition.text_engine import TextRecognitionEngine

                app.state.text_engine = TextRecognitionEngine()
            lines = [app.state.text_engine.predict(line) for line in inputs]
    except Exception:
        logger.exception("TrOCR could not complete inference")
        raise HTTPException(503, "TrOCR is unavailable. Check the local model cache or first-use download.") from None
    result = {"text": "\n".join(lines), "model": "TrOCR Small Handwritten", "pretrained": True,
              "latency_ms": (time.perf_counter() - start) * 1000, "boxes": boxes,
              "dimensions": list(image.size), "lines": lines, "auto_page": auto_page}
    return {**remember(image, "document", result, save, file.filename), **document_preview(document)}


@app.get("/api/metrics")
def metrics():
    paths = {"mnist": "mnist_v1/test_metrics.json", "emnist_v2": "emnist_v2/validation_metrics.json",
             "emnist_v3": "emnist_v3/test_metrics.json", "training": "emnist_v3/history.json"}
    output = {key: data for key, path in paths.items()
              if (data := analytics.read_json(analytics.ARTIFACTS / path)) is not None}
    v5 = analytics.v5_experiment()
    if v5 and v5["split"] == "Independent test":
        output["emnist_v5"] = v5["metrics"]
    return output


@app.get("/api/models")
def models():
    values = []
    for model in analytics.EXPERIMENTS:
        info = analytics.experiment(model)
        values.append({key: info[key] for key in ("id", "name", "split", "parameters", "metrics")})
    v5 = analytics.v5_experiment()
    if v5:
        values.append({key: v5[key] for key in ("id", "name", "split", "parameters", "metrics")})
    return {"classifiers": values, "ocr": {"name": "TrOCR Small Handwritten",
                                           "source": "microsoft/trocr-small-handwritten", "pretrained": True}}


@app.get("/api/analytics/{model}")
def experiment(model: Model):
    if model == "emnist_v5":
        result = analytics.v5_experiment()
        if result is None:
            raise HTTPException(404, "No V5 benchmark is installed.")
        return result
    return analytics.experiment(model)


@app.get("/api/analytics/{model}/images/{name}")
def experiment_image(model: Model, name: Literal["misclassified", "reliability"]):
    image = analytics.artifact(model, name) if model != "emnist_v5" else None
    if not image:
        raise HTTPException(404, "This experiment has no saved image for that analysis.")
    return FileResponse(image, media_type="image/png")


@app.get("/api/datasets/{name}")
def dataset(name: Dataset):
    return analytics.dataset(name)


@app.get("/api/history")
def history(q: str = Query("", max_length=200), kind: Kind | None = None,
            sort: Sort = "newest", limit: int = Query(30, ge=1, le=100),
            offset: int = Query(0, ge=0)):
    return storage.list_entries(q, kind, sort, limit, offset)


@app.get("/api/history/summary")
def history_summary():
    return storage.summary()


def attachment(data, media, filename):
    return Response(data, media_type=media, headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@app.get("/api/history/export/{format}")
def history_export(format: Literal["csv", "json"], q: str = Query("", max_length=200),
                   kind: Kind | None = None, sort: Sort = "newest"):
    rows = storage.list_entries(q, kind, sort, -1)["items"]
    fields = ["id", "timestamp", "kind", "output", "confidence", "model", "latency_ms"]
    rows = [{field: row[field] for field in fields} for row in rows]
    if format == "csv":
        return attachment(storage.csv_bytes(rows, fields), "text/csv", "inksense-history.csv")
    return attachment(json.dumps(rows, ensure_ascii=False, indent=2), "application/json", "inksense-history.json")


@app.get("/api/history/{entry_id}")
def history_entry(entry_id: int):
    entry = storage.get_entry(entry_id)
    if entry is None:
        raise HTTPException(404, "This history entry no longer exists.")
    return entry


@app.delete("/api/history/{entry_id}")
def delete_entry(entry_id: int):
    return {"deleted": storage.remove(entry_id)}


@app.delete("/api/history")
def delete_history(confirm: bool = Query(...)):
    if not confirm:
        raise HTTPException(422, 'Confirm removal of all history entries.')
    return {"deleted": storage.remove()}


class Retention(BaseModel):
    retention: Literal[-1, 0, 7, 30, 90]


@app.get("/api/settings/history")
def history_settings():
    return {"retention": storage.configure()}


@app.put("/api/settings/history")
def update_history_settings(settings: Retention):
    return {"retention": storage.configure(settings.retention)}


class Transcript(BaseModel):
    text: str = Field(min_length=1, max_length=100_000)


@app.post("/api/exports/pdf")
def pdf_export(document: Transcript):
    text = "".join(c for c in document.text if c.isprintable() or c in "\n\t")
    styles = getSampleStyleSheet()
    paragraphs = [Paragraph("InkSense Studio · Transcript", styles["Title"])]
    paragraphs.extend(Paragraph(escape(line) or "&#160;", styles["BodyText"])
                      for line in text.split("\n"))
    with io.BytesIO() as buffer:
        SimpleDocTemplate(buffer, title="InkSense Studio Transcript").build(paragraphs)
        return attachment(buffer.getvalue(), "application/pdf", "inksense-transcript.pdf")


@app.get("/")
def home():
    return {"application": "InkSense Studio", "api_docs": "/docs"}


