"""Contains `sharp app`: a small local web app that turns photos into 3DGS .ply files.

The app runs entirely on this computer. It serves one page on 127.0.0.1, accepts
images dropped onto that page, runs the predictor on them one at a time and writes
the results to the output folder: a .ply and, unless switched off, a compact .spz.
A .ply dropped onto the page is converted to .spz without running the model.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import click
import torch

from sharp.models import PredictorParams, create_predictor
from sharp.utils import io
from sharp.utils import logging as logging_utils
from sharp.utils import spz as spz_utils
from sharp.utils.gaussians import save_ply

from .predict import DEFAULT_MODEL_URL, predict_image

LOGGER = logging.getLogger(__name__)

PAGE_PATH = Path(__file__).with_name("app.html")
MAX_UPLOAD_BYTES = 300 * 1024 * 1024
# Browsers send this header only from our own page: a cross-site request that sets a
# custom header needs a CORS preflight, which this server never grants.
REQUIRED_HEADER = "X-Sharp-App"


@dataclasses.dataclass
class Job:
    """One image waiting for, undergoing or done with prediction."""

    id: int
    name: str
    source: Path
    status: str = "queued"  # queued | working | done | error
    message: str = ""
    outputs: list[Path] = dataclasses.field(default_factory=list)  # the one to show first
    seconds: float | None = None

    def to_json(self) -> dict:
        """Return what the page needs to know about this job."""
        return {
            "id": self.id,
            "name": self.name,
            "status": self.status,
            "message": self.message,
            "outputs": [
                {"name": path.name, "megabytes": round(path.stat().st_size / 1e6, 1)}
                for path in self.outputs
                if path.exists()
            ],
            "seconds": None if self.seconds is None else round(self.seconds, 1),
        }


class Engine:
    """Owns the model and works through the queue of jobs on a background thread."""

    def __init__(
        self, output_path: Path, checkpoint_path: Path | None, device: str, with_spz: bool = True
    ):
        """Initialize Engine."""
        self.output_path = output_path
        self.with_spz = with_spz
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.model_status = "idle"  # idle | loading | ready | error
        self.model_message = ""
        self.predictor = None
        self.jobs: list[Job] = []
        self.lock = threading.Lock()
        self.pending: queue.Queue[Job] = queue.Queue()
        self.upload_dir = Path(tempfile.mkdtemp(prefix="sharp-app-"))
        threading.Thread(target=self._run, daemon=True).start()

    def add(self, name: str, data: bytes) -> Job:
        """Queue an uploaded image."""
        name = Path(name).name or "image"
        with self.lock:
            job_id = len(self.jobs) + 1
            source = self.upload_dir / f"{job_id:04d}{Path(name).suffix}"
            source.write_bytes(data)
            job = Job(id=job_id, name=name, source=source)
            self.jobs.append(job)
        self.pending.put(job)
        return job

    def state(self) -> dict:
        """Return a snapshot for the page."""
        with self.lock:
            return {
                "device": self.device,
                "model": self.model_status,
                "modelMessage": self.model_message,
                "outputPath": str(self.output_path),
                "jobs": [job.to_json() for job in self.jobs],
            }

    def find(self, job_id: int) -> Job | None:
        """Look up a job by id."""
        with self.lock:
            return next((job for job in self.jobs if job.id == job_id), None)

    def _load_model(self) -> None:
        self.model_status = "loading"
        if self.checkpoint_path is None:
            LOGGER.info("Loading model (downloaded from %s on first use).", DEFAULT_MODEL_URL)
            state_dict = torch.hub.load_state_dict_from_url(DEFAULT_MODEL_URL, progress=True)
        else:
            LOGGER.info("Loading checkpoint from %s", self.checkpoint_path)
            state_dict = torch.load(self.checkpoint_path, weights_only=True)
        predictor = create_predictor(PredictorParams())
        predictor.load_state_dict(state_dict)
        predictor.eval()
        predictor.to(self.device)
        self.predictor = predictor
        self.model_status = "ready"

    def _output_stem(self, name: str, suffixes: list[str]) -> Path:
        """Pick an output name (without suffix) that does not overwrite an earlier result."""
        stem = re.sub(r"[^\w.\- ]+", "_", Path(name).stem).strip() or "image"
        candidate = self.output_path / stem
        counter = 2
        while any(candidate.with_name(candidate.name + suffix).exists() for suffix in suffixes):
            candidate = self.output_path / f"{stem}-{counter}"
            counter += 1
        return candidate

    def _convert(self, job: Job) -> None:
        """Turn an uploaded .ply into an .spz."""
        self.output_path.mkdir(exist_ok=True, parents=True)
        target = self._output_stem(job.name, [".spz"])
        target = target.with_name(target.name + ".spz")
        try:
            spz_utils.ply_to_spz(job.source, target)
        except Exception as error:
            target.unlink(missing_ok=True)
            raise ValueError("This .ply could not be read as a Gaussian splat.") from error
        job.outputs = [target]

    def _predict(self, job: Job) -> None:
        """Run the model on an uploaded image."""
        if self.predictor is None:
            try:
                self._load_model()
            except Exception as error:
                self.model_status = "error"
                self.model_message = str(error)
                raise
        try:
            image, _, f_px = io.load_rgb(job.source)
        except Exception as error:
            raise ValueError("This file could not be read as an image.") from error
        height, width = image.shape[:2]
        gaussians = predict_image(self.predictor, image, f_px, torch.device(self.device))
        self.output_path.mkdir(exist_ok=True, parents=True)
        suffixes = [".ply", ".spz"] if self.with_spz else [".ply"]
        stem = self._output_stem(job.name, suffixes)
        ply_path = stem.with_name(stem.name + ".ply")
        plydata = save_ply(gaussians, f_px, (height, width), ply_path)
        job.outputs = [ply_path]
        if self.with_spz:
            spz_path = stem.with_name(stem.name + ".spz")
            spz_utils.ply_to_spz(plydata, spz_path)
            job.outputs = [spz_path, ply_path]

    def _run(self) -> None:
        while True:
            job = self.pending.get()
            job.status = "working"
            started = time.monotonic()
            try:
                if job.source.suffix.lower() == ".ply":
                    self._convert(job)
                else:
                    self._predict(job)
                job.seconds = time.monotonic() - started
                job.status = "done"
                LOGGER.info("Saved %s (%.1fs)", job.outputs[0], job.seconds)
            except Exception as error:
                LOGGER.exception("Could not process %s", job.name)
                job.message = str(error) or type(error).__name__
                job.status = "error"
            finally:
                job.source.unlink(missing_ok=True)


def reveal(path: Path) -> None:
    """Show a file or folder in the system file browser."""
    if sys.platform == "darwin":
        command = ["open", "-R", str(path)] if path.is_file() else ["open", str(path)]
    elif sys.platform == "win32":
        command = ["explorer", str(path if path.is_dir() else path.parent)]
    else:
        command = ["xdg-open", str(path if path.is_dir() else path.parent)]
    subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def make_handler(engine: Engine, allowed_hosts: set[str]) -> type[BaseHTTPRequestHandler]:
    """Create the request handler class bound to an engine."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            LOGGER.debug("%s " + format, self.address_string(), *args)

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
            self._send(status, json.dumps(payload).encode(), "application/json")

        def _local(self) -> bool:
            """Refuse requests addressed to any name but this computer's own."""
            if self.headers.get("Host", "") in allowed_hosts:
                return True
            self._json({"error": "forbidden"}, HTTPStatus.FORBIDDEN)
            return False

        def do_GET(self) -> None:
            if not self._local():
                return
            url = urlparse(self.path)
            if url.path == "/":
                self._send(HTTPStatus.OK, PAGE_PATH.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/state":
                self._json(engine.state())
            else:
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if not self._local():
                return
            if self.headers.get(REQUIRED_HEADER) != "1":
                self._json({"error": "forbidden"}, HTTPStatus.FORBIDDEN)
                return
            url = urlparse(self.path)
            query = parse_qs(url.query)
            length = int(self.headers.get("Content-Length") or 0)

            if url.path == "/api/jobs":
                if length <= 0 or length > MAX_UPLOAD_BYTES:
                    self._json({"error": "file is empty or too large"}, HTTPStatus.BAD_REQUEST)
                    return
                name = query.get("name", ["image"])[0]
                job = engine.add(name, self.rfile.read(length))
                self._json(job.to_json())
            elif url.path == "/api/reveal":
                job_id = query.get("id", [None])[0]
                job = engine.find(int(job_id)) if job_id and job_id.isdigit() else None
                if job is not None and job.outputs and job.outputs[0].exists():
                    reveal(job.outputs[0])
                else:
                    engine.output_path.mkdir(exist_ok=True, parents=True)
                    reveal(engine.output_path)
                self._json({"ok": True})
            elif url.path == "/api/quit":
                self._json({"ok": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
            else:
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    return Handler


@click.command()
@click.option(
    "-o",
    "--output-path",
    type=click.Path(path_type=Path, file_okay=False),
    default=Path.home() / "sharp-out",
    show_default=True,
    help="Folder to save the predicted Gaussians to.",
)
@click.option(
    "-c",
    "--checkpoint-path",
    type=click.Path(path_type=Path, dir_okay=False, exists=True),
    default=None,
    help="Path to the .pt checkpoint. If not provided, downloads the default model automatically.",
)
@click.option(
    "--device",
    type=str,
    default="default",
    help="Device to run on. ['cpu', 'mps', 'cuda']",
)
@click.option(
    "--spz/--no-spz",
    "with_spz",
    default=True,
    help="Also save a compact .spz next to each .ply.",
)
@click.option("--port", type=int, default=7861, show_default=True, help="Port to serve on.")
@click.option("--open/--no-open", "open_browser", default=True, help="Open the page in a browser.")
@click.option("-v", "--verbose", is_flag=True, help="Activate debug logs.")
def app_cli(
    output_path: Path,
    checkpoint_path: Path | None,
    device: str,
    with_spz: bool,
    port: int,
    open_browser: bool,
    verbose: bool,
):
    """Open a local page for turning photos into Gaussians."""
    logging_utils.configure(logging.DEBUG if verbose else logging.INFO)

    if device == "default":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    address = f"http://127.0.0.1:{port}/"
    engine = Engine(output_path.expanduser().resolve(), checkpoint_path, device, with_spz)
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(engine, allowed_hosts))
    except OSError:
        # Most likely the app is already running: show that one instead.
        LOGGER.info("Port %d is in use. If SHARP is already running, it is at %s", port, address)
        if open_browser:
            webbrowser.open(address)
        return

    LOGGER.info("SHARP is running at %s (device: %s)", address, device)
    LOGGER.info("Results are saved to %s. Press Ctrl+C to quit.", engine.output_path)
    if open_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        LOGGER.info("SHARP has stopped.")
