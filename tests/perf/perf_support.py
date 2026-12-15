"""Support code for the explainability performance gate.

The gate measures the service path, never the model: a stub KServe V2 server
returns zeros with no I/O. Datasets are seeded through the public upload
endpoint so the storage layout is the one production writes.
"""

from __future__ import annotations

import json
import os
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

# h5py reads this at library initialisation; the gate reads the same file the
# service subprocess writes, so file locking must be off on both sides.
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

INPUT_NAME = "credit_inputs"
OUTPUT_NAME = "predict"
FEATURE_COUNT = 4
STARTUP_TIMEOUT = 120.0
REQUEST_TIMEOUT = 120.0


def free_ports(count: int) -> list[int]:
    """Reserve `count` distinct unused loopback ports.

    Sockets are held until every port is allocated; releasing each socket before
    the next bind lets the kernel hand back the same port twice.
    """
    sockets = []
    try:
        for _ in range(count):
            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            sockets.append(sock)
        return [int(sock.getsockname()[1]) for sock in sockets]
    finally:
        for sock in sockets:
            sock.close()


class _StubHandler(BaseHTTPRequestHandler):
    """KServe V2 stub: metadata, health, and an infer endpoint returning zeros."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - base class signature
        """Silence per-request logging; it would distort timings."""

    def _send(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        """Serve model metadata and readiness."""
        if self.path.startswith("/v2/health"):
            self._send({"status": "ready"})
            return
        # The provider rejects metadata whose name differs from the requested model.
        model_name = self.path.rstrip("/").split("/")[-1] or "stub"
        self._send(
            {
                "name": model_name,
                "versions": [],
                "platform": "",
                "inputs": [
                    {
                        "name": INPUT_NAME,
                        "datatype": "FP64",
                        "shape": [-1, FEATURE_COUNT],
                    }
                ],
                "outputs": [
                    {"name": OUTPUT_NAME, "datatype": "FP64", "shape": [-1, 1]}
                ],
            }
        )

    def do_POST(self) -> None:
        """Serve inference, returning one zero per requested row."""
        length = int(self.headers.get("Content-Length", "0"))
        request = json.loads(self.rfile.read(length) or b"{}")
        rows = 1
        inputs = request.get("inputs") or []
        if inputs:
            rows = int(inputs[0]["shape"][0])
        server: StubModelServer = self.server.stub  # type: ignore[attr-defined]
        server.infer_calls += rows
        # The decoder rejects a response whose model_name differs from the request.
        # The provider addresses the model in the URL path, not always in the body.
        segments = self.path.strip("/").split("/")
        path_model = (
            segments[2] if len(segments) > 2 and segments[1] == "models" else ""
        )
        self._send(
            {
                "model_name": request.get("model_name") or path_model or "stub",
                "outputs": [
                    {
                        "name": OUTPUT_NAME,
                        "shape": [rows, 1],
                        "datatype": "FP64",
                        "data": [0.0] * rows,
                    }
                ],
            }
        )


class StubModelServer:
    """Threaded stub model server with a counter of inferred rows."""

    def __init__(self) -> None:
        """Start the stub on a free loopback port."""
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
        self._server.stub = self  # type: ignore[attr-defined]
        self.infer_calls = 0
        self._thread = Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        """Return the base URL of the stub."""
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def close(self) -> None:
        """Stop the stub."""
        self._server.shutdown()
        self._server.server_close()


@dataclass
class Stack:
    """A running service process plus the stub model and its storage directory."""

    api: str
    health: str
    stub: StubModelServer
    storage_dir: Path
    process: subprocess.Popen[bytes]

    def stop(self) -> None:
        """Terminate the service process and the stub model."""
        self.process.terminate()
        try:
            self.process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.process.kill()
        self.stub.close()


def _request(
    url: str, payload: dict[str, Any] | None = None, timeout: float = REQUEST_TIMEOUT
) -> tuple[int, str]:
    if not url.startswith(("http://127.0.0.1:", "http://localhost:")):
        message = f"refusing non-loopback URL in the gate: {url}"
        raise ValueError(message)
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()
    except urllib.error.URLError as exc:
        return 0, str(exc)


def start_stack(
    storage_dir: Path,
    index_mode: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> Stack:
    """Start the stub and a service process bound to loopback ports."""
    stub = StubModelServer()
    http_port, health_port = free_ports(2)
    env = {
        "TLS_REQUIRED": "false",
        "SERVICE_STORAGE_FORMAT": "PVC",
        "STORAGE_DATA_FOLDER": str(storage_dir),
        "STORAGE_DATA_FILENAME": "trustyai.hdf5",
        "TRUSTYAI_ENABLE_EXPLAINER": "true",
        "TRUSTYAI_ENABLE_EXPLAINER_LOCAL": "true",
        "TRUSTYAI_EXPLAINER_ALLOWED_HOSTS": "127.0.0.1",
        "TRUSTYAI_EXPLAINER_ALLOWED_PRIVATE_HOSTS": "127.0.0.1",
        # A4 sends 32 requests; keep admission capacity independent of the runner
        # CPU count so the assertion is deterministic.
        "TRUSTYAI_EXPLAINER_MAX_CONCURRENCY": "16",
        "TRUSTYAI_EXPLAINER_QUEUE_DEPTH": "16",
        "HTTP_PORT": str(http_port),
        "HEALTH_PORT": str(health_port),
        # Keep the Prometheus scheduler off the measured window.
        "SERVICE_METRICS_SCHEDULE": "3600s",
        # Read-only concurrent access to the HDF5 file from the test process.
        "HDF5_USE_FILE_LOCKING": "FALSE",
    }
    if index_mode is not None:
        env["TRUSTYAI_EXPLAINER_INDEX"] = index_mode
    if extra_env:
        env.update(extra_env)
    log_path = storage_dir / "service.log"
    log_file = log_path.open("wb")
    process = subprocess.Popen(
        [sys.executable, "-m", "trustyai_service.main"],
        env={**os.environ, **env},
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    # The child holds its own descriptor; keeping this one open leaks an fd per stack.
    log_file.close()
    api = f"http://127.0.0.1:{http_port}"
    health = f"http://127.0.0.1:{health_port}"
    try:
        _wait_ready(f"http://127.0.0.1:{health_port}", api, process, log_path)
    except RuntimeError:
        process.kill()
        stub.close()
        raise
    return Stack(
        api=api,
        health=health,
        stub=stub,
        storage_dir=storage_dir,
        process=process,
    )


def _wait_ready(
    health_url: str,
    api_url: str,
    process: subprocess.Popen[bytes],
    log_path: Path,
) -> None:
    """Wait for probes, then for the API listener (it starts after migration)."""
    deadline = time.monotonic() + STARTUP_TIMEOUT
    probes_ready = False
    while time.monotonic() < deadline:
        if process.poll() is not None:
            tail = (
                log_path.read_text(errors="replace")[-1500:]
                if log_path.is_file()
                else ""
            )
            message = f"service exited with {process.returncode}:\n{tail}"
            raise RuntimeError(message)
        if not probes_ready:
            probes_ready = (
                _request(f"{health_url}/q/health/ready", timeout=2.0)[0] == 200
            )
        if probes_ready and _request(f"{api_url}/info", timeout=2.0)[0] == 200:
            return
        time.sleep(0.2)
    tail = log_path.read_text(errors="replace")[-1500:] if log_path.is_file() else ""
    message = f"service did not become ready:\n{tail}"
    raise RuntimeError(message)


def seed(api: str, model: str, rows: int, *, chunk: int = 20_000) -> str:
    """Upload `rows` deterministic organic rows and return a prediction id."""
    import numpy as np  # noqa: PLC0415 - optional-heavy import kept local

    rng = np.random.default_rng(1234)
    first_id = ""
    for start in range(0, rows, chunk):
        size = min(chunk, rows - start)
        values = rng.normal(50.0, 10.0, size=(size, FEATURE_COUNT)).round(4).tolist()
        outputs = [[0.0] for _ in range(size)]
        payload = {
            "model_name": model,
            "request": {
                "inputs": [
                    {
                        "name": INPUT_NAME,
                        "shape": [size, FEATURE_COUNT],
                        "datatype": "FP64",
                        "data": values,
                    }
                ]
            },
            "response": {
                "outputs": [
                    {
                        "name": OUTPUT_NAME,
                        "shape": [size, 1],
                        "datatype": "FP64",
                        "data": outputs,
                    }
                ]
            },
        }
        status, body = _request(f"{api}/data/upload", payload)
        if status != 200:
            message = f"seed failed: {status} {body[:200]}"
            raise RuntimeError(message)
        if not first_id:
            first_id = _prediction_ids(api, model)[0]
    return first_id


def _prediction_ids(api: str, model: str) -> list[str]:
    status, body = _request(f"{api}/info/inference/ids/{model}")
    if status != 200:
        message = f"ids failed: {status} {body[:200]}"
        raise RuntimeError(message)
    parsed = json.loads(body)
    raw = parsed.get("ids", []) if isinstance(parsed, dict) else parsed
    return [item["id"] if isinstance(item, dict) else item for item in raw]


def explanation_payload(
    model: str, prediction_id: str, stub_url: str, samples: int
) -> dict[str, Any]:
    """Build a LIME request for the Python service.

    The Java implementation has no REST fallback and needs its own gRPC stub, so a
    parity gate is a separate piece of work; this helper stays single-implementation
    until that gate exists.
    """
    return {
        "predictionId": prediction_id,
        "config": {
            "model": {
                "base_url": stub_url,
                "model_name": model,
                "task": "REGRESSION",
                "input_name": INPUT_NAME,
                "output_name": OUTPUT_NAME,
            },
            "explainer": {
                "num_samples": samples,
                "num_features": FEATURE_COUNT,
                "n_training_rows": 20,
                "confidence": None,
                "seed": 1,
            },
        },
    }


def measure(api: str, payload: dict[str, Any], runs: int) -> list[float]:
    """Run `runs` LIME explanations and return latencies in ms."""
    latencies: list[float] = []
    for _ in range(runs):
        started = time.perf_counter()
        status, body = _request(f"{api}/explainers/local/lime", payload)
        latencies.append((time.perf_counter() - started) * 1000)
        if status != 200:
            message = f"explanation failed: {status} {body[:200]}"
            raise AssertionError(message)
    return latencies


def explain_status(api: str, payload: dict[str, Any]) -> int:
    """Run one explanation and return only its HTTP status."""
    status, _body = _request(f"{api}/explainers/local/lime", payload)
    return status


def metric_value(api_url: str, name: str) -> float:
    """Return the current value of one Prometheus family, summed over series.

    ``/q/metrics`` is registered on the API app, not the health app.
    """
    status, body = _request(f"{api_url}/q/metrics", timeout=30)
    if status != 200:
        message = f"metrics scrape failed: {status} {body[:120]}"
        raise RuntimeError(message)
    total = 0.0
    seen = False
    for line in body.splitlines():
        if line.startswith("#") or not line.startswith(name):
            continue
        seen = True
        total += float(line.rsplit(" ", 1)[1])
    if not seen:
        # A missing family would make the assertion pass vacuously on a build that
        # lacks the instrumentation the assertion exists to check.
        message = f"metric family {name!r} is not exposed by the service"
        raise RuntimeError(message)
    return total


def p50(values: Sequence[float]) -> float:
    """Median of a sample."""
    return statistics.median(values)


def rss_bytes(pid: int) -> int:
    """Resident set size of a process, from /proc when available."""
    status_path = Path(f"/proc/{pid}/status")
    if status_path.is_file():
        for line in status_path.read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
        return 0
    output = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True)
    return int(output.strip()) * 1024
