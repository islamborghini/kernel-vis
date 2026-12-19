#!/usr/bin/env python3
"""Serve the workbench and publish results from trusted local benchmark harnesses."""

import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import unquote, urlsplit
from uuid import uuid4


ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
REPORT_DIR = ROOT / ".kernelvis" / "reports"
MAX_SOURCE_LENGTH = 500_000
JS_WHITESPACE = (
    "\t\n\v\f\r \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006"
    "\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
)


def reports():
    result = []
    for path in REPORT_DIR.glob("*.json"):
        if path.is_symlink():
            continue
        try:
            report = json.loads(path.read_bytes())
            validate_result(report)
        except (OSError, ValueError):
            continue
        if report.get("version") == 1 and report.get("id") == path.stem and all(
            isinstance(report.get(key), str) for key in ("name", "source", "createdAt")
        ):
            result.append(report)
    return sorted(result, key=lambda report: report["createdAt"], reverse=True)


class WorkbenchHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        authority = self.headers.get_all("Host", [])
        port = self.server.server_port
        hosts = {"127.0.0.1", "localhost"}
        allowed = {f"{host}:{port}" for host in hosts}
        if port == 80:
            allowed.update(hosts)
        if len(authority) != 1 or authority[0].lower() not in allowed:
            self.send_error(403)
            return
        origin = self.headers.get_all("Origin", [])
        if origin not in ([], [f"http://{authority[0].lower()}"]) or self.headers.get(
            "Sec-Fetch-Site"
        ) in {"cross-site", "same-site"}:
            self.send_error(403)
            return

        try:
            target = urlsplit(self.path)
            route = unquote(target.path, errors="strict")
            if target.netloc or target.scheme or "\x00" in route or "\\" in route:
                raise ValueError
            root = WEB_DIR.resolve()
            path = (root / (route.lstrip("/") or "index.html")).resolve()
            path.relative_to(root)
        except (OSError, RuntimeError, ValueError):
            self.send_error(404)
            return

        if route == "/api/reports":
            data = json.dumps(reports()).encode("utf-8")
            content_type = "application/json"
        elif path.is_file():
            try:
                data = path.read_bytes()
            except OSError:
                self.send_error(404)
                return
            content_type = mimetypes.guess_type(path)[0] or "application/octet-stream"
        else:
            self.send_error(404)
            return

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(data)

    do_HEAD = do_GET

    def log_request(self, code="-", size="-"):
        if code != 200:
            super().log_request(code, size)


def serve(port):
    with ThreadingHTTPServer(("127.0.0.1", port), WorkbenchHandler) as server:
        print(f"KernelVis is running at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def run(command, env):
    result = subprocess.run(
        command, env=env, capture_output=True, encoding="utf-8", errors="replace",
        timeout=300,
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"{Path(command[0]).name} exited with {result.returncode}\n{detail}".strip())
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    return result.stdout


def harness_result(path, source, harness):
    env = dict(os.environ, KERNELVIS_SOURCE_DIR=str(path.parent))
    with tempfile.TemporaryDirectory(prefix="kernelvis-") as directory:
        staged = Path(directory) / path.name
        staged.write_bytes(source.encode("utf-8"))
        if harness is None:
            nvcc = shutil.which("nvcc")
            if not nvcc:
                raise RuntimeError("nvcc was not found. Put it on PATH or pass --harness.")
            binary = str(Path(directory) / "transpose-check")
            run(
                [nvcc, "-O3", "-std=c++17", "-I", str(path.parent), str(staged),
                 str(ROOT / "harnesses" / "transpose.cu"), "-o", binary],
                env,
            )
            command = [binary]
        elif harness.suffix == ".py":
            command = [sys.executable, str(harness), str(staged)]
        else:
            command = [str(harness), str(staged)]
        try:
            result = json.loads(run(command, env))
        except json.JSONDecodeError as error:
            raise ValueError(f"Harness stdout must contain one JSON object: {error}") from error
    return validate_result(result)


def validate_result(result):
    if not isinstance(result, dict):
        raise ValueError("Harness result must be a JSON object.")
    for key in ("gpu", "shape", "dtype"):
        if not isinstance(result.get(key), str) or not result[key].strip(JS_WHITESPACE):
            raise ValueError(f"Harness result needs a nonempty {key} string.")
    correct = result.get("correct")
    if type(correct) is not bool:
        raise ValueError("Harness result needs a correct boolean.")
    for key in ("samplesUs", "baselineUs"):
        if key == "baselineUs" and key not in result:
            continue
        values = result.get(key)
        if not isinstance(values, list) or any(
            type(value) not in (int, float) or not 0 < value <= sys.float_info.max
            for value in values
        ):
            raise ValueError(f"{key} must be a list of finite, positive microsecond timings.")
        if bool(values) != (correct or key == "baselineUs"):
            raise ValueError(f"Unexpected number of {key} for this correctness result.")
    if "baselineName" in result and (
        "baselineUs" not in result
        or not isinstance(result["baselineName"], str)
        or not result["baselineName"].strip(JS_WHITESPACE)
    ):
        raise ValueError("baselineName requires baselineUs and a nonempty name.")
    return {
        key: result[key] for key in (
            "gpu", "shape", "dtype", "correct", "samplesUs", "baselineUs", "baselineName"
        ) if key in result
    }


def publish(path, contents):
    file = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".report-", delete=False)
    temporary = Path(file.name)
    try:
        with file:
            file.write(contents)
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def bench(args):
    path = args.source.resolve(strict=True)
    source = path.read_bytes().decode("utf-8")
    if not source.strip(JS_WHITESPACE) or len(source.encode("utf-16-le")) > 2 * MAX_SOURCE_LENGTH:
        raise ValueError("Use nonempty CUDA source up to 500,000 UTF-16 code units.")
    name = path.stem if args.name is None else args.name
    if not name.strip(JS_WHITESPACE):
        raise ValueError("Benchmark name must be nonempty.")
    if args.parent_id is not None and not args.parent_id.strip(JS_WHITESPACE):
        raise ValueError("Parent ID must be nonempty when provided.")
    harness = args.harness.resolve(strict=True) if args.harness else None
    baseline_path = args.baseline.resolve(strict=True) if args.baseline else None
    baseline_source = baseline_path.read_bytes().decode("utf-8") if baseline_path else None
    if args.output and args.output.exists():
        raise FileExistsError(f"Report output already exists: {args.output}")
    result = harness_result(path, source, harness)
    if baseline_path:
        baseline = harness_result(baseline_path, baseline_source, harness)
        if not baseline["correct"]:
            raise ValueError("The requested baseline failed correctness.")
        if any(result[key] != baseline[key] for key in ("gpu", "shape", "dtype")):
            raise ValueError("Candidate and baseline must use the same GPU, shape, and data type.")
        result.update(baselineUs=baseline["samplesUs"], baselineName=baseline_path.stem)
    report = {
        "version": 1,
        "id": str(uuid4()),
        "name": name,
        "source": source,
        "createdAt": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        **result,
    }
    if args.parent_id:
        report["parentId"] = args.parent_id
    if args.note:
        report["note"] = args.note
    line = json.dumps(report, allow_nan=False)
    contents = (line + "\n").encode("utf-8")
    if args.output:
        publish(args.output, contents)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    publish(REPORT_DIR / f"{report['id']}.json", contents)
    print(line)
    return 0 if report["correct"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    server = commands.add_parser("serve", help="Open the local, read-only workbench server.")
    server.add_argument("--port", type=int, default=8765)
    benchmark = commands.add_parser("bench", help="Build and run a CUDA benchmark locally.")
    benchmark.add_argument("source", type=Path)
    benchmark.add_argument("--harness", type=Path, help="Trusted executable or Python harness.")
    benchmark.add_argument("--baseline", type=Path, help="Benchmark a second source as the baseline.")
    benchmark.add_argument("--name", help="Display name for this run.")
    benchmark.add_argument("--note", help="Description of this revision or run.")
    benchmark.add_argument("--parent-id", help="ID of the preceding workbench revision.")
    benchmark.add_argument("--output", type=Path, help="Write an additional standalone JSON report.")
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            serve(args.port)
            return 0
        return bench(args)
    except (OSError, OverflowError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        print(f"KernelVis: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
