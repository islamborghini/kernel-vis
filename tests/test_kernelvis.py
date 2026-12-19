from contextlib import redirect_stderr, redirect_stdout
from http.client import HTTPConnection
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

import kernelvis


HARNESS = """
import json
import os
from pathlib import Path
import sys

source = Path(sys.argv[1])
original = Path(os.environ["KERNELVIS_SOURCE_DIR"]) / source.name
assert source != original and source.read_bytes() == original.read_bytes()
text = source.read_text()
correct = "wrong" not in text
samples = [float("inf")] if "invalid" in text else [9.1, 8.9] if "slow" in text else [3.1, 2.9]
print(json.dumps({
    "gpu": "Fixture",
    "dtype": "FP32",
    "shape": "4096 × 2048",
    "correct": correct,
    "samplesUs": samples if correct else [],
}))
"""


class WorkbenchTest(unittest.TestCase):
    def setUp(self):
        storage = TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        self.root = Path(storage.name)
        self.harness = self.root / "harness.py"
        self.harness.write_text(HARNESS, encoding="utf-8")
        self.web = self.root / "web"
        self.web.mkdir()
        (self.web / "index.html").write_text("Workbench")
        self.private = self.root / ".kernelvis" / "reports"
        patches = patch.multiple(kernelvis, WEB_DIR=self.web, REPORT_DIR=self.private)
        patches.start()
        self.addCleanup(patches.stop)

    def bench(self, source, *arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = kernelvis.main(["bench", str(source), "--harness", str(self.harness), *arguments])
        return status, stdout.getvalue(), stderr.getvalue()

    def start_server(self):
        server = kernelvis.ThreadingHTTPServer(("127.0.0.1", 0), kernelvis.WorkbenchHandler)
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_port

    def request(self, port, target, *, method="GET", headers=None):
        connection = HTTPConnection("127.0.0.1", port, timeout=2)
        try:
            connection.request(method, target, headers=headers or {})
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    def test_benchmark_publishes_exact_source_and_baseline(self):
        original = self.root / "kernel.cu"
        source = "// tile padding ± one\r\n"
        original.write_bytes(source.encode("utf-8"))
        baseline = self.root / "prior.cu"
        baseline.write_text("// slow")
        exported = self.root / "result.json"
        port = self.start_server()
        self.assertEqual(self.request(port, "/api/reports"), (200, b"[]"))
        status, stdout, stderr = self.bench(
            original, "--baseline", str(baseline), "--output", str(exported),
            "--parent-id", "parent", "--name", "Tiled", "--note", "Changed padding",
        )
        self.assertEqual((status, stderr), (0, ""))
        report = json.loads(stdout)
        self.assertEqual(report["source"], source)
        self.assertEqual(report["samplesUs"], [3.1, 2.9])
        self.assertEqual(report["baselineUs"], [9.1, 8.9])
        self.assertEqual(report["baselineName"], "prior")
        self.assertEqual(
            (report["version"], report["name"], report["parentId"], report["note"]),
            (1, "Tiled", "parent", "Changed padding"),
        )
        self.assertEqual(exported.read_text(encoding="utf-8"), stdout)
        status, body = self.request(port, "/api/reports")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), [report])
        status, _, stderr = self.bench(original, "--output", str(exported))
        self.assertEqual(status, 2)
        self.assertIn("already exists", stderr)
        self.assertEqual(exported.read_text(encoding="utf-8"), stdout)

    def test_publishes_wrong_answer_without_timings_and_rejects_invalid_timings(self):
        source = self.root / "kernel.cu"
        source.write_text("// wrong")
        status, stdout, stderr = self.bench(source)
        self.assertEqual((status, stderr), (1, ""))
        report = json.loads(stdout)
        self.assertIs(report["correct"], False)
        self.assertEqual(report["samplesUs"], [])
        source.write_text("// invalid")
        status, stdout, stderr = self.bench(source)
        self.assertEqual((status, stdout), (2, ""))
        self.assertIn("finite, positive", stderr)
        self.assertEqual(kernelvis.reports(), [report])

    def test_rejects_blank_report_source_name_and_parent_before_running_harness(self):
        source = self.root / "kernel.cu"
        for text, arguments, expected in (
            ("", (), "nonempty CUDA source"),
            ("\ufeff \n", (), "nonempty CUDA source"),
            ("// code", ("--name", ""), "Benchmark name must be nonempty"),
            ("// code", ("--parent-id", "\u00a0"), "Parent ID must be nonempty"),
        ):
            with self.subTest(text=text, arguments=arguments):
                source.write_text(text, encoding="utf-8")
                with patch.object(kernelvis, "harness_result") as harness_result:
                    status, stdout, stderr = self.bench(source, *arguments)
                    harness_result.assert_not_called()
                self.assertEqual((status, stdout), (2, ""))
                self.assertIn(expected, stderr)
        self.assertEqual(kernelvis.reports(), [])

    def test_limits_report_source_to_browser_utf16_length(self):
        source = self.root / "kernel.cu"
        code = "\U0001f600" * (kernelvis.MAX_SOURCE_LENGTH // 2)
        source.write_text(code, encoding="utf-8")
        status, stdout, stderr = self.bench(source)
        self.assertEqual((status, stderr), (0, ""))
        self.assertEqual(json.loads(stdout)["source"], code)
        source.write_text(code + "a", encoding="utf-8")
        with patch.object(kernelvis, "harness_result") as harness_result:
            status, stdout, stderr = self.bench(source)
            harness_result.assert_not_called()
        self.assertEqual((status, stdout), (2, ""))
        self.assertIn("500,000 UTF-16 code units", stderr)
        self.assertEqual(len(kernelvis.reports()), 1)

    def test_server_limits_reads_to_local_same_origin_workbench(self):
        port = self.start_server()
        self.assertEqual(self.request(port, "/"), (200, b"Workbench"))
        self.assertEqual(self.request(port, "/", method="HEAD"), (200, b""))
        self.assertEqual(self.request(port, "/api/reports", method="POST")[0], 501)
        self.assertEqual(self.request(port, "/api/reports", headers={"Host": "example.com"})[0], 403)
        self.assertEqual(
            self.request(port, "/api/reports", headers={"Origin": "http://example.com"})[0], 403
        )
        self.assertEqual(
            self.request(port, "/api/reports", headers={"Sec-Fetch-Site": "cross-site"})[0], 403
        )
        self.assertEqual(self.request(port, "/%2e%2e/harness.py")[0], 404)
        (self.web / "outside").symlink_to(self.harness)
        self.assertEqual(self.request(port, "/outside")[0], 404)


if __name__ == "__main__":
    unittest.main()
