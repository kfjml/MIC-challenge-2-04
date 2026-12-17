"""Opt-in end-to-end check with the bundled HTTP service and a development seed."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer

from pipeline.v2.solve import ROOT_DIR
from pipeline.v2.validation import validate_submission


@unittest.skipUnless(os.environ.get("TEM_HTTP_SMOKE") == "1", "set TEM_HTTP_SMOKE=1 to run the real oracle")
class HttpEntryTest(unittest.TestCase):
    def test_solve_via_http(self):
        from tem_twin3.column_oracle.server import Service, make_handler
        from tem_twin3.column_oracle.score import score

        calls = []

        class CheckedService(Service):
            def call(self, method, args):
                calls.append(method)
                return super().call(method, args)

        service = CheckedService("L1", 801, allow_truth=False, budget=3000, time_limit_s=5400)
        runs = ROOT_DIR / "runs"
        runs.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=runs) as tmp:
            out = Path(tmp) / "submission.json"
            port = int(os.environ.get("TEM_HTTP_PORT", "0"))
            with ThreadingHTTPServer(("127.0.0.1", port), make_handler(service)) as server:
                url = f"http://127.0.0.1:{server.server_port}"
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    subprocess.run(
                        [sys.executable, "solve.py", "--level", "L1", "--seed", "801",
                         "--url", url, "--team", "http-check", "--out", str(out)],
                        cwd=ROOT_DIR, check=True, timeout=5400,
                        env=dict(os.environ, EDMORE_IMAGE_LEDGER=str(Path(tmp) / "images.jsonl")),
                    )
                finally:
                    server.shutdown()
                    thread.join()
            sub = json.loads(out.read_text())
            validate_submission(sub, service.oracle.hidden_parameters(), level="L1", seed=801)
            self.assertEqual(sub["team"], "http-check")
            self.assertGreater(sub["acquisitions"], 0)
            self.assertEqual(sub["acquisitions"], service.oracle.acquisitions)
            self.assertEqual(sub["acquisitions"], calls.count("acquire"))
            self.assertNotIn("truth", calls)
            record = json.loads(out.with_suffix(".run.json").read_text())
            self.assertEqual(record["configuration"]["url"], url + "/call")
            self.assertTrue(record["configuration"]["server"])
            self.assertEqual(record["configuration"]["z_scale"], 1.)
            self.assertIn("solve.py", record["provenance"]["source_sha256"])
            # Offline only. The client had no access to the oracle's answers.
            result = score(sub, service.oracle.truth(), service.oracle.nominal())
            self.assertEqual(len(result["rows"]), 18)
            self.assertTrue(all(math.isfinite(r["error"]) for r in result["rows"]))
            self.assertTrue(0 < result["total"] <= 1)
            print(f"L1, seed 801, {url}, {sub['acquisitions']} frames, score {result['total']:.6f}")
