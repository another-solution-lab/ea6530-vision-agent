import json
import threading
import unittest
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from server import Server, Handler


class StartupHTTP(unittest.TestCase):
    def test_boot_is_responsive_and_never_claims_history_or_running_tasks(self):
        server = Server(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = "http://127.0.0.1:" + str(server.server_port)
        with urlopen(base + "/api/status", timeout=1) as response:
            status = json.load(response)
        self.assertEqual(status["startup"]["state"], "starting")
        self.assertNotIn("latest_alert_id", status)
        self.assertEqual(status["tasks"], [])
        with urlopen(base + "/", timeout=1) as response:
            self.assertIn(b"startupNotice", response.read())
        request = Request(base + "/api/search", data=b"{}", headers={"X-Demo": "1"})
        with self.assertRaises(HTTPError) as caught:
            urlopen(request, timeout=1)
        self.assertEqual(caught.exception.code, 503)
        self.assertTrue(json.load(caught.exception)["error"])
        server.startup_failed = True
        with urlopen(base + "/api/status", timeout=1) as response:
            self.assertEqual(json.load(response)["startup"]["state"], "failed")
