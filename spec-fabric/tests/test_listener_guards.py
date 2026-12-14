"""Listener bind guards + bench_lan argument validation (PR #7 review).

The draft proxy and the native verifier default to loopback; a
non-loopback bind is only allowed pinned to one trusted peer. And a
zero-token bench run is a usage error, not a ZeroDivisionError.
"""

import sys
import unittest
from unittest import mock

from specfabric.draft_proxy import _bind_problem, serve
from specfabric.drivers import bench_lan


class TestBindGuards(unittest.TestCase):

    def test_loopback_needs_no_peer(self):
        self.assertEqual(_bind_problem("127.0.0.1", ""), "")

    def test_ipv6_is_refused_before_the_ipv4_bind(self):
        # ::1 passes a loopback check but AF_INET cannot bind it — refuse it
        # here, the same place sf1_verify refuses a non-IPv4 --bind.
        self.assertIn("not an IPv4", _bind_problem("::1", ""))
        self.assertIn("not an IPv4", _bind_problem("fe80::1", "192.0.2.20"))
        self.assertIn("not an IPv4", _bind_problem("127.0.0.1", "::1"))
        with self.assertRaises(SystemExit):
            serve(0, 0, object(), peer="", bind="::1")

    def test_non_loopback_without_a_peer_is_refused(self):
        problem = _bind_problem("0.0.0.0", "")
        self.assertIn("refusing", problem)
        self.assertIn("--peer", problem)
        self.assertTrue(_bind_problem("192.0.2.20", ""))

    def test_non_loopback_with_a_peer_is_allowed(self):
        self.assertEqual(_bind_problem("0.0.0.0", "192.0.2.20"), "")
        self.assertEqual(_bind_problem("192.0.2.20", "192.0.2.10"), "")

    def test_a_bad_bind_address_is_an_error_not_a_crash(self):
        self.assertIn("not an IP address", _bind_problem("host.example", ""))

    def test_serve_refuses_before_opening_a_socket(self):
        with self.assertRaises(SystemExit):
            serve(0, 0, object(), peer="", bind="0.0.0.0")


class TestNTokensValidation(unittest.TestCase):

    def _main(self, n_tokens):
        argv = ["bench_lan", "--draft-url", "http://x", "--verify-url", "http://y",
                "--n-tokens", str(n_tokens)]
        with mock.patch.object(sys, "argv", argv):
            with self.assertRaises(SystemExit) as caught:
                bench_lan.main()
        return caught.exception.code

    def test_n_tokens_below_one_is_a_usage_error_not_a_traceback(self):
        for n in (0, -3):
            self.assertEqual(self._main(n), 2, n)


if __name__ == "__main__":
    unittest.main()
