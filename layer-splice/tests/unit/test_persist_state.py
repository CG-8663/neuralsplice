"""Default-on per-box state persistence: path conventions, opt-out,
serve() wiring, and the Neural Conductor restart round-trip."""
import argparse
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from layersplice import persist_state, splice_cli, auto_router


def _args(**kw):
    d = dict(model="/models/qwen.gguf", port=8080, session="s0",
             draft="", models_root="", budget_gb=0.0, n_ctx=8192,
             spec_k=0, metacontroller="online", meta_weights="", hot_experts=0,
             meta_trace="", component_profile="", mc_state="", router_state="",
             no_persist_state=False, alt_target="", timeout=300,
             respawn_wait=30, ready_wait=120, tokenizer_url="",
             no_tokenizer=True, dry_run=True, splice_only=False,
             draft_op=False, meta_max_k=None, tier2_shm="")
    d.update(kw)
    return argparse.Namespace(**d)


def _route():
    r = auto_router.Route(mode="monolith")
    r.mode = "monolith"
    r.engine = "llamacpp"
    r.spec_k = 0
    r.serve = {"in": "drv2a", "out": "b2drv", "spec_k": 0, "drafter": ""}
    return r


def _plan():
    return {"session": "s0",
            "channels": [{"name": "drv2a", "dtype": "u32", "shape": [1, 8192]},
                         {"name": "b2drv", "dtype": "u32", "shape": [1, 1, 151936]}],
            "stages": [{"argv": ["/bin/worker", "--model", "m",
                                 "--session", "s0", "--ready-file", "/tmp/w0.ready"],
                        "env": {}, "ready_file": "/tmp/w0.ready"}]}


def _serve_door(args):
    """Run serve() dry-run with the engine probes mocked; return the door argv."""
    p = argparse.Namespace(arch="qwen3", fmt="gguf", is_moe=False,
                           params_total=1.0, params_active=1.0, size_bytes=1000)
    with mock.patch.object(splice_cli, "find_splice_core", return_value="/bin/core"), \
         mock.patch.object(splice_cli, "auto_router") as router, \
         mock.patch.object(splice_cli, "native_commands", return_value=[]), \
         mock.patch.object(splice_cli, "alternate_env", return_value={}), \
         mock.patch.object(splice_cli, "find_tokenizer", return_value=None), \
         mock.patch("sys.stdout", new_callable=io.StringIO) as stdout:
        router.profile_model.return_value = p
        router.probe_engines.return_value = {"llamacpp-cpu": {"spawnable": True}}
        router.discover_draft.return_value = None
        router.decide.return_value = _route()
        router.emit_plan.return_value = _plan()
        rc = splice_cli.serve(args)
    assert rc == 0
    return json.loads(stdout.getvalue())["door"]


class StateRoot(unittest.TestCase):
    def test_env_precedence(self):
        with mock.patch.dict(os.environ, {"SPLICE_STATE_DIR": "/x"}, clear=False):
            self.assertEqual(persist_state.state_root(), Path("/x"))
        env = {"XDG_STATE_HOME": "/xdg"}
        self.assertEqual(persist_state.state_root(env), Path("/xdg/neuralsplice"))
        env = {}
        with tempfile.TemporaryDirectory(prefix="ns-home-") as home_d:
            home = Path(home_d)   # fake home; no literal home-dir path
            with mock.patch.object(Path, "home", return_value=home):
                self.assertEqual(persist_state.state_root(env),
                                 home / ".local/state/neuralsplice")

    def test_persist_disabled_values(self):
        for v in ("1", "true", "YES", "on"):
            self.assertTrue(persist_state.persist_disabled({"SPLICE_NO_PERSIST": v}))
        for v in ("", "0", "false", "no"):
            self.assertFalse(persist_state.persist_disabled({"SPLICE_NO_PERSIST": v}))
        self.assertFalse(persist_state.persist_disabled({}))

    def test_fingerprint_is_stable_and_sensitive(self):
        a = persist_state.fingerprint("m1", 7)
        self.assertEqual(a, persist_state.fingerprint("m1", 7))
        self.assertNotEqual(a, persist_state.fingerprint("m1", 8))
        self.assertRegex(a, r"^[0-9a-f]{16}$")


class ServePersistence(unittest.TestCase):
    def setUp(self):
        self.td = __import__("tempfile").TemporaryDirectory()
        self.state_dir = Path(self.td.name)
        # conftest sets SPLICE_NO_PERSIST=1 suite-wide; persistence tests opt in.
        self.env = mock.patch.dict(os.environ, {"SPLICE_STATE_DIR": str(self.state_dir)})
        self.env.start()
        os.environ.pop("SPLICE_NO_PERSIST", None)

    def tearDown(self):
        os.environ["SPLICE_NO_PERSIST"] = "1"
        self.env.stop()
        self.td.cleanup()

    def test_default_on_wires_all_three_state_paths(self):
        door = _serve_door(_args())
        joined = " ".join(door)
        for flag in ("--mc-state", "--router-state"):
            i = door.index(flag)
            path = Path(door[i + 1])
            self.assertEqual(path.parent, self.state_dir)
            self.assertTrue(path.name.startswith(("reflex-", "router-")))
        self.assertIn("--mc-state", joined)
        self.assertIn("--router-state", joined)
        # No cached hardware profile exists yet -> none is passed.
        self.assertNotIn("--component-profile", joined)

    def test_explicit_paths_win_over_defaults(self):
        custom = str(self.state_dir / "mine.json")
        door = _serve_door(_args(mc_state=custom, router_state="",
                                 component_profile=str(self.state_dir / "p.json")))
        i = door.index("--mc-state")
        self.assertEqual(door[i + 1], custom)
        i = door.index("--component-profile")
        self.assertTrue(door[i + 1].endswith("p.json"))

    def test_no_persist_flag_disables_defaults(self):
        door = _serve_door(_args(no_persist_state=True))
        joined = " ".join(door)
        self.assertNotIn("--mc-state", joined)
        self.assertNotIn("--router-state", joined)

    def test_env_opt_out_disables_defaults(self):
        os.environ["SPLICE_NO_PERSIST"] = "1"
        try:
            door = _serve_door(_args())
        finally:
            os.environ.pop("SPLICE_NO_PERSIST", None)
        joined = " ".join(door)
        self.assertNotIn("--mc-state", joined)
        self.assertNotIn("--router-state", joined)

    def test_metacontroller_off_never_persists(self):
        door = _serve_door(_args(metacontroller="off"))
        joined = " ".join(door)
        self.assertNotIn("--mc-state", joined)
        self.assertNotIn("--router-state", joined)

    def test_state_paths_are_per_route(self):
        d1 = _serve_door(_args())
        d2 = _serve_door(_args(alt_target="llamacpp-cpu"))
        m1 = d1[d1.index("--mc-state") + 1]
        m2 = d2[d2.index("--mc-state") + 1]
        self.assertNotEqual(m1, m2)


if __name__ == "__main__":
    unittest.main()
