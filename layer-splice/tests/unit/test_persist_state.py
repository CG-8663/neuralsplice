"""Default-on per-box state persistence: path conventions, opt-out,
serve() wiring, and the Neural Conductor restart round-trip."""
import argparse
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from layersplice import auto_router, persist_state, splice_cli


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
    r.verify = True
    r.spec_k = 0
    r.serve = {"in": "drv2a", "out": "b2drv", "spec_k": 0, "drafter": ""}
    return r


def _spec_route():
    r = _route()
    r.mode = "specsplit"
    r.spec_k = 4
    r.serve = {"in": "drv2a", "out": "b2drv", "spec_k": 4, "drafter": "d2w:w2d"}
    return r


def _plan():
    return {"session": "s0",
            "channels": [{"name": "drv2a", "dtype": "u32", "shape": [1, 8192]},
                         {"name": "b2drv", "dtype": "u32", "shape": [1, 1, 151936]}],
            "stages": [{"argv": ["/bin/worker", "--model", "m",
                                 "--session", "s0", "--ready-file", "/tmp/w0.ready"],
                        "env": {}, "ready_file": "/tmp/w0.ready"}]}


def _serve_door(args, route=None):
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
        router.decide.return_value = route or _route()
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

    def test_adaptive_persists_in_its_own_file(self):
        online = _serve_door(_args())
        adaptive = _serve_door(_args(metacontroller="adaptive"))
        m_online = Path(online[online.index("--mc-state") + 1])
        m_adaptive = Path(adaptive[adaptive.index("--mc-state") + 1])
        self.assertEqual(m_adaptive.parent, self.state_dir)
        # Same box, model and route: switching policies must never hand one the other's state.
        self.assertNotEqual(m_online, m_adaptive)
        self.assertIn("--metacontroller adaptive", " ".join(adaptive))

    def test_a_draft_model_route_defaults_to_the_adaptive_policy(self):
        def policy(**kw):
            door = _serve_door(_args(metacontroller_default=True, **kw), _spec_route())
            return door[door.index("--metacontroller") + 1], door
        chosen, door = policy(metacontroller="on")
        self.assertEqual(chosen, "adaptive")
        self.assertTrue(Path(door[door.index("--mc-state") + 1]).name.startswith("reflex-adaptive-"))
        # A named controller wins, and a route with no draft model keeps the on policy.
        explicit = _serve_door(_args(metacontroller="on"), _spec_route())
        self.assertEqual(explicit[explicit.index("--metacontroller") + 1], "on")
        plain = _serve_door(_args(metacontroller="on", metacontroller_default=True))
        self.assertEqual(plain[plain.index("--metacontroller") + 1], "on")

    def test_state_paths_are_per_route(self):
        d1 = _serve_door(_args())
        d2 = _serve_door(_args(alt_target="llamacpp-cpu"))
        m1 = d1[d1.index("--mc-state") + 1]
        m2 = d2[d2.index("--mc-state") + 1]
        self.assertNotEqual(m1, m2)


class HostProfileBoot(unittest.TestCase):
    """The per-machine profile the conductor's KV spill threshold reads.

    Keyed by box alone: a machine's RAM and storage speed do not depend on the
    model it serves, so one profile serves every model on the host."""

    def setUp(self):
        self.td = __import__("tempfile").TemporaryDirectory()
        self.state_dir = Path(self.td.name)
        self.env = mock.patch.dict(os.environ, {"SPLICE_STATE_DIR": str(self.state_dir)})
        self.env.start()
        os.environ.pop("SPLICE_NO_PERSIST", None)

    def tearDown(self):
        os.environ["SPLICE_NO_PERSIST"] = "1"
        self.env.stop()
        self.td.cleanup()

    def test_path_is_per_box_not_per_model(self):
        a = persist_state.host_profile_path(env={"SPLICE_STATE_DIR": str(self.state_dir)})
        b = persist_state.host_profile_path(env={"SPLICE_STATE_DIR": str(self.state_dir)})
        self.assertEqual(a, b)
        self.assertEqual(a.parent, self.state_dir)
        self.assertTrue(a.name.startswith("hostprofile-"))
        # Another box gets another profile, whatever model it serves.
        with mock.patch.object(persist_state, "_machine_id", return_value="other-box"):
            self.assertNotEqual(a, persist_state.host_profile_path(env={"SPLICE_STATE_DIR": str(self.state_dir)}))

    def test_an_existing_profile_is_passed_to_the_door(self):
        cached = persist_state.host_profile_path()
        cached.write_text(json.dumps({"version": 1, "power": "performance", "ram_read_Bps": 1e10}))
        door = _serve_door(_args())
        self.assertEqual(door[door.index("--host-profile") + 1], str(cached))

    def test_a_missing_profile_is_probed_once_on_first_boot(self):
        # A real launch, not a dry run: measuring takes seconds and writes a
        # scratch file, so only a real launch does it.
        def fake_probe(path):
            Path(path).write_text(json.dumps({"version": 1, "power": "low_power"}))
            return "low_power on battery"

        with mock.patch.object(splice_cli, "_probe_host_profile", side_effect=fake_probe) as probe:
            reported = []
            resolved = splice_cli._resolve_host_profile(_args(), dry_run=False, report=reported.append)
        self.assertEqual(probe.call_count, 1)
        self.assertEqual(resolved, str(persist_state.host_profile_path()))
        self.assertTrue(reported and "measured" in reported[0])
        # A second launch finds the cached profile and does not measure again.
        with mock.patch.object(splice_cli, "_probe_host_profile") as again:
            self.assertEqual(splice_cli._resolve_host_profile(_args(), dry_run=False, report=lambda _l: None), resolved)
        again.assert_not_called()

    def test_a_dry_run_never_measures(self):
        # A dry run prints a command; it must not take seconds, write a scratch
        # file or change any state.
        with mock.patch.object(splice_cli, "_probe_host_profile") as probe:
            self.assertEqual(splice_cli._resolve_host_profile(_args(), dry_run=True), "")
        probe.assert_not_called()
        self.assertFalse(persist_state.host_profile_path().exists())

    def test_a_failed_probe_never_blocks_the_launch(self):
        with mock.patch.object(splice_cli, "_probe_host_profile", return_value=None):
            self.assertEqual(splice_cli._resolve_host_profile(_args(), dry_run=False), "")
            self.assertFalse(persist_state.host_profile_path().exists())

    def test_power_refresh_rewrites_the_profile_only_on_a_change(self):
        # Live adaptation: the door re-reads the profile on USR1, so a change of
        # power mode only has to rewrite it; nothing is restarted.
        profile = persist_state.host_profile_path()
        profile.write_text(json.dumps({"version": 1, "power": "performance", "ram_read_Bps": 1e10,
                                       "ssd_seq_read_Bps": 1e9, "notes": []}))
        modes = iter(["performance", "low_power"])

        def read_power():
            return next(modes, "low_power")

        with mock.patch.object(splice_cli, "_read_power_mode", side_effect=read_power) as probe:
            # Unchanged: nothing is written and nothing needs a re-read.
            self.assertFalse(splice_cli._refresh_host_power(str(profile)))
            # Changed: the profile is rewritten whole, with its measurements kept.
            self.assertTrue(splice_cli._refresh_host_power(str(profile)))
            data = json.loads(profile.read_text())
        self.assertEqual(probe.call_count, 2)
        self.assertEqual(data["power"], "low_power")
        self.assertEqual(data["ram_read_Bps"], 1e10)
        self.assertEqual(data["ssd_seq_read_Bps"], 1e9)

    def test_power_refresh_never_corrupts_a_profile(self):
        # A half-written profile would leave the door unprofiled on its re-read,
        # so the rewrite is atomic and a failed read leaves the file untouched.
        profile = persist_state.host_profile_path()
        original = json.dumps({"version": 1, "power": "performance", "ram_read_Bps": 1e10})
        profile.write_text(original)
        with mock.patch.object(splice_cli, "_read_power_mode", return_value="low_power"), \
             mock.patch.object(splice_cli, "_write_profile_atomic", side_effect=OSError("disk full")):
            self.assertFalse(splice_cli._refresh_host_power(str(profile)))
        self.assertEqual(profile.read_text(), original)
        # No readable profile: there is nothing to refresh.
        profile.write_text("not a profile")
        with mock.patch.object(splice_cli, "_read_power_mode", return_value="low_power"):
            self.assertFalse(splice_cli._refresh_host_power(str(profile)))

    def test_the_power_check_runs_on_its_own_interval(self):
        # A subprocess per loop pass (once a second) would be a steady cost; the
        # check runs at most this often. The first clock read is at construction.
        clock = iter([100.0, 100.0, 101.0, 129.0, 131.0, 132.0])
        due = splice_cli._PowerRefresh(every_s=30.0, clock=lambda: next(clock))
        self.assertFalse(due())  # t=100: not yet
        self.assertFalse(due())  # t=101
        self.assertFalse(due())  # t=129
        self.assertTrue(due())   # t=131: 31 s since the last check
        self.assertFalse(due())  # t=132: the interval restarted at 131

    def test_the_reload_signal_is_sent_only_when_the_door_was_given_a_profile(self):
        # Contract with the door: USR1 is sent only when a host profile was
        # handed over, because that is exactly when the door arms its handler.
        # An unprofiled door has no handler, so the default action of USR1 would
        # terminate it: the signal must never be requested in that case.
        profile = persist_state.host_profile_path()
        profile.write_text(json.dumps({"version": 1, "power": "performance", "ram_read_Bps": 1e10}))
        # No profile in use: the power mode changes, and nothing is signalled.
        with mock.patch.object(splice_cli, "_read_power_mode", return_value="low_power") as probe:
            self.assertFalse(splice_cli._signal_power_change(""))
        self.assertEqual(probe.call_count, 0)
        self.assertEqual(json.loads(profile.read_text())["power"], "performance")
        # A profile in use: the change rewrites it and asks for the re-read.
        with mock.patch.object(splice_cli, "_read_power_mode", return_value="low_power"):
            self.assertTrue(splice_cli._signal_power_change(str(profile)))
        self.assertEqual(json.loads(profile.read_text())["power"], "low_power")

    def test_the_probe_is_a_subprocess_not_an_import(self):
        # The lanes are kept apart: this package may not import the composer
        # package that implements the probe (tools/test_boundaries.py). It runs
        # `splice profile-host` instead, the way it runs splice-core.
        target = self.state_dir / "p.json"
        target.write_text('{"version": 1, "power": "low_power"}')

        def fake_run(argv, **kwargs):
            self.assertEqual(argv[:3], ["splice", "profile-host", "--profile-out"])
            self.assertEqual(argv[3], str(target))
            return subprocess.CompletedProcess(argv, 0, stdout="RAM 10.3 GB/s, power performance\n", stderr="")

        with mock.patch.object(splice_cli.subprocess, "run", side_effect=fake_run) as run:
            summary = splice_cli._probe_host_profile(str(target))
        run.assert_called_once()
        self.assertIn("RAM 10.3 GB/s", summary)
        # Bounded: the probe writes a scratch file and can hang on a device
        # that is going away.
        self.assertLessEqual(run.call_args.kwargs.get("timeout", 0), 120)

    def test_without_the_composer_command_the_host_stays_unprofiled(self):
        # No `splice` on PATH (an install of this package alone), or a probe
        # that failed or wrote nothing: the host stays unprofiled and nothing
        # is left behind, and a launch is never blocked.
        target = self.state_dir / "p.json"
        for outcome in (FileNotFoundError("splice"), subprocess.TimeoutExpired("splice", 90),
                        subprocess.CompletedProcess("splice", 1, stdout="", stderr="boom")):

            def raise_or_return(argv, _o=outcome, **kwargs):
                if isinstance(_o, Exception):
                    raise _o
                return _o

            with mock.patch.object(splice_cli.subprocess, "run", side_effect=raise_or_return):
                self.assertIsNone(splice_cli._probe_host_profile(str(target)))
            self.assertFalse(target.exists())
        # A command that succeeds but writes no profile is not a profile.
        with mock.patch.object(splice_cli.subprocess, "run",
                               return_value=subprocess.CompletedProcess("splice", 0, stdout="", stderr="")):
            self.assertIsNone(splice_cli._probe_host_profile(str(target)))

    def test_explicit_profile_and_opt_outs(self):
        explicit = str(self.state_dir / "mine.json")
        Path(explicit).write_text("{}")
        door = _serve_door(_args(host_profile=explicit))
        self.assertEqual(door[door.index("--host-profile") + 1], explicit)
        for opt_out in (dict(no_persist_state=True), dict(metacontroller="off")):
            door = _serve_door(_args(**opt_out))
            self.assertNotIn("--host-profile", door)
        os.environ["SPLICE_NO_PERSIST"] = "1"
        try:
            self.assertNotIn("--host-profile", _serve_door(_args()))
        finally:
            os.environ.pop("SPLICE_NO_PERSIST", None)


if __name__ == "__main__":
    unittest.main()
