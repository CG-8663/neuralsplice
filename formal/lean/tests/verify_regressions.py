"""Exercise the actual pinned Lean compiler, not simulated verdicts."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class TwinTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'formal/lean'
        shutil.copytree(ROOT, self.root, ignore=shutil.ignore_patterns('.lake', '__pycache__'))
        self.goal = self.root / 'NeuralSplice/Proofs/Bandit/idle.lean'

    def verify(self, *args, ok=False):
        run = subprocess.run(['python3', 'verify.py', *args], cwd=self.root,
                             text=True, capture_output=True)
        self.assertEqual(run.returncode == 0, ok, run.stdout + run.stderr)
        return json.loads(run.stdout)

    def test_only_skips_broken_sibling_but_full_gate_does_not(self):
        self.goal.write_text(self.goal.read_text().replace(':= rfl', ':= by skip'))
        self.verify('--only', 'exact_plane', ok=True)
        failure = self.verify('--only', 'NeuralSplice.Bandit.idle')
        self.assertIn('⊢', str(failure['diagnostics']))
        self.verify()

    def test_contract_cannot_be_replaced_with_true(self):
        original = self.goal.read_text()
        self.goal.write_text(original[:original.index('theorem idle')] +
                             'theorem idle (_a : Arm) (_r : Nat) : True := True.intro\nend NeuralSplice.Bandit\n')
        self.assertIn('statement mismatch', str(self.verify('--only', 'idle')['diagnostics']))
        self.goal.write_text(original[:original.index('theorem idle')] +
                             'theorem idle (a : Arm) (r : Nat) (h : False) : '
                             'observe a false r = a := False.elim h\nend NeuralSplice.Bandit\n')
        self.assertIn('statement mismatch', str(self.verify('--only', 'idle')['diagnostics']))

    def test_sorry_and_unused_axiom_rejected(self):
        original = self.goal.read_text()
        self.goal.write_text(original.replace(':= rfl', ':= by sorry'))
        self.verify('--only', 'idle')
        self.goal.write_text(original + '\naxiom unusedEscape : True\n')
        self.verify('--only', 'idle')

    def test_public_umbrella_cannot_drop_a_goal(self):
        facade = self.root / 'NeuralSplice/Bandit.lean'
        facade.write_text(facade.read_text().replace('import NeuralSplice.Proofs.Bandit.idle\n', ''))
        self.assertIn('does not import NeuralSplice.Proofs.Bandit.idle',
                      str(self.verify()['diagnostics']))

    def test_base_rejects_coordinated_spec_and_proof_edits(self):
        def git(*args):
            subprocess.run(['git', *args], check=True, cwd=self.root, capture_output=True)
        git('init', '-q')
        git('add', 'NeuralSplice/Specs')
        git('-c', 'user.name=test', '-c', 'user.email=test@example.org',
            'commit', '-qm', 'immutable baseline')
        spec = self.root / 'NeuralSplice/Specs/Bandit.lean'
        spec.write_text(spec.read_text() + '\n-- changed contract version\n')
        self.goal.write_text(self.goal.read_text() + '\n-- changed in the same PR\n')
        self.assertIn('immutable spec changed', str(self.verify('--base', 'HEAD')['diagnostics']))
        self.verify('--base', 'missing-base')

    def test_spec_import_direction_and_unknown_name(self):
        self.verify('--only', 'no_such_goal')
        spec = self.root / 'NeuralSplice/Specs/Chunks.lean'
        spec.write_text('import NeuralSplice.Bandit\n' + spec.read_text())
        self.assertIn('import', str(self.verify()['diagnostics']))


if __name__ == '__main__':
    unittest.main()
