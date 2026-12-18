#!/usr/bin/env python3
"""Check the frozen model against real Lean declarations; stdout is one JSON verdict."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent
SPECS = Path('NeuralSplice/Specs')
NAME = r'[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*'


class Rejected(Exception):
    pass


def run(*args, source=None, env=None):
    p = subprocess.run(args, cwd=ROOT, text=True, input=source, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode:
        diagnostics = []
        for line in p.stdout.splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                record = None
            if isinstance(record, dict) and 'severity' in record:
                diagnostics.append(record)
        raise Rejected(diagnostics or [p.stdout.strip() or f'{args[0]} exited {p.returncode}'])
    return p.stdout.strip()


def unchanged(base):
    oid = run('git', 'rev-parse', '--verify', '--end-of-options', base + '^{commit}')
    # Compare against the event's base, never a digest supplied by the change.
    # New contract files may be added; existing versions cannot be replaced.
    changed = run('git', 'diff', '--no-ext-diff', '--no-renames', '--name-only',
                  '--diff-filter=MDT', oid, '--', str(SPECS), 'NeuralSplice/Examples')
    if changed:
        raise Rejected([f'immutable spec changed: {changed}'])


def contracts():
    goals = {}
    lib = Path(run('lean', '--print-libdir')).resolve()
    for src in sorted((ROOT / SPECS).glob('*.lean')):
        if src.is_symlink() or src.parent.is_symlink():
            raise Rejected([f'spec must be a regular source: {src.name}'])
        # Lean itself parses the import header, including comments/modifiers.
        # No proof .olean, Lake package, or project kernel is on the allowlist.
        deps = run('lean', '--deps', str(src), env=dict(os.environ, LEAN_PATH=str(ROOT)))
        for dep in map(Path, deps.splitlines()):
            dep = dep.resolve()
            if not dep.is_relative_to(lib) and not (
                dep.parent == ROOT / SPECS and dep.with_suffix('.lean').is_file()
            ):
                raise Rejected([f'{src.name}: forbidden spec import {dep}'])
        ns = None
        for line in src.read_text().splitlines():
            if m := re.fullmatch(r'namespace (NeuralSplice\.' + NAME + ')', line):
                ns = m[1]
            if m := re.match(r'^def Claims\.(' + NAME + r')\s', line):
                if not ns:
                    raise Rejected([f'{src.name}: missing claim namespace'])
                name = ns + '.' + m[1]
                if name in goals:
                    raise Rejected([f'duplicate claim: {name}'])
                mod = f'NeuralSplice.Proofs.{src.stem}.{m[1].replace(".", "_")}'
                goals[name] = (ns + '.Claims.' + m[1], mod)
    if not goals:
        raise Rejected(['no frozen contracts found'])
    return goals


def verify(only):
    goals = contracts()
    if only:
        matches = [n for n in goals if n == only or n.endswith('.' + only)]
        if len(matches) != 1:
            raise Rejected([f'unknown or ambiguous theorem: {only}', *matches])
        goals = {matches[0]: goals[matches[0]]}
    proof_modules = {mod for _, mod in goals.values()}
    # Always load the canonical spec independently of what the proof imports.
    modules = proof_modules | {'NeuralSplice.Specs.' + mod.split('.')[2] for mod in proof_modules}
    if not only:
        modules |= {'.'.join(p.relative_to(ROOT).with_suffix('').parts)
                    for p in (ROOT / 'NeuralSplice').rglob('*.lean')}
        modules.add('NeuralSplice')  # also compile all the original examples
    if any(not re.fullmatch(NAME, mod) for mod in modules):
        raise Rejected(['invalid Lean module name'])
    imports = modules if only else {'NeuralSplice'}
    commands = [f'import {mod}' for mod in sorted(imports)] + ['import TwinAudit']
    commands += [f'#twin_import {mod}' for mod in sorted(modules)]
    commands.append('#twin_module NeuralSplice')
    commands += [f'#twin_check {n} {claim}' for n, (claim, _) in goals.items()]
    try:
        run('lake', '--no-ansi', 'build', '+TwinAudit', *('+' + mod for mod in sorted(modules)))
    except Rejected:
        if only:
            # A failed Lake build renders text. Ask the compiler for source ranges,
            # open goals and diagnostic kind for the selected function instead.
            path = next(iter(proof_modules)).replace('.', '/') + '.lean'
            run('lake', 'lean', path, '--', '--json')
        raise
    run('lake', 'env', 'lean', '--json', '--stdin', source='\n'.join(commands) + '\n')
    if not only:
        # Recheck each compiled project module from its imports in a new process.
        # The local single-proof loop avoids replaying unrelated modules.
        run('lake', 'env', 'leanchecker', 'NeuralSplice')
    return len(goals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', metavar='FN', help='one theorem (unique suffix or full name)')
    parser.add_argument('--base', help='reject any edits to existing specs since this git commit')
    args = parser.parse_args()
    try:
        if args.base:
            unchanged(args.base)
        count = verify(args.only)
        result = dict(status='passed', checked=count)
    except (Rejected, OSError) as exc:
        result = dict(status='failed', diagnostics=exc.args[0] if isinstance(exc, Rejected) else [str(exc)])
    print(json.dumps(dict(only=args.only, **result), ensure_ascii=False))
    return int(result['status'] != 'passed')


if __name__ == '__main__':
    raise SystemExit(main())
