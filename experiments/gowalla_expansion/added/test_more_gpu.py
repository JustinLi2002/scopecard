"""The locked test_more.py with one change (GOWALLA_EXPANSION_DESIGN.md, Section 10, entry 1).

One test cuts a toy SimpleX run off after epoch 7, so the toy run must last at least eight epochs. Two of three seeds stop
earlier, and a GPU draws other random numbers than the processor: seed 1 is long enough on the processor only. The test now
takes the first seed whose toy run lasts eight epochs, which on the processor is seed 1 as before. The locked file is read,
not changed, and every other line of it runs as it is.

usage: as test_more.py
"""
import os

LOCKED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'test_more.py')
OLD = """        base = ['--target', d, '--kind', kind, '--seed', '1', '--device', DEV, '--set', toy, '--out']
        quiet(TS.main, base + [run])
        meta = A.read_json(os.path.join(run, 'meta.json'))
"""
NEW = """        for seed in range(1, 61):
            shutil.rmtree(run, ignore_errors=True)
            base = ['--target', d, '--kind', kind, '--seed', str(seed), '--device', DEV, '--set', toy, '--out']
            quiet(TS.main, base + [run])
            meta = A.read_json(os.path.join(run, 'meta.json'))
            if meta['epochs_run'] >= 8:
                break
        print('  toy run of %s: seed %d, %d epochs' % (kind, seed, meta['epochs_run']), flush=True)
"""

with open(LOCKED, encoding='utf-8') as f:
    source = f.read()
if source.count(OLD) != 1:
    raise SystemExit('test_more.py is not the locked version')
exec(compile(source.replace(OLD, NEW), LOCKED, 'exec'), {'__name__': '__main__', '__file__': LOCKED})
