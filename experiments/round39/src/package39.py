"""Build the reader archive and the statistics bundle from explicit inclusion lists."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def archive(name, patterns):
    paths = sorted({f for pattern in patterns for f in ROOT.glob(pattern) if f.is_file() and not f.name.startswith('dev_')})
    path = ROOT / (name + '.zip')
    manifest = []
    with ZipFile(path.with_suffix('.zip.tmp'), 'w', compression=ZIP_DEFLATED, compresslevel=6) as bundle:
        for f in paths:
            rel = f.relative_to(ROOT).as_posix()
            assert f.suffix not in {'.npy', '.so', '.zip'}
            payload = f.read_bytes()
            manifest.append(f'{sha256(payload).hexdigest()}  {rel}\n')
            mode = ZIP_STORED if f.suffix in {'.npz', '.png', '.pdf'} else ZIP_DEFLATED
            bundle.writestr(name + '/' + rel, payload, compress_type=mode)
        bundle.writestr(name + '/SHA256SUMS', ''.join(manifest))
    path.with_suffix('.zip.tmp').replace(path)
    digest = sha256(path.read_bytes()).hexdigest()
    path.with_suffix('.zip.sha256').write_text(f'{digest}  {path.name}\n')
    print(name, len(paths), path.stat().st_size, digest, flush=True)


if __name__ == '__main__':
    docs = ['ROUND39.pdf', 'PAPER_NOTE.md', 'README.md', 'ROUND39.html']
    archive('Round39_tables', docs + ['final/*.csv', 'final/*.svg'])
    archive('Round39', docs + [
        '*.md', '*.sh', 'src/*.py', 'src/*.cpp', 'dev/initial/*.py', 'logs/*.log', 'final/*', 'prior/*.csv',
        'PLAN.sha256', 'CORE.sha256', 'GATE.sha256', 'SENSITIVITY.sha256', 'HOLD.sha256',
        'FINAL_DESIGN.sha256', 'raw.sha256', 'out/*/*.json', 'out/*/original_stats.npz', 'out/*/uniform_stats.npz', 'out/*/period_stats.npz',
        'out/*/*_extra.npz', 'out/*/*_gate.npz', 'out/*/challenge*.npz', 'out/*/cert.npz',
        'out/*/noself.npz', 'out/*/fit?.npz', 'out/*/swapfit.npz', 'out/*/env.npz', 'out/*/seen.npz',
        'out/*/hold.npz', 'out/*/duplicates.npz', 'out/*/patch.npz',
    ])
