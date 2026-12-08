#!/usr/bin/env python3
"""Converts a trained Demucs v4 model (HTDemucs) into the three models the Yuby separator examples ship, with the same optimizations:
  htdemucs.mlpackage.zip  Core ML (macOS / iOS, GPU)           examples/separatorexample/demucscoreml.mm
  htdemucs.onnx.zip       ONNX (Windows DirectML, Linux CUDA)  examples/separatorexample/demucsonnx.cpp
  htdemucs.tflite.zip     LiteRT (web, WebGPU)                 examples/webdemucs
Run setup.sh once first. See README.md.
Usage: python3 export_htdemucs.py <model.th> [--out DIR] [--date YYYY-MM-DD] [--formats coreml,onnx,litert] [--verify AUDIO] [--verify-at SECONDS]"""
import argparse, datetime, hashlib, json, os, shutil, subprocess, sys, tempfile, uuid, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = os.path.join(HERE, 'htdemucs_export')
SONG = os.path.normpath(os.path.join(HERE, '..', '..', 'tropical-breeze.mp3'))   # used internally by the LiteRT stage; default verification audio
BIN = 'Scripts' if os.name == 'nt' else 'bin'
PYTHON = {'convert': os.environ.get('HTDEMUCS_PYTHON_CONVERT', os.path.join(HERE, '.venv-convert', BIN, 'python')),
          'litert': os.environ.get('HTDEMUCS_PYTHON_LITERT', os.path.join(HERE, '.venv-litert', BIN, 'python'))}


def run(env_name, script, *args):
    py = PYTHON[env_name]
    if not os.path.exists(py): sys.exit(f'{py} not found: run setup.sh first')
    env = dict(os.environ, PYTHONWARNINGS='ignore', TQDM_DISABLE='1', TF_CPP_MIN_LOG_LEVEL='3')
    r = subprocess.run([py, os.path.join(STAGES, script), *map(str, args)], env=env)
    if r.returncode: sys.exit(f'{script} failed (exit code {r.returncode})')


def zip_entries(dst, entries, date):
    """Deterministic zip: entries in the given order, fixed timestamps (the export date, 00:00), Unix permissions, deflated files."""
    stamp = (date.year, date.month, date.day, 0, 0, 0)
    with zipfile.ZipFile(dst + '.tmp', 'w') as z:
        for name, path in entries:
            info = zipfile.ZipInfo(name, stamp); info.create_system = 3
            if path is None:
                info.external_attr = (0o40755 << 16) | 0x10; z.writestr(info, b'')
            else:
                info.external_attr = 0o100644 << 16; info.compress_type = zipfile.ZIP_DEFLATED
                with open(path, 'rb') as f, z.open(info, 'w') as out: shutil.copyfileobj(f, out, 1 << 22)
    os.replace(dst + '.tmp', dst)


def stable_manifest(package):
    """coremltools names the package items with random UUIDs: replace them with UUIDs derived from the item paths."""
    p = os.path.join(package, 'Manifest.json'); m = json.load(open(p))
    ids = {old: str(uuid.uuid5(uuid.NAMESPACE_URL, 'htdemucs.mlpackage/' + item['path'])).upper() for old, item in m['itemInfoEntries'].items()}
    m['itemInfoEntries'] = {ids[k]: v for k, v in m['itemInfoEntries'].items()}
    m['rootModelIdentifier'] = ids[m['rootModelIdentifier']]
    open(p, 'w').write(json.dumps(m, indent=4, sort_keys=True))


def tree(root, top):
    """Zip entries of a folder: directories first, then their files, sorted."""
    entries = [(top + '/', None)]
    for d, dirs, files in os.walk(root):
        dirs.sort(); rel = os.path.relpath(d, root).replace(os.sep, '/')
        prefix = top + '/' + ('' if rel == '.' else rel + '/')
        if rel != '.': entries.append((prefix, None))
        entries += [(prefix + f, os.path.join(d, f)) for f in sorted(files) if not f.startswith('.')]
    return entries


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description='Converts a trained HTDemucs (Demucs v4) into the Core ML, ONNX and LiteRT models of the Yuby separator examples.')
    ap.add_argument('checkpoint', help='the trained model as written by Demucs\' tools/export.py (a .th model package)')
    ap.add_argument('--out', default='.', help='folder for the zips (default: current folder)')
    ap.add_argument('--date', default=datetime.date.today().isoformat(), help='date stored in the Core ML model and the zip timestamps (default: today); '
                    'the same checkpoint and date give the same files')
    ap.add_argument('--formats', default='coreml,onnx,litert', help='comma separated subset of coreml, onnx, litert')
    ap.add_argument('--verify', default=SONG, help='audio file (44.1 kHz stereo) for the accuracy check (default: examples/tropical-breeze.mp3)')
    ap.add_argument('--verify-at', type=float, default=60.0, help='start of the 7.8 s verification segment in seconds (default: 60)')
    a = ap.parse_args()
    date = datetime.date.fromisoformat(a.date)
    formats = [f.strip() for f in a.formats.split(',') if f.strip()]
    if not formats or set(formats) - {'coreml', 'onnx', 'litert'}: sys.exit('--formats: choose from coreml, onnx, litert')
    for p in (a.checkpoint, a.verify, SONG):
        if not os.path.isfile(p): sys.exit(f'{p} not found')
    os.makedirs(a.out, exist_ok=True)
    work = tempfile.mkdtemp(prefix='htdemucs_export_')
    try:
        made = []
        if 'onnx' in formats:
            print('== ONNX', flush=True)
            run('convert', 'stage_onnx.py', a.checkpoint, f'{work}/htdemucs.onnx', a.verify, a.verify_at)
            zip_entries(os.path.join(a.out, 'htdemucs.onnx.zip'), [('htdemucs.onnx', f'{work}/htdemucs.onnx')], date)
            made.append(('htdemucs.onnx.zip', [('htdemucs.onnx', f'{work}/htdemucs.onnx')]))
        if 'coreml' in formats:
            print('== Core ML', flush=True)
            run('convert', 'stage_coreml.py', a.checkpoint, f'{work}/htdemucs.mlpackage', date.isoformat(), a.verify, a.verify_at)
            stable_manifest(f'{work}/htdemucs.mlpackage')
            entries = tree(f'{work}/htdemucs.mlpackage', 'htdemucs.mlpackage')
            zip_entries(os.path.join(a.out, 'htdemucs.mlpackage.zip'), entries, date)
            made.append(('htdemucs.mlpackage.zip', [(n, p) for n, p in entries if p]))
        if 'litert' in formats:
            print('== LiteRT', flush=True)
            run('litert', 'stage_litert.py', a.checkpoint, f'{work}/htdemucs.tflite', SONG, a.verify, a.verify_at)
            zip_entries(os.path.join(a.out, 'htdemucs.tflite.zip'), [('htdemucs.tflite', f'{work}/htdemucs.tflite')], date)
            made.append(('htdemucs.tflite.zip', [('htdemucs.tflite', f'{work}/htdemucs.tflite')]))
        print('\n== written to', os.path.abspath(a.out))
        for z, files in made:
            print(z)
            for n, p in files: print(f'  {md5(p)}  {n}')
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    main()
