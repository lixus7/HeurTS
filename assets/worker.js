// Runs the Python programs away from the main thread. All files arrive as bytes from the page.
let py, run;
// Pyodide asks for a module worker. It loads the same way in a classic one, which a page opened from disk needs.
self.importScripts = () => { throw new Error('not used'); };
const say = (type, more = {}, move = []) => postMessage({type, ...more}, move);
async function start({files, lock, runner, scipy, combine, sources, blind}) {
  const link = (b, t) => URL.createObjectURL(new Blob([b], {type: t}));
  const asm = await import(link(files.asm, 'text/javascript'));
  const {loadPyodide} = await import(link(files.core, 'text/javascript'));
  const local = {'pyodide.asm.wasm': [files.wasm, 'application/wasm'], 'python_stdlib.zip': [files.std, 'application/zip'], [lock.packages.numpy.file_name]: [files.numpy, 'application/zip']};
  self.fetch = async u => {
    const f = local[String(u.url || u).split('/').pop()];
    if (!f) throw new Error('This page does not fetch ' + u);
    return new Response(f[0], {headers: {'Content-Type': f[1]}});
  };
  const base = 'https://localhost/';
  py = await loadPyodide({indexURL: base, packageBaseUrl: base, lockFileContents: lock, createPyodideModule: asm.default, env: {HOME: '/home/web'}});
  say('stage', {text: 'Loading numpy'});
  await py.loadPackage('numpy', {messageCallback() {}});
  for (const [k, v] of Object.entries({RUNNER: runner, SCIPY: scipy, COMBINE: combine})) py.globals.set(k, v);
  py.globals.set('SOURCES', py.toPy(sources)); py.globals.set('BLIND', py.toPy(blind));
  py.runPython(`
import types, numpy as np
def make(name, text):
    m = types.ModuleType(name); exec(compile(text, name + '.py', 'exec'), m.__dict__); return m
make('small_scipy', SCIPY).register()
R = make('runner', RUNNER); C = make('combine', COMBINE)
P = [R.load(s, n) for n, s in SOURCES]; B = [R.load(s, n) for n, s in BLIND]
def go(y, H, m, freq):
    y = np.asarray(y.to_py(), float)
    a, bad = R.run(P, y, H, m, freq); b, worse = R.run(B, y, H, m, freq)
    level, g, p = R.distant(C, y, H, m, freq)
    return np.concatenate([R.brief(a).ravel(), b[:, [0, 4, 8]].mean(0).ravel(), level]), bad + worse, g, p
`);
  run = py.globals.get('go');
}
onmessage = async ({data: d}) => {
  try {
    if (d.type === 'start') { await start(d); say('ready'); return; }
    const t = performance.now(), r = run(d.y, d.H, d.m, d.freq), a = r.get(0), b = a.getBuffer('f64'), q = b.data.slice(), bad = r.get(1), g = r.get(2), p = r.get(3), ms = performance.now() - t;
    b.release(); a.destroy(); r.destroy();
    say('result', {id: d.id, q, bad, g, p, ms}, [q.buffer]);
  } catch (e) { say('error', {id: d.id, text: String(e.message || e)}); }
};
