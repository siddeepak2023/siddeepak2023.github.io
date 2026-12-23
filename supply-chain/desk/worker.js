// Runs the desk's Python in the background, so the page never freezes. See web.py.
const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/';
const [bundle, version] = [new URL(location).searchParams.get('b'), new URL(location).searchParams.get('v')];
const tell = text => postMessage({progress: text});
let py, web;
const sync = load => new Promise(ok => py.FS.syncfs(load, e => { if (e) console.warn('not saved', e); ok(); }));

const ready = (async () => {
  tell('Starting Python in your browser. The first visit downloads about 15 MB.');
  const {loadPyodide} = await import(PYODIDE + 'pyodide.mjs');
  py = await loadPyodide({indexURL: PYODIDE});
  await py.loadPackage(['pandas']);
  tell('Loading the orders and recall notices');
  const r = await fetch(bundle);
  if (!r.ok) throw Error('the data file is missing');
  py.FS.mkdirTree('/desk'); py.FS.mkdirTree('/save/' + version);
  py.unpackArchive(await r.arrayBuffer(), 'zip', {extractDir: '/desk'});
  try { py.FS.mount(py.FS.filesystems.IDBFS, {}, '/save/' + version); await sync(true); } catch (e) { console.warn('choices will not be kept', e); }
  py.runPython(`import os, sys, warnings\nwarnings.filterwarnings("ignore")\nos.chdir("/desk"); sys.path.insert(0, "/desk")`);
  web = py.pyimport('promise_tracker.desk.web');
  web.start('/save/' + version);
})();

let queue = ready;                      // one request at a time, in order
onmessage = ({data: {id, mode, path, body}}) => {
  queue = queue.catch(() => {}).then(async () => {
    try {
      await ready;
      const text = web.call(mode, path, body);
      if (body || path === 'state' || path === 'restart') await sync(false);
      postMessage({id, text});
    } catch (e) { postMessage({id, failed: String(e.message || e).trim().split('\n').pop()}); }
  });
};
