// Serves the Yuby folder on localhost with the cross-origin isolation headers SharedArrayBuffer needs.
// Usage: node examples/webdemucs/serve.js [port]   then open http://localhost:8080/examples/webdemucs/
const { createServer } = require('node:http');
const { createReadStream, statSync } = require('node:fs');
const { join, normalize, extname, sep } = require('node:path');

const root = normalize(join(__dirname, '..', '..')), port = Number(process.argv[2] ?? 8080);
const types = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8', '.json': 'application/json', '.wasm': 'application/wasm', '.gz': 'application/gzip', '.mp3': 'audio/mpeg', '.zip': 'application/zip' };

createServer((request, response) => {
    let file = normalize(join(root, decodeURIComponent(new URL(request.url ?? '/', 'http://localhost').pathname)));
    if ((file !== root) && !file.startsWith(root + sep)) { response.writeHead(403); response.end(); return; }
    let stat;
    try {
        stat = statSync(file);
        if (stat.isDirectory()) stat = statSync(file = join(file, 'index.html'));
    } catch { response.writeHead(404); response.end('Not found'); return; }
    response.writeHead(200, {
        'Content-Type': types[extname(file)] ?? 'application/octet-stream',
        'Content-Length': stat.size,
        'Cross-Origin-Opener-Policy': 'same-origin',
        'Cross-Origin-Embedder-Policy': 'require-corp',
        'Cross-Origin-Resource-Policy': 'same-origin',
        'Cache-Control': 'no-cache'
    });
    createReadStream(file).pipe(response);
}).listen(port, '127.0.0.1', () => console.log(`Serving ${root}\nOpen http://localhost:${port}/examples/webdemucs/`));
