// Optional maintainer fixture generator; NOT part of the .NET application's runtime.
import fs from 'node:fs/promises';
import path from 'node:path';
import { createHash } from 'node:crypto';
import * as ort from 'onnxruntime-node';

const root = process.env.JEVERATION_CACHE ??
  path.join(process.env.LOCALAPPDATA, 'Jeveration', '687b4fe9993ade3525b54056708406152333bd27');
const output = process.argv[2];
if (!output) throw new Error('Supply an external fixture-output directory.');
await fs.mkdir(output, { recursive: true });
const url = 'https://huggingface.co/spaces/linoyts/Jeveration-WebGPU/raw/58726ce39396d4ea1f3d516c62319e6c441cb7e3/jeveration.js';
const response = await fetch(url);
if (!response.ok) throw new Error(`Reference download failed: ${response.status}`);
const source = await response.text();
if (createHash('sha256').update(source).digest('hex') !== '6bf99229bd5da9794b490a2e5f78fe111a8c67ad0942b47bc8039f978295a01d')
  throw new Error('Reference source integrity mismatch.');
const patched = source.replace('https://cdn.jsdelivr.net/npm/@huggingface/tokenizers@0.2.0/+esm',
  import.meta.resolve('@huggingface/tokenizers'));
const { JeverationPipeline } = await import('data:text/javascript;base64,' + Buffer.from(patched).toString('base64'));
const files = {
  path: f => path.join(root, f),
  json: async f => JSON.parse(await fs.readFile(path.join(root, f), 'utf8')),
  bytes: async f => new Uint8Array(await fs.readFile(path.join(root, f)))
};
const p = await JeverationPipeline.load(files, { ort });
const prompt = 'A red fox in a snowy forest.';
const cache = await p.seedCache(42);
const logits = await p.logits(p.promptIds(prompt), cache.state, cache.t);
const codes = JeverationPipeline.sampleCodes(logits, cache.noise);
const rgb = await p.decode(codes, prompt);
await fs.writeFile(path.join(output, 'reference-codes.json'), JSON.stringify(Array.from(codes, Number)));
await fs.writeFile(path.join(output, 'reference-state.bin'), Buffer.from(cache.state.buffer));
await fs.writeFile(path.join(output, 'reference-gumbel.bin'), Buffer.from(cache.noise.buffer));
await fs.writeFile(path.join(output, 'reference-rgb.bin'), rgb);
console.log('Reference fixtures written (CPU, seed 42).');
