import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { analyzeCuda } from '../web/analysis.js';

const launch = { block: [32, 8, 1], parameters: { width: 4096, height: 2048 } };
const example = name => readFileSync(new URL(`../web/examples/${name}.cu`, import.meta.url), 'utf8');

test('removing a padding column recomputes footprint and bank conflicts from source', () => {
  const source = example('transpose_tiled');
  const padded = analyzeCuda(source, { launch });
  const unpadded = analyzeCuda(source.replace('TILE_DIM + 1', 'TILE_DIM'), { launch });
  const gather = padded.stages.find(stage => stage.id === padded.preferredStageId);
  const conflicted = unpadded.stages.find(stage => stage.id === unpadded.preferredStageId);
  assert.deepEqual(padded.stages.map(stage => stage.kind), ['global-read', 'shared-write', 'barrier', 'shared-read', 'global-write']);
  assert.deepEqual([padded.sharedBytes, unpadded.sharedBytes], [4224, 4096]);
  assert.deepEqual([gather.banks.conflict, gather.banks.usedBanks], [1, 32]);
  assert.deepEqual([conflicted.banks.conflict, conflicted.banks.usedBanks], [32, 1]);
  assert.equal(gather.line, source.split('\n').findIndex(line => line.includes('tile[threadIdx.x]')) + 1);
  assert.deepEqual(gather.dependencies, padded.stages.slice(1, 3).map(stage => stage.id));
  assert.match(unpadded.warnings.join('\n'), /potential 32-way/);
});

test('configured launch parameters resolve the naive transpose lane stride', () => {
  const source = example('transpose_naive');
  const configured = analyzeCuda(source, { launch });
  const anonymous = analyzeCuda(source, { launch: { block: [32, 8] } });
  assert.deepEqual(configured.stages.map(stage => stage.stride), [1, 2048]);
  assert.deepEqual(anonymous.stages.map(stage => stage.stride), [1, null]);
  assert.equal(configured.preferredStageId, configured.stages[1].id);
});

test('elementwise arithmetic has a compute stage between its reads and write', () => {
  const source = `__global__ void blend(float* out, const float* x, const float* y, float alpha) {
    const int lane = threadIdx.x;
    out[lane] = x[lane + 2] + y[lane] * alpha;
    out[lane + 32] = x[lane + 2];
  }`;
  const result = analyzeCuda(source, { launch });
  assert.deepEqual(result.stages.map(stage => stage.kind), ['global-read', 'global-read', 'compute', 'global-write', 'global-read', 'global-write']);
  assert.deepEqual(result.stages[2].dependencies, result.stages.slice(0, 2).map(stage => stage.id));
  assert.deepEqual(result.stages[3].dependencies, [result.stages[2].id]);
});

test('bank reads account for broadcasts and use the supplied block dimensions', () => {
  const source = `__global__ void sample(float* out) {
    __shared__ float tile[32][32];
    out[threadIdx.x] = tile[threadIdx.y][0];
  }`;
  const broadcast = analyzeCuda(source, { launch: { block: [32, 1] } }).stages[0].banks;
  const conflict = analyzeCuda(source, { launch: { block: [8, 4] } }).stages[0].banks;
  assert.deepEqual([broadcast.conflict, broadcast.broadcast, broadcast.usedBanks], [1, true, 1]);
  assert.deepEqual([conflict.conflict, conflict.broadcast, conflict.usedBanks], [4, true, 1]);
  assert.equal(analyzeCuda(source).stages[0].banks, null);
});

test('unknown indexing and unsupported preprocessing leave the bank model unavailable', () => {
  const source = `__global__ void gather(const int* index, float* out) {
    // __syncthreads();
    __shared__ float tile[32];
    out[threadIdx.x] = tile[index[threadIdx.x]];
  }`;
  const dynamic = analyzeCuda(source, { launch });
  assert.equal(dynamic.stages.find(stage => stage.kind === 'shared-read').banks, null);
  assert.ok(dynamic.stages.every(stage => stage.kind !== 'barrier'));
  const preprocessed = analyzeCuda('#if A\n' + example('transpose_tiled') + '\n#endif', { launch });
  assert.equal(preprocessed.sharedBytes, null);
  assert.ok(preprocessed.stages.every(stage => !stage.banks));
});

test('loop updates invalidate outer induction variables after the modeled first pass', () => {
  const source = `__global__ void finish(float* out) {
    __shared__ float tile[32][32];
    int i = threadIdx.x;
    for (; i < 31; ++i) { }
    out[threadIdx.x] = tile[i][0];
  }`;
  const result = analyzeCuda(source, { launch: { block: [32] } });
  assert.equal(result.stages[0].kind, 'shared-read');
  assert.equal(result.stages[0].banks, null);
  assert.deepEqual(result.warnings, []);
});

test('unfinished and large source yields an empty graph', () => {
  assert.equal(analyzeCuda('__global__ void missing() {'.repeat(5000)).kernel, null);
  const oversized = analyzeCuda(' '.repeat(250_001));
  assert.deepEqual(oversized.stages, []);
  assert.match(oversized.warnings[0], /character limit/);
});

test('large graphs are capped and labeled as partial', () => {
  const statement = `out[threadIdx.x] = ${'input[threadIdx.x] + '.repeat(500)}1;`;
  const clipped = analyzeCuda(`__global__ void sum(float* out, float* input) { ${statement} }`, { launch });
  assert.equal(clipped.stages.length, 256);
  assert.match(clipped.warnings[0], /first 256/);
});
