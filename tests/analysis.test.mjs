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
  assert.deepEqual(padded.stages.map(stage => stage.kind), ['loop', 'global-read', 'shared-write', 'barrier', 'loop', 'shared-read', 'global-write']);
  assert.deepEqual(padded.stages.filter(stage => stage.kind === 'loop').map(stage => stage.loopInfo.values), [[0, 8, 16, 24], [0, 8, 16, 24]]);
  assert.equal(gather.title, 'Read a column of tile');
  assert.deepEqual([padded.sharedBytes, unpadded.sharedBytes], [4224, 4096]);
  assert.deepEqual([gather.banks.conflict, gather.banks.usedBanks], [1, 32]);
  assert.deepEqual([conflicted.banks.conflict, conflicted.banks.usedBanks], [32, 1]);
  assert.equal(gather.line, source.split('\n').findIndex(line => line.includes('tile[threadIdx.x]')) + 1);
  assert.deepEqual(gather.dependencies, padded.stages.slice(2, 4).map(stage => stage.id));
  assert.equal(gather.loopId, padded.stages[4].id);
  assert.match(unpadded.warnings.join('\n'), /potential 32-way/);
});

test('configured launch parameters resolve the naive transpose lane stride', () => {
  const source = example('transpose_naive');
  const configured = analyzeCuda(source, { launch });
  const anonymous = analyzeCuda(source, { launch: { block: [32, 8] } });
  assert.deepEqual(configured.stages.slice(1).map(stage => stage.stride), [1, 2048]);
  assert.deepEqual(anonymous.stages.slice(1).map(stage => stage.stride), [1, null]);
  assert.equal(configured.preferredStageId, configured.stages[2].id);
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
  assert.equal(result.stages[0].loopInfo.count, null);
  assert.equal(result.stages[1].kind, 'shared-read');
  assert.equal(result.stages[1].banks, null);
  assert.deepEqual(result.warnings, []);
});

test('softmax explains its distinct operands and shrinking reduction rounds', () => {
  const source = example('row_softmax');
  const result = analyzeCuda(source, { launch: { block: [256], parameters: { width: 1024 } } });
  assert.equal(result.stages[0].title, 'Initialize peak to −∞');
  const [own, partner] = result.stages.filter(stage => stage.line === 17 && stage.kind === 'shared-read');
  const reduction = result.stages.find(stage => stage.id === partner.loopId);
  assert.deepEqual(result.stages.filter(stage => stage.kind === 'loop').map(stage => stage.title), [
    'Scan for a maximum', 'Reduce partial maxima', 'Sum the exponentials',
    'Reduce partial sums', 'Write normalized values',
  ]);
  assert.deepEqual(result.stages.filter(stage => stage.kind === 'shared-read' && stage.expression === 'tile[0]').map(stage => stage.title), [
    'Read tile[0] into peak', 'Read tile[0] into sum',
  ]);
  assert.deepEqual([own.title, partner.title], ['Read own maximum', 'Read partner maximum']);
  assert.match(partner.summary, /128 entries away.*tile\[128\]/);
  assert.equal(source.split('\n')[16].slice(partner.column - 1, partner.operandEndColumn - 1), 'tile[lane + stride]');
  assert.equal(reduction.loopInfo.count, 8);
  assert.deepEqual(reduction.loopInfo.values, [128, 64, 32, 16, 8, 4, 2, 1]);
  assert.deepEqual(reduction.loopInfo.activeThreads, reduction.loopInfo.values);
  assert.match(reduction.summary, /entire block still waits/);
  const sweeps = result.stages.filter(stage => stage.loopInfo?.variable === 'x').map(stage => stage.loopInfo);
  assert.deepEqual(sweeps.map(loop => loop.count), [4, 4, 4]);
  assert.deepEqual(sweeps[0].values, [0, 256, 512, 768]);
  assert.equal(sweeps[0].valuesLane, 0);
  const different = analyzeCuda(source, { launch: { block: [256], parameters: { width: 1025 } } });
  assert.equal(different.stages.find(stage => stage.loopInfo?.variable === 'x').loopInfo.count, null);
});

test('nested unbraced loops include both conditional branches and preserve ordering', () => {
  const source = `__global__ void nested(float* out, int width) {
    int total = 0;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < i; ++j)
        if (width > 0)
          total += j;
        else
          total += 1;
    while (total < width)
      total += 1;
    do {
      total += 2;
    } while (total < width);
    out[threadIdx.x] = total;
  }`;
  const result = analyzeCuda(source, { launch });
  const [outer, inner, during, after] = result.stages.filter(stage => stage.kind === 'loop');
  assert.deepEqual([outer.line, outer.endLine, inner.line, inner.endLine], [3, 8, 4, 8]);
  assert.equal(outer.loopInfo.count, 3);
  assert.equal(inner.loopInfo.count, null);
  assert.deepEqual(inner.loopPath, [outer.id]);
  assert.equal(inner.loopInfo.stageCount, 2);
  assert.deepEqual(result.stages.filter(stage => stage.loopId === inner.id).map(stage => stage.kind), ['compute', 'compute']);
  assert.deepEqual([during.loopInfo.kind, after.loopInfo.kind, after.endLine], ['while', 'do-while', 13]);
  assert.equal(result.stages.at(-1).loopId, null);
});

test('mutable loop controls and early exits leave the exact trip count unresolved', () => {
  const source = `__global__ void repeat(int width) {
    for (int i = 2; i < 100; i *= i) {}
    for (int i = 0; i < i + 1; ++i) {}
    for (int i = 0; i < 10; ++i) { if (width == i) break; }
    for (int i = 0; i < 10; ++i) { i = width; }
  }`;
  assert.deepEqual(analyzeCuda(source).stages.map(stage => stage.loopInfo.count), [null, null, null, null]);
});

test('partial array edits and division inside exp do not corrupt stage descriptions', () => {
  const source = `__global__ void adjust(float* out) {
    __shared__ float tile[32][32];
    const int i = threadIdx.x;
    out[i] = tile[i];
    out[i] = expf(out[i] / 3);
    out[i] *= expf(2);
  }`;
  const result = analyzeCuda(source, { launch });
  assert.equal(result.stages.find(stage => stage.kind === 'shared-read').banks, null);
  assert.deepEqual(result.stages.filter(stage => stage.kind === 'compute').map(stage => stage.title), ['Evaluate the exponential', 'Evaluate the exponential']);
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
