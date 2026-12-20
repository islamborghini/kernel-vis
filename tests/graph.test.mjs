import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { analyzeCuda } from '../web/analysis.js';
import { graphMarkup, stageAtPosition } from '../web/graph.js';

const source = await readFile(new URL('../web/examples/row_softmax.cu', import.meta.url), 'utf-8');
const launch = { block: [256, 1, 1], parameters: { width: 1024 } };
const analysis = analyzeCuda(source, { launch });
const partner = analysis.stages.find(stage => stage.kind === 'shared-read' && stage.expression === 'tile[lane + stride]');
const own = analysis.stages.find(stage => stage.kind === 'shared-read' && stage.expression === 'tile[lane]' && stage.line === partner.line);
const loop = analysis.stages.find(stage => stage.id === partner.loopId);

test('selects the exact memory operand over another operand or its enclosing loop', () => {
    assert.equal(stageAtPosition(analysis.stages, partner.line, partner.column + 2, own.id), partner);
    assert.equal(stageAtPosition(analysis.stages, own.line, own.column + 2, partner.id), own);
    assert.equal(stageAtPosition(analysis.stages, loop.line, 1, partner.id), loop);
    assert.equal(stageAtPosition(analysis.stages, loop.line + 1, 1, partner.id), undefined);
});

test('keeps both reduction operands inside their loop with no dependency arrow between them', () => {
    const markup = graphMarkup(analysis, { selectedId: partner.id, launch });
    assert.match(markup, /256 parallel threads \/ block/);
    assert.match(markup, /Read partner maximum/);
    assert.match(markup, /tile\[lane \+ stride\]/);
    assert.match(markup, /Reduce partial maxima loop body/);
    assert.match(markup, new RegExp(`data-stage="${own.id}"[\\s\\S]+?<span class="kg-pair-arrow"><\\/span><button[^>]*data-stage="${partner.id}"`));
});

test('renders an accessible per-pass thread chart and keeps the block barrier context', () => {
    const markup = graphMarkup(analysis, { selectedId: loop.id, launch });
    assert.match(markup, /8 passes \/ thread/);
    assert.match(markup, /Combining threads by pass\. Pass 1: 128, Pass 2: 64/);
    assert.match(markup, /entire block still waits at the barrier each round/);
    assert.doesNotMatch(markup, /class="kg-values">stride = 128, 64/);
});
