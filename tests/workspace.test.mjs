import assert from 'node:assert/strict';
import { test } from 'node:test';
import { comparable, comparisonBaselines, diffLines, median, runtimeStats, validReport } from '../web/workspace.js';

const report = {
    version: 1, id: 'first', name: 'Tiled transpose', source: 'kernel\r\n',
    createdAt: '2026-01-01T12:00:00Z', gpu: 'Example GPU', shape: '4096 × 2048',
    dtype: 'float32', correct: true, samplesUs: [44, 19, 23, 22],
};

test('accepts successful and failed benchmark reports with the corresponding samples', () => {
    assert.equal(validReport(report), true);
    assert.equal(validReport({ ...report, correct: false, samplesUs: [] }), true);
    assert.equal(validReport({ ...report, baselineUs: [25], baselineName: 'Reference' }), true);
    for (const change of [
        { source: '' }, { gpu: '' }, { createdAt: 'invalid' }, { version: 2 },
        { samplesUs: [] }, { correct: false }, { samplesUs: [Infinity] },
        { samplesUs: [0] }, { samplesUs: ['22'] }, { baselineUs: [] }, { baselineName: 'Reference' },
    ]) assert.equal(Boolean(validReport({ ...report, ...change })), false);
});

test('calculates median and median absolute deviation without modifying the report', () => {
    assert.deepEqual(runtimeStats(report), { time: 22.5, mad: 2 });
    assert.equal(median([3, 1, 2]), 2);
    assert.equal(runtimeStats({ ...report, correct: false, samplesUs: [] }), null);
    assert.deepEqual(report.samplesUs, [44, 19, 23, 22]);
});

test('blocks comparisons across workloads, hardware, inputs, result origins and correctness', () => {
    const first = { groupId: 'transpose', report };
    assert.equal(comparable(first, { ...first }), true);
    assert.equal(comparable(first, { ...first, groupId: 'softmax' }), false);
    for (const change of [
        { gpu: 'Other GPU' }, { shape: '1024 × 1024' }, { dtype: 'float16' }, { correct: false }, { demo: true },
    ]) assert.equal(comparable(first, { ...first, report: { ...report, ...change } }), false);
});

test('retains line numbers while showing separate changed ranges and newline styles', () => {
    const rows = diffLines('alpha\r\nbeta\r\ncommon\r\nomega', 'alpha\nnew beta\ncommon\nnew omega\n');
    assert.deepEqual(rows.map(row => [row.kind, row.oldLine, row.newLine, row.text]), [
        ['', 1, 1, 'alpha'], ['remove', 2, '', 'beta'], ['add', '', 2, 'new beta'], ['', 3, 3, 'common'],
        ['remove', 4, '', 'omega'], ['add', '', 4, 'new omega'], ['add', '', 5, ''],
    ]);
});

test('produces a bounded diff for fully changed large files', () => {
    const before = Array.from({ length: 600 }, (_, index) => 'old ' + index).join('\n');
    const after = Array.from({ length: 600 }, (_, index) => 'new ' + index).join('\n');
    const rows = diffLines(before, after);
    assert.equal(rows.length, 1200);
    assert.deepEqual(rows[599], { kind: 'remove', oldLine: 600, newLine: '', text: 'old 599' });
    assert.deepEqual(rows[600], { kind: 'add', oldLine: '', newLine: 1, text: 'new 0' });
});


test('keeps measured paired and pinned baselines distinct, including an auto-pinned report', () => {
    const paired = { id: 'candidate', groupId: 'transpose', report: {
        ...report, baselineUs: [38, 40, 39], baselineName: 'Reference',
    } };
    const pinned = { id: 'earlier', groupId: 'transpose', name: 'Previous run', report: { ...report, samplesUs: [28, 30, 32] } };
    const reference = { kind: 'paired', time: 39, name: 'Reference' };
    assert.deepEqual(comparisonBaselines(paired, paired), [reference]);
    assert.deepEqual(comparisonBaselines(paired, pinned), [reference, { kind: 'pinned', time: 30, name: 'Previous run' }]);
    assert.deepEqual(comparisonBaselines(paired, { ...pinned, report: { ...pinned.report, demo: true } }), [reference]);
});
