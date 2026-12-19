export const maxSourceLength = 500_000;
const text = value => typeof value === 'string' && value.trim() !== '';
const samples = value => Array.isArray(value) && value.every(sample => Number.isFinite(sample) && sample > 0);

export function validReport(report) {
    return report?.version === 1 &&
        ['id', 'name', 'source', 'createdAt', 'gpu', 'shape', 'dtype'].every(key => text(report[key])) &&
        report.source.length <= maxSourceLength &&
        Number.isFinite(Date.parse(report.createdAt)) &&
        typeof report.correct === 'boolean' &&
        samples(report.samplesUs) && Boolean(report.samplesUs.length) === report.correct &&
        (report.baselineUs === undefined || (samples(report.baselineUs) && report.baselineUs.length > 0)) &&
        (report.baselineName === undefined || (Array.isArray(report.baselineUs) && text(report.baselineName))) &&
        (report.parentId === undefined || text(report.parentId)) &&
        (report.note === undefined || typeof report.note === 'string');
}

export function median(samplesUs) {
    const sorted = [...samplesUs].sort((a, b) => a - b);
    const middle = Math.floor(sorted.length / 2);
    return sorted.length % 2 ? sorted[middle] : sorted[middle - 1] / 2 + sorted[middle] / 2;
}

export function runtimeStats(report) {
    if (!report?.correct) return null;
    const time = median(report.samplesUs);
    return { time, mad: median(report.samplesUs.map(sample => Math.abs(sample - time))) };
}

export function comparable(revision, baseline) {
    return Boolean(revision?.report?.correct && baseline?.report?.correct && revision.groupId === baseline.groupId &&
        ['gpu', 'shape', 'dtype', 'demo'].every(key => revision.report[key] === baseline.report[key]));
}

export function comparisonBaselines(revision, baseline) {
    if (!revision.report?.correct) return [];
    const comparisons = [];
    if (revision.report.baselineUs) {
        comparisons.push({
            kind: 'paired', time: median(revision.report.baselineUs),
            name: revision.report.baselineName || 'the paired baseline',
        });
    }
    if (revision.id !== baseline?.id && comparable(revision, baseline)) {
        comparisons.push({ kind: 'pinned', time: median(baseline.report.samplesUs), name: baseline.name });
    }
    return comparisons;
}

export function diffLines(before, after) {
    const oldLines = before.replace(/\r\n?/g, '\n').split('\n');
    const newLines = after.replace(/\r\n?/g, '\n').split('\n');
    const rows = [];
    const add = (kind, oldIndex, newIndex) => {
        rows.push({ kind, oldLine: oldIndex === null ? '' : oldIndex + 1, newLine: newIndex === null ? '' : newIndex + 1,
            text: oldIndex === null ? newLines[newIndex] : oldLines[oldIndex] });
    };
    let i = 0;
    let j = 0;
    while (i < oldLines.length && j < newLines.length && oldLines[i] === newLines[j]) add('', i++, j++);
    let oldEnd = oldLines.length;
    let newEnd = newLines.length;
    while (oldEnd > i && newEnd > j && oldLines[oldEnd - 1] === newLines[newEnd - 1]) {
        oldEnd--;
        newEnd--;
    }
    const width = newEnd - j + 1;
    // shortcut: show large changed ranges whole, use a bounded diff algorithm if large-file navigation is needed.
    const cells = (oldEnd - i + 1) * width;
    if (cells <= 350_000) {
        const lengths = new Uint32Array(cells);
        const oldStart = i;
        const newStart = j;
        const index = (oldIndex, newIndex) => (oldIndex - oldStart) * width + newIndex - newStart;
        for (let x = oldEnd - 1; x >= i; x--) {
            for (let y = newEnd - 1; y >= j; y--) {
                lengths[index(x, y)] = oldLines[x] === newLines[y] ? 1 + lengths[index(x + 1, y + 1)] :
                    Math.max(lengths[index(x + 1, y)], lengths[index(x, y + 1)]);
            }
        }
        while (i < oldEnd && j < newEnd) {
            if (oldLines[i] === newLines[j]) add('', i++, j++);
            else if (lengths[index(i + 1, j)] >= lengths[index(i, j + 1)]) add('remove', i++, null);
            else add('add', null, j++);
        }
    }
    while (i < oldEnd) add('remove', i++, null);
    while (j < newEnd) add('add', null, j++);
    while (i < oldLines.length) add('', i++, j++);
    return rows;
}
