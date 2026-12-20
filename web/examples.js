const builtIns = [
    {
        id: 'transpose', name: 'Matrix transpose', icon: 'grid',
        launch: { input: [4096, 2048], grid: [128, 64, 1], block: [32, 8, 1], parameters: { width: 4096, height: 2048 }, dtype: 'float32' },
        revisions: [
            ['padded', 'Padded tile', 'transpose_tiled.cu', 'tiled', [39.4, 39.8, 40.1, 40.2, 39.7], 'Pad each shared row by one float.'],
            ['tiled', 'Shared tile', 'transpose_unpadded.cu', 'naive', [57.5, 58.4, 58.9, 59.2, 57.7], 'Stage the transpose in shared memory.'],
            ['naive', 'Naive transpose', 'transpose_naive.cu', '', [110.1, 112.6, 113.9, 112.2, 114.2], 'Direct global-memory transpose.'],
        ],
    },
    {
        id: 'reduction', name: 'Block reduction', icon: 'reduce',
        launch: { input: [1048576], grid: [4096, 1, 1], block: [256, 1, 1], parameters: { n: 1048576 }, dtype: 'float32' },
        revisions: [['reduction-source', 'Shared tree', 'block_reduce.cu', '', null, 'Block-local tree reduction.']],
    },
    {
        id: 'softmax', name: 'Row softmax', icon: 'wave',
        launch: { input: [1024, 1024], grid: [1024, 1, 1], block: [256, 1, 1], parameters: { width: 1024 }, dtype: 'float32' },
        revisions: [['softmax-source', 'Shared reductions', 'row_softmax.cu', '', null, 'Row-wise max, sum, and normalization.']],
    },
];

export async function loadExamples() {
    const groups = {};
    const revisions = [];
    const activeByGroup = {};
    const baseline = {};
    await Promise.all(builtIns.map(async ({ revisions: entries, ...group }) => {
        groups[group.id] = group;
        activeByGroup[group.id] = entries[0][0];
        baseline[group.id] = entries.at(-1)[0];
        return Promise.all(entries.map(async ([id, name, file, parentId, samplesUs, note]) => {
            const response = await fetch(new URL('./examples/' + file, import.meta.url));
            if (!response.ok) throw new Error(`Could not load ${file}`);
            return {
                id, name, file, parentId, note, groupId: group.id, source: await response.text(),
                ...(samplesUs && { report: { samplesUs, correct: true, demo: true, gpu: 'NVIDIA RTX 4090', shape: '4096 × 2048', dtype: 'float32' } }),
            };
        }));
    })).then(groupsOfRevisions => revisions.push(...groupsOfRevisions.flat()));
    return { groups, revisions, activeByGroup, baseline, activeGroup: 'transpose', drafts: {} };
}
