const categories = {
  'global-read': { lane: 0, mark: 'load', tone: 'global' },
  'global-write': { lane: 0, mark: 'store', tone: 'global' },
  'shared-read': { lane: 1, mark: 'tile', tone: 'shared' },
  'shared-write': { lane: 1, mark: 'tile', tone: 'shared' },
  barrier: { lane: 2, mark: 'sync', tone: 'sync' },
  compute: { lane: 2, mark: 'compute', tone: 'compute' },
};

const icons = {
  load: '<path d="M8 2v7m-3-3 3 3 3-3M3 10v3h10v-3"/>',
  store: '<path d="M8 10V3m-3 3 3-3 3 3m-8 4v3h10v-3"/>',
  tile: '<rect x="3" y="3" width="10" height="10" rx="1"/><path d="M3 8h10M8 3v10"/>',
  sync: '<path d="M3 6h9m-2-2 2 2-2 2m3 2H4m2-2-2 2 2 2"/>',
  compute: '<path d="m9 2-5 7h4l-1 5 5-7H8l1-5Z"/>',
  empty: '<rect x="2" y="2" width="5" height="4" rx="1"/><rect x="9" y="10" width="5" height="4" rx="1"/><path d="M4.5 6v6H9"/>',
};

function icon(name) {
  return `<svg viewBox="0 0 16 16" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[name]}</svg>`;
}

function escapeHTML(text) {
  const entities = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
  return String(text).replace(/[&<>"']/g, character => entities[character]);
}

function lines(stage) {
  return stage.line === stage.endLine ? `L${stage.line}` : `L${stage.line}–${stage.endLine}`;
}

function hasHotspot(stage) {
  return stage.banks?.conflict > 1 || stage.banks?.aliasedWrite || Math.abs(stage.stride) > 1 || (stage.kind === 'barrier' && !stage.warp && stage.conditional);
}

function flowMarkup(stages, selected) {
  const nodes = [];
  const wires = [];
  for (const [index, stage] of stages.entries()) {
    const category = categories[stage.kind];
    const hotspot = hasHotspot(stage);
    const active = stage === selected;
    const upstream = selected.dependencies.includes(stage.id);
    const downstream = stage.dependencies.includes(selected.id);
    nodes.push(`<button type="button" class="kg-node kg-tone-${category.tone}${hotspot ? ' kg-hotspot' : ''}${upstream || downstream ? ' kg-related' : ''}" style="--lane:${category.lane};--row:${index}" data-stage="${stage.id}" aria-pressed="${active}" aria-label="${escapeHTML(stage.title)}, ${lines(stage)}${hotspot ? ', potential hotspot' : ''}" title="${escapeHTML(stage.expression)}">
      <span class="kg-node-icon">${icon(category.mark)}</span><span class="kg-node-label">${escapeHTML(stage.title)}</span><span class="kg-node-line" aria-hidden="true">L${stage.line}</span>
    </button>`);
    if (index === 0) continue;
    const previous = stages[index - 1];
    const sourceLane = categories[previous.kind].lane;
    const targetLane = category.lane;
    const direct = stage.dependencies.includes(previous.id);
    const highlighted = direct && (active || previous === selected);
    wires.push(`<span class="kg-wire${highlighted ? ' kg-wire-active' : ''}" style="--row:${index};--source-lane:${sourceLane};--target-lane:${targetLane};--min-lane:${Math.min(sourceLane, targetLane)};--lane-distance:${Math.abs(targetLane - sourceLane)}"><i></i><b></b><i></i></span>`);
  }
  return `<div class="kg-canvas" role="group" aria-label="CUDA operations in source order">
    <div class="kg-lanes"><span>Global memory</span><span>Shared memory</span><span>Compute / sync</span></div>
    <div class="kg-flow" style="--rows:${stages.length}"><div class="kg-grid" aria-hidden="true"></div><div class="kg-wires" aria-hidden="true">${wires.join('')}</div>${nodes.join('')}</div>
  </div>`;
}

function bankChart(banks) {
  const description = `${banks.usedBanks} of 32 banks relative to the array base, ${banks.lanes} lanes, at most ${banks.conflict} distinct ${banks.conflict === 1 ? 'word' : 'words'} per bank.`;
  const blocks = banks.distinctByBank.map((words, bank) => {
    const lanes = banks.lanesByBank[bank].length;
    const scale = words ? 7 + 21 * Math.log2(words) / 5 : 0;
    const left = bank * 15 + 2;
    return `<g><title>Bank ${bank} · ${words} distinct ${words === 1 ? 'word' : 'words'} · ${lanes} ${lanes === 1 ? 'lane' : 'lanes'}</title><rect class="kg-bank-track" x="${left}" y="1" width="11" height="28" rx="2"/>${words ? `<rect class="${words > 1 ? 'kg-bank-conflict' : 'kg-bank-used'}" x="${left}" y="${29 - scale}" width="11" height="${scale}" rx="2"/>` : ''}</g>`;
  }).join('');
  return `<div class="kg-bank-chart">
    <svg viewBox="0 0 480 30" preserveAspectRatio="none" role="img" aria-label="${description}">${blocks}</svg>
    <div class="kg-bank-axis" aria-hidden="true"><span>0</span><span>8</span><span>16</span><span>24</span><span>31</span></div>
  </div>`;
}

function stagePattern(stage) {
  if (stage.banks) {
    const banks = stage.banks;
    const status = banks.aliasedWrite ? 'Potential write alias' : banks.conflict > 1 ? `Potential ${banks.conflict}-way conflict` : banks.broadcast ? 'Broadcast in modeled warp' : 'Conflict-free in modeled warp';
    const shape = stage.shape.join(' × ');
    const footprint = stage.footprint?.toLocaleString('en-US');
    return `<div class="kg-pattern-top"><span>${shape}${footprint ? ` · ${footprint} B` : ''}</span><span class="kg-${hasHotspot(stage) ? 'warn' : 'okay'}">${status}</span></div>${bankChart(banks)}`;
  }
  if (stage.kind.startsWith('shared')) return '<p class="kg-pattern-note">Bank pattern unavailable for this block size or shared address expression.</p>';
  if (stage.kind.startsWith('global')) {
    const stride = stage.stride;
    const description = stride === null ? 'Lane stride unresolved for this address expression.' : stride === 0 ? 'Modeled lanes address the same element.' : `Lane stride ${stride > 0 ? '+' : ''}${stride} ${Math.abs(stride) === 1 ? 'element' : 'elements'}.`;
    return `<p class="kg-pattern-note${hasHotspot(stage) ? ' kg-warn' : ''}">${description}</p>`;
  }
  if (stage.kind === 'barrier') {
    const description = hasHotspot(stage) ? 'Check that the condition is uniform across the block.' : stage.warp ? 'Synchronizes participating lanes in the warp.' : 'Synchronizes the block and orders its earlier memory accesses.';
    return `<p class="kg-pattern-note${hasHotspot(stage) ? ' kg-warn' : ''}">${description}</p>`;
  }
  return '<p class="kg-pattern-note">Arithmetic or warp operations recognized in this statement.</p>';
}

function detailMarkup(stage, stages) {
  const category = categories[stage.kind];
  const upstream = stage.dependencies.map(id => stages.find(node => node.id === id)).filter(Boolean);
  const context = stage.banks ? ['Warp 0', stage.loop && 'first loop pass', stage.conditional && 'all lanes assumed active'].filter(Boolean).join(' · ') : '';
  const dependencies = upstream.length ? `Possible stage inputs\n${upstream.map(node => `${node.title} (${lines(node)})`).join('\n')}` : '';
  const inputLines = [...new Set(upstream.map(node => `L${node.line}`))];
  return `<div class="kg-detail kg-tone-${category.tone}" role="region" aria-label="${escapeHTML(stage.title)} details">
    <div class="kg-detail-heading"><span>${icon(category.mark)}<strong>${escapeHTML(stage.title)}</strong><span class="kg-source-line">${lines(stage)}</span></span>${stage.banks ? '<a href="https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#shared-memory-and-memory-banks" target="_blank" rel="noreferrer" title="NVIDIA shared memory bank model">32-bank model ↗</a>' : ''}</div>
    <div class="kg-expression" title="${escapeHTML(stage.expression)}"><code>${escapeHTML(stage.expression)}</code></div>
    ${stagePattern(stage)}
    ${context || dependencies ? `<div class="kg-detail-foot"><span>${context}</span>${dependencies ? `<span class="kg-input-lines" title="${escapeHTML(dependencies)}">From ${inputLines.slice(0, 3).join(' · ')}${inputLines.length > 3 ? ` +${inputLines.length - 3}` : ''}</span>` : ''}</div>` : ''}
  </div>`;
}

export function renderGraph(container, analysis, { selectedId, onSelect } = {}) {
  const { stages, warnings } = analysis;
  const selected = stages.find(stage => stage.id === selectedId) ?? stages.find(stage => stage.id === analysis.preferredStageId) ?? stages[0];
  const activeStage = container.ownerDocument.activeElement?.dataset?.stage;
  const scrollTop = container.querySelector('.kg-canvas')?.scrollTop;
  if (!selected) {
    const heading = analysis.kernel ? 'No supported operations found' : warnings.length ? 'Analysis unavailable' : 'Waiting for a CUDA kernel';
    const description = warnings[0] ?? (analysis.kernel ? 'Indexed pointer and shared-memory accesses, barriers and common arithmetic appear here.' : 'Add a complete __global__ kernel definition to see its source flow.');
    container.innerHTML = `<div class="kg-empty">${icon('empty')}<strong>${heading}</strong><p>${escapeHTML(description)}</p></div>`;
    return;
  }
  const unshownWarnings = warnings.filter(warning => !warning.startsWith('L'));
  const flowNote = unshownWarnings.length ? `<p class="kg-flow-note">${escapeHTML(unshownWarnings.join(' '))}</p>` : '';
  container.innerHTML = `<div class="kg-workspace">${flowMarkup(stages, selected)}${flowNote}${detailMarkup(selected, stages)}</div>`;
  const canvas = container.querySelector('.kg-canvas');
  const selectedNode = container.querySelector('[aria-pressed="true"]');
  if (scrollTop) canvas.scrollTop = scrollTop;
  const nodeTop = selectedNode.offsetTop + selectedNode.parentElement.offsetTop;
  if (nodeTop + selectedNode.offsetHeight > canvas.scrollTop + canvas.clientHeight || nodeTop < canvas.scrollTop + 21) canvas.scrollTop = Math.max(0, nodeTop - 62);
  for (const [index, node] of canvas.querySelectorAll('[data-stage]').entries()) {
    node.addEventListener('click', () => onSelect?.(stages[index]));
    if (node.dataset.stage === activeStage) node.focus({ preventScroll: true });
  }
}
