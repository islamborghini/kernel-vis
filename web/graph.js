const categories = {
  'global-read': { mark: 'load', tone: 'global', label: 'Global load' },
  'global-write': { mark: 'store', tone: 'global', label: 'Global store' },
  'shared-read': { mark: 'tile', tone: 'shared', label: 'Shared read' },
  'shared-write': { mark: 'tile', tone: 'shared', label: 'Shared write' },
  barrier: { mark: 'sync', tone: 'sync', label: 'Synchronization' },
  compute: { mark: 'compute', tone: 'compute', label: 'Arithmetic' },
  loop: { mark: 'loop', tone: 'loop', label: 'Loop' },
};

const icons = {
  load: '<path d="M8 2v7m-3-3 3 3 3-3M3 10v3h10v-3"/>',
  store: '<path d="M8 10V3m-3 3 3-3 3 3m-8 4v3h10v-3"/>',
  tile: '<rect x="3" y="3" width="10" height="10" rx="1"/><path d="M3 8h10M8 3v10"/>',
  sync: '<path d="M3 6h9m-2-2 2 2-2 2m3 2H4m2-2-2 2 2 2"/>',
  compute: '<path d="m9 2-5 7h4l-1 5 5-7H8l1-5Z"/>',
  loop: '<path d="M4.5 4.5h6a2 2 0 0 1 2 2v3m-2-2 2 2 2-2m-3 4h-6a2 2 0 0 1-2-2v-3m2 2-2-2-2 2"/>',
  arrow: '<path d="M2 8h11m-4-4 4 4-4 4"/>',
  source: '<path d="M6 4 2 8l4 4m4-8 4 4-4 4"/>',
  alert: '<path d="M6.9 3.3a1.3 1.3 0 0 1 2.2 0l5 8.6a1 1 0 0 1-.8 1.5H2.7a1 1 0 0 1-.8-1.5zm1.1 3v2.6m0 2.1h.01"/>',
  empty: '<rect x="2" y="2" width="5" height="4" rx="1"/><rect x="9" y="10" width="5" height="4" rx="1"/><path d="M4.5 6v6H9"/>',
};

const icon = name => `<svg viewBox="0 0 16 16" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[name]}</svg>`;
const number = value => value.toLocaleString('en-US');

function escapeHTML(text) {
  const entities = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
  return String(text).replace(/[&<>"']/g, character => entities[character]);
}

const lines = stage => stage.line === stage.endLine ? `L${stage.line}` : `L${stage.line}–${stage.endLine}`;

function hasHotspot(stage) {
  return stage.banks?.conflict > 1 || stage.banks?.aliasedWrite || Math.abs(stage.stride) > 1 || (stage.kind === 'barrier' && !stage.warp && stage.conditional);
}

export function stageAtPosition(stages, line, column, selectedId) {
  const operations = stages.filter(stage => stage.kind !== 'loop' && line >= stage.line && line <= stage.endLine);
  const operand = operations.find(stage => stage.column && stage.operandEndLine && stage.operandEndColumn &&
    (line > stage.line || column >= stage.column) &&
    (line < stage.operandEndLine || (line === stage.operandEndLine && column < stage.operandEndColumn)));
  if (operand) return operand;
  if (operations.length) return operations.find(stage => stage.id === selectedId) ?? operations[0];
  return stages.find(stage => stage.kind === 'loop' && line >= stage.line &&
    line <= Math.max(stage.line, (stage.loopInfo?.bodyLine ?? stage.line) - 1));
}

function loopCount(info) {
  if (!Number.isSafeInteger(info?.count)) return 'Runtime-dependent';
  return `${info.count} ${info.count === 1 ? 'pass' : 'passes'} / thread`;
}

function patternCaption(stage) {
  const banks = stage.banks;
  if (banks?.aliasedWrite) return 'Potential shared write alias';
  if (banks?.conflict > 1) return `Potential ${banks.conflict}-way bank conflict`;
  if (banks?.broadcast) return 'Shared broadcast';
  if (banks) return 'Conflict-free banks';
  if (Math.abs(stage.stride) > 1) return `Stride ${number(Math.abs(stage.stride))} elements`;
  if (Math.abs(stage.stride) === 1) return 'Adjacent lanes';
  if (stage.kind === 'barrier' && !stage.warp && stage.conditional) return 'Check barrier uniformity';
  if (stage.kind === 'barrier') return stage.warp ? 'Warp barrier' : 'Block barrier';
  return '';
}

function operationMarkup(stage, selected, related) {
  const { mark, label, tone } = categories[stage.kind];
  const caption = patternCaption(stage);
  return `<button type="button" class="kg-node kg-tone-${tone}${hasHotspot(stage) ? ' kg-hotspot' : ''}${related ? ' kg-related' : ''}" data-stage="${escapeHTML(stage.id)}" aria-pressed="${stage === selected}" title="${escapeHTML([stage.summary, stage.expression].filter(Boolean).join('\n'))}">
    <span class="kg-node-icon">${icon(mark)}</span>
    <span class="kg-node-content"><span class="kg-node-meta">${label}</span><span class="kg-node-title">${escapeHTML(stage.title)}</span></span>
    <span class="kg-node-end"><span class="kg-line">L${stage.line}</span>${hasHotspot(stage) ? `<span class="kg-node-alert" title="${escapeHTML(caption)}"><span class="visually-hidden">${escapeHTML(caption)}</span>${icon('alert')}</span>` : ''}</span>
  </button>`;
}

function flowMarkup(stages, selected, byId) {
  const children = new Map();
  for (const stage of stages) {
    const parent = byId.get(stage.loopId);
    const parentId = parent?.kind === 'loop' && parent !== stage && parent.order < stage.order ? parent.id : null;
    if (!children.has(parentId)) children.set(parentId, []);
    children.get(parentId).push(stage);
  }
  const related = new Set(selected.dependencies);
  for (const stage of stages) if (stage.dependencies.includes(selected.id)) related.add(stage.id);
  const operation = stage => operationMarkup(stage, selected, related.has(stage.id));

  function sequence(id) {
    const parts = children.get(id) ?? [];
    const rows = [];
    for (let i = 0; i < parts.length; i++) {
      const stage = parts[i];
      if (stage.kind === 'loop') {
        rows.push(`<section class="kg-loop kg-tone-loop" aria-label="${escapeHTML(stage.title)} loop body">
          <button type="button" class="kg-loop-header" data-stage="${escapeHTML(stage.id)}" aria-pressed="${stage === selected}" title="${escapeHTML(stage.loopInfo?.header ?? stage.expression)}">
            <span class="kg-node-icon">${icon('loop')}</span>
            <span class="kg-loop-name"><strong>${escapeHTML(stage.title)}</strong><span class="kg-line">${lines(stage)}</span></span>
            <span class="kg-loop-count">${loopCount(stage.loopInfo)}</span>
          </button>
          ${sequence(stage.id) || '<p class="kg-empty-loop">No stage modeled in this loop body.</p>'}
          <span class="kg-loopback" aria-hidden="true"></span>
        </section>`);
      } else if (id && parts[i + 1] && parts[i + 1].kind !== 'loop') {
        const next = parts[++i];
        const connector = next.dependencies.includes(stage.id) ? icon('arrow') : '';
        rows.push(`<div class="kg-pair">${operation(stage)}<span class="kg-pair-arrow">${connector}</span>${operation(next)}</div>`);
      } else {
        rows.push(operation(stage));
      }
    }
    return rows.length ? `<div class="kg-sequence">${rows.map(row => `<div class="kg-step">${row}</div>`).join('')}</div>` : '';
  }
  return `<div class="kg-canvas" role="group" aria-label="CUDA source flow">${sequence(null)}</div>`;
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

function loopDetails(stage) {
  const info = stage.loopInfo ?? {};
  const counts = info.activeThreads ?? [];
  const sameValues = info.values?.length === counts.length && info.values.every((value, index) => value === counts[index]);
  const values = info.values?.length && !sameValues ?
    `${escapeHTML(info.variable ?? 'Index')}${info.valuesLane == null ? '' : ` (lane ${info.valuesLane})`} = ${info.values.slice(0, 8).map(number).join(', ')}${info.count > Math.min(info.values.length, 8) ? ', …' : ''}` : '';
  const threadNote = Number.isSafeInteger(info.count) ? 'Each participating thread advances through these passes in order.' : 'The pass count could not be resolved from the source and launch.';
  return `<div class="kg-loop-details"><p class="kg-pattern-note">${threadNote}</p>${values ? `<code class="kg-values">${values}</code>` : ''}${counts.length ? passChart(counts, info.activeThreadsKind) : ''}</div>`;
}

function passChart(counts, kind) {
  const label = `${kind === 'compute' ? 'Combining' : 'Active'} threads by pass`;
  const visible = counts.slice(0, 12);
  const max = Math.max(1, ...visible);
  const bars = visible.map((count, index) => {
    const height = 4 + 16 * Math.sqrt(count / max);
    return `<span class="kg-pass" title="Pass ${index + 1}: ${number(count)} threads"><i style="--pass-height:${height}px"></i><span>${number(count)}</span></span>`;
  }).join('');
  return `<div class="kg-pass-chart" role="img" aria-label="${label}. ${visible.map((count, index) => `Pass ${index + 1}: ${number(count)}`).join(', ')}${counts.length > visible.length ? ', more passes follow' : ''}">
    <span class="kg-pass-caption" aria-hidden="true">${label}</span><div class="kg-passes" aria-hidden="true">${bars}${counts.length > visible.length ? '<span>…</span>' : ''}</div>
  </div>`;
}

function pattern(stage) {
  if (stage.kind === 'loop') return loopDetails(stage);
  const caption = patternCaption(stage);
  const label = (text, note) => `<div class="kg-pattern"><strong class="${hasHotspot(stage) ? 'kg-warn' : 'kg-okay'}">${text}</strong><p class="kg-pattern-note">${note}</p></div>`;
  if (stage.banks) {
    const banks = stage.banks;
    const note = banks.aliasedWrite ? 'Multiple lanes target the same word. Check that distinct lanes write distinct elements.' :
      banks.conflict > 1 ? 'Distinct words share a bank and need separate service steps. Try adjusting the tile layout or padding rows.' :
      banks.broadcast ? 'A bank can broadcast the same word to requesting lanes.' :
      'Each bank serves at most one distinct word in the modeled warp.';
    const shape = stage.shape?.join(' × ');
    const footprint = stage.footprint ? `${number(stage.footprint)} B` : '';
    return `<div class="kg-metric">${label(caption, note)}<code>${[shape, footprint].filter(Boolean).join(' · ')}</code></div>${bankChart(banks)}`;
  }
  if (stage.kind.startsWith('shared')) return '<p class="kg-pattern-note">Bank pattern unresolved. Check the configured block dimensions and the shared address expression.</p>';
  if (stage.kind.startsWith('global')) {
    if (!Number.isFinite(stage.stride)) return '<p class="kg-pattern-note">Lane stride is unresolved for this address expression.</p>';
    if (stage.stride === 0) return label('Same address across lanes', 'Modeled lanes address the same element. Check whether that sharing is intentional.');
    if (Math.abs(stage.stride) === 1) return label('Adjacent lane addresses', 'Neighboring lanes address consecutive elements, which can be served by fewer memory transactions.');
    return label(caption, 'Neighboring lanes can hit separate memory segments. Try mapping adjacent lanes to adjacent elements.');
  }
  if (stage.kind === 'barrier') {
    const note = hasHotspot(stage) ? 'A block barrier requires every thread in the block to reach it. Check whether the condition is uniform.' :
      stage.warp ? 'Participating lanes wait here before continuing within the warp.' :
      'Threads in the block wait here so earlier shared writes are visible before later reads.';
    return label(caption, note);
  }
  return '';
}

function detailMarkup(stage, byId) {
  const { mark, tone } = categories[stage.kind];
  const upstream = stage.dependencies.map(id => byId.get(id)).filter(Boolean);
  const context = stage.banks || Number.isFinite(stage.stride) ? ['Warp 0', stage.loopId && 'first loop pass', stage.conditional && 'all lanes assumed active'].filter(Boolean).join(' · ') : '';
  return `<div class="kg-detail kg-tone-${tone}" role="region" aria-label="${escapeHTML(stage.title)} details">
    <div class="kg-detail-heading"><div>${icon(mark)}<strong>${escapeHTML(stage.title)}</strong></div><button type="button" class="kg-link kg-source" data-graph-action="source" aria-label="View source, ${lines(stage)}">${icon('source')}${lines(stage)}</button></div>
    ${stage.summary ? `<p class="kg-summary">${escapeHTML(stage.summary)}</p>` : ''}
    ${stage.expression ? `<div class="kg-expression" title="${escapeHTML(stage.expression)}"><code>${escapeHTML(stage.expression)}</code></div>` : ''}
    ${pattern(stage)}
    ${context || upstream.length ? `<div class="kg-detail-foot">
      ${context ? `<span>${context}</span>` : ''}
      ${upstream.length ? `<div class="kg-inputs"><span>Inputs</span>${upstream.map(node => `<button type="button" class="kg-link" data-graph-stage="${escapeHTML(node.id)}" title="${escapeHTML(node.title)}" aria-label="${escapeHTML(node.title)}, ${lines(node)}">L${node.line}</button>`).join('')}</div>` : ''}
    </div>` : ''}
  </div>`;
}

export function graphMarkup(analysis, { selectedId, launch } = {}) {
  const { stages, warnings } = analysis;
  const selected = stages.find(stage => stage.id === selectedId) ?? stages.find(stage => stage.id === analysis.preferredStageId) ?? stages[0];
  if (!selected) {
    const heading = analysis.kernel ? 'No supported operations found' : warnings.length ? 'Analysis unavailable' : 'Waiting for a CUDA kernel';
    const description = warnings[0] ?? (analysis.kernel ? 'Indexed memory accesses, loops, barriers, and common arithmetic appear here.' : 'Add a complete __global__ kernel definition to see its source flow.');
    return `<div class="kg-empty">${icon('empty')}<strong>${heading}</strong><p>${escapeHTML(description)}</p></div>`;
  }
  const byId = new Map(stages.map(stage => [stage.id, stage]));
  const parent = selected.kind === 'loop' ? selected : byId.get(selected.loopId);
  const threads = launch?.block?.reduce((count, dimension) => count * dimension, 1);
  const hotspots = stages.filter(hasHotspot);
  const notes = warnings.filter(warning => !warning.startsWith('L'));
  return `<div class="kg-workspace">
    <div class="kg-overview">
      <span class="kg-threads">${threads ? `${number(threads)} parallel threads / block` : 'Block size unspecified'}</span>
      ${parent ? `<button class="kg-link kg-scope" type="button" data-graph-stage="${escapeHTML(parent.id)}" title="${escapeHTML(parent.title + ' · ' + loopCount(parent.loopInfo))}">${icon('loop')}<span>${escapeHTML(parent.title)}</span></button>` : ''}
      ${hotspots.length ? `<button class="kg-link kg-hotspots" type="button" data-graph-action="hotspot" aria-label="Next potential hotspot">${icon('alert')}<span>${hotspots.length} ${hotspots.length === 1 ? 'hotspot' : 'hotspots'}</span></button>` : ''}
    </div>
    ${flowMarkup(stages, selected, byId)}
    ${notes.length ? `<p class="kg-flow-note">${escapeHTML(notes.join(' '))}</p>` : ''}
    ${detailMarkup(selected, byId)}
  </div>`;
}

export function renderGraph(container, analysis, { selectedId, launch, onSelect, onSource } = {}) {
  const { stages } = analysis;
  const activeElement = container.ownerDocument.activeElement;
  const activeStage = activeElement?.dataset?.stage;
  const activeAction = activeElement?.dataset?.graphAction;
  const activeLink = activeElement?.dataset?.graphStage;
  const scrollTop = container.querySelector('.kg-canvas')?.scrollTop ?? 0;
  container.innerHTML = graphMarkup(analysis, { selectedId, launch });
  const canvas = container.querySelector('.kg-canvas');
  if (!canvas) return;
  const selectedNode = canvas.querySelector('[aria-pressed="true"]');
  const selected = stages.find(stage => stage.id === selectedNode.dataset.stage);
  canvas.scrollTop = scrollTop;
  const viewport = canvas.getBoundingClientRect();
  const loop = selectedNode.closest('.kg-loop')?.getBoundingClientRect();
  const rect = loop && loop.height <= viewport.height - 12 ? loop : selectedNode.getBoundingClientRect();
  if (rect.bottom > viewport.bottom - 3 || rect.top < viewport.top + 3) {
    canvas.scrollTop += rect.top - viewport.top - 8;
  }
  const oldFocus = activeStage ? [...canvas.querySelectorAll('[data-stage]')].find(node => node.dataset.stage === activeStage) :
    activeAction ? [...container.querySelectorAll('[data-graph-action]')].find(node => node.dataset.graphAction === activeAction) :
    activeLink ? [...container.querySelectorAll('[data-graph-stage]')].find(node => node.dataset.graphStage === activeLink) ?? selectedNode : null;
  oldFocus?.focus({ preventScroll: true });
  container.onclick = event => {
    const button = event.target.closest('button');
    if (!button) return;
    if (button.dataset.graphAction === 'source') onSource?.(selected);
    else if (button.dataset.graphAction === 'hotspot') {
      const index = stages.indexOf(selected);
      const next = stages.slice(index + 1).find(hasHotspot) ?? stages.slice(0, index + 1).find(hasHotspot);
      if (next) onSelect?.(next);
    } else {
      const stage = stages.find(item => item.id === (button.dataset.stage ?? button.dataset.graphStage));
      if (stage) onSelect?.(stage);
    }
  };
}
