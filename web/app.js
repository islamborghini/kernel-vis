import { loadExamples } from './examples.js';
import { analyzeCuda } from './analysis.js';
import { renderGraph, stageAtPosition } from './graph.js';
import { comparable, comparisonBaselines, diffLines, maxSourceLength, runtimeStats, validReport } from './workspace.js';

const icons = {
    import: '<path d="M3 12v6a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-6M12 3v10m-4-4 4 4 4-4"/>',
    download: '<path d="M12 3v12m-4-4 4 4 4-4M4 16v4h16v-4"/>',
    play: '<path d="m8 4 12 8-12 8z" fill="currentColor" stroke="none"/>',
    plus: '<path d="M12 5v14M5 12h14"/>',
    grid: '<rect x="4" y="4" width="16" height="16" rx="2"/><path d="M4 12h16M12 4v16"/>',
    reduce: '<path d="M4 6h16M7 12h10m-7 6h4"/>',
    wave: '<path d="M3 17h2c4 0 4-10 7-10s3 10 7 10h2"/>',
    chip: '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 3v3m6-3v3m-6 12v3m6-3v3M3 9h3m-3 6h3m12-6h3m-3 6h3"/>',
    code: '<path d="m8 6-6 6 6 6m8-12 6 6-6 6m-2-15-4 18"/>',
    branch: '<path d="M6 7v9m12-9c0 5-3 7-10 7"/><circle cx="6" cy="5" r="2"/><circle cx="6" cy="19" r="2"/><circle cx="18" cy="5" r="2"/>',
    file: '<path d="M13 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V10zm0 0v7h7"/>',
    diff: '<path d="M4 7h8M8 3v8m4 6h8M4 17h3m10-10h3"/>',
    revert: '<path d="M4 10h10a5 5 0 0 1 0 10h-3M9 5l-5 5 5 5"/>',
    flow: '<path d="M8 6h8m-8 0v12h8"/><rect x="2" y="3" width="6" height="6" rx="1"/><rect x="16" y="3" width="6" height="6" rx="1"/><rect x="16" y="15" width="6" height="6" rx="1"/>',
    flask: '<path d="M9 3h6m-5 0v7l-5 7a2 2 0 0 0 2 4h10a2 2 0 0 0 2-4l-5-7V3m-6 12h8"/>',
    pin: '<path d="m14 4 6 6-3 1-3 4v4l-2 1-8-8 1-2h4l4-3zm-6 12-4 4"/>',
    check: '<path d="m4 13 5 5L20 7"/>',
    close: '<path d="m6 6 12 12M18 6 6 18"/>',
    point: '<circle cx="12" cy="12" r="4"/><circle cx="12" cy="12" r="1" fill="currentColor"/>',
    expand: '<path d="M14 4h6v6m0-6-6 6M10 20H4v-6m0 6 6-6"/>',
    collapse: '<path d="M20 4l-6 6m0-6v6h6M4 20l6-6m0 6v-6H4"/>',
    edit: '<path d="m14 6 4 4M4 20l4-1L20 7l-4-4L4 15z"/>',
    copy: '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/>',
};
const icon = (name, size = 15) => `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[name] ?? icons.file}</svg>`;
const escape = value => String(value).replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[char]));
const cleanFile = name => name.replace(/[\x00-\x1f/\\:]/g, '_').trim().slice(0, 100) || 'kernel.cu';
const shellQuote = value => "'" + value.replaceAll("'", "'\\''") + "'";
const $ = id => document.getElementById(id);
const edit = $('source-input');
const dialog = $('dialog');
const storageKey = 'kernelvis:workspace:1';
const fileButton = (name, action, iconName, pressed = null) =>
    `<button type="button" class="icon-button" data-action="${action}" title="${escape(name)}" aria-label="${escape(name)}"${pressed === null ? '' : ` aria-pressed="${pressed}"`}>${icon(iconName, 13)}</button>`;
for (const element of document.querySelectorAll('[data-icon]')) element.innerHTML = icon(element.dataset.icon);

let state;
let analysis;
let selectedStageId;
let highlighted;
let operandLines = [];
let codeStarts = [];
let analysisTimer;
let noticeTimer;
let online = false;
let tab = 'source';
let graphFocused = false;
let storageStatus = 'local';
let storedWorkspace = null;
let waitingForStorage = false;
let pendingWorkspace = null;

const revision = id => state.revisions.find(item => item.id === id);
const group = () => state.groups[state.activeGroup];
const active = () => revision(state.activeByGroup[state.activeGroup]);
const baseline = () => revision(state.baseline[state.activeGroup]);
const draft = () => Object.hasOwn(state.drafts, active().id);
const source = () => draft() ? state.drafts[active().id] : active().source;
const localId = () => globalThis.crypto?.randomUUID?.() ?? `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
const groupRevisions = () => state.revisions.filter(item => item.groupId === group().id);

function updateStorageStatus(status) {
    storageStatus = status;
    $('storage-state').textContent = {
        local: 'Local workspace',
        conflict: 'Newer workspace in another tab',
        unavailable: 'Storage unavailable',
    }[status];
    $('workspace-state').classList.toggle('storage-error', status !== 'local');
    $('export-workspace').hidden = status === 'local';
    renderEditorState();
}

function writeWorkspace() {
    waitingForStorage = false;
    const contents = pendingWorkspace;
    pendingWorkspace = null;
    try {
        if (localStorage.getItem(storageKey) !== storedWorkspace) {
            updateStorageStatus('conflict');
            return;
        }
        if (contents !== storedWorkspace) localStorage.setItem(storageKey, contents);
        storedWorkspace = contents;
        if (storageStatus !== 'local') updateStorageStatus('local');
    } catch {
        updateStorageStatus('unavailable');
    }
}

function persist() {
    if (storageStatus === 'conflict') return;
    pendingWorkspace = JSON.stringify(state);
    if (waitingForStorage) return;
    if (!navigator.locks) {
        writeWorkspace();
        return;
    }
    waitingForStorage = true;
    navigator.locks.request(storageKey, writeWorkspace).catch(() => { if (waitingForStorage) writeWorkspace(); });
}

function message(text, error = false) {
    clearTimeout(noticeTimer);
    const notice = $(dialog.open ? 'dialog-notice' : 'notice');
    notice.classList.toggle('error', error);
    notice.textContent = text;
    notice.hidden = false;
    noticeTimer = setTimeout(() => { notice.hidden = true; }, 4100);
}

function showDialog(title, html, submit) {
    $('dialog-title').textContent = title;
    $('dialog-notice').hidden = true;
    $('dialog-body').innerHTML = html;
    const form = $('dialog-body').querySelector('form');
    if (form && submit) {
        form.addEventListener('submit', event => {
            event.preventDefault();
            submit(new FormData(form));
        });
    }
    dialog.showModal();
}

function projectButton(item) {
    return `<button class="side-item" type="button" data-group="${escape(item.id)}" aria-current="${item.id === state.activeGroup}" title="${escape(item.name)}"><span class="side-icon">${icon(item.icon)}</span><span class="side-label">${escape(item.name)}</span></button>`;
}

function renderSidebar() {
    $('projects').innerHTML = Object.values(state.groups).map(projectButton).join('');
    const items = groupRevisions().slice().reverse();
    $('revisions').innerHTML = items.map(item => {
        const parent = revision(item.parentId);
        let depth = 0;
        let ancestor = parent;
        while (ancestor?.groupId === item.groupId && depth < 3) {
            depth++;
            ancestor = revision(ancestor.parentId);
        }
        return `<button class="side-item" style="padding-left:${8 + depth * 7}px" type="button" data-revision="${escape(item.id)}" aria-current="${item.id === active().id}" title="${escape(item.name + (parent ? ' · from ' + parent.name : ''))}"><span class="branch-point">${icon(parent ? 'branch' : 'point', 14)}</span><span class="side-label">${escape(item.name)}</span>${baseline()?.id === item.id ? `<span class="side-pin" title="Pinned baseline">${icon('pin', 12)}</span>` : ''}</button>`;
    }).join('');
}

function renderLaunch() {
    const launch = group().launch;
    const chip = (label, value) => `<span class="launch-chip"><span>${label}</span>${escape(value)}</span>`;
    $('launch-info').innerHTML = (launch?.block ? [
        launch.input?.length ? chip('Input', launch.input.map(value => value.toLocaleString('en-US')).join(' × ')) : '',
        launch.grid ? chip('Grid', launch.grid.join(' × ')) : '',
        chip('Block', launch.block.join(' × ')),
    ].join('') : '<span class="launch-chip">Launch unspecified</span>') + fileButton('Configure estimated launch', 'configure', 'edit');
}

function setTab(next) {
    tab = next === 'diff' && baseline() ? 'diff' : 'source';
    $('source-tab').setAttribute('aria-pressed', tab === 'source');
    $('diff-tab').setAttribute('aria-pressed', tab === 'diff');
    $('editor').hidden = tab !== 'source';
    $('diff-view').hidden = tab !== 'diff';
    if (tab === 'diff') renderDiff();
    else syncScroll();
}

function renderDiff() {
    const base = baseline();
    const rows = diffLines(base.source, source());
    const separate = rows.some(row => row.kind);
    $('diff-view').innerHTML = `<div class="diff-heading">${escape(base.name)} → ${escape(draft() ? active().name + ' (draft)' : active().name)}${separate ? '' : ' · No source changes'}</div>` +
        (separate ? rows.map(row => `<div class="diff-line ${row.kind}"><span>${row.oldLine}</span><span>${row.newLine}</span><span>${row.kind === 'add' ? '+' : row.kind === 'remove' ? '−' : ' '}</span><span>${escape(row.text)}</span></div>`).join('') : '');
    $('diff-view').scrollTop = 0;
}

const tokenPattern = /\/\*[\s\S]*?(?:\*\/|$)|\/\/[^\n]*|#[ \t]*(?:include|define|pragma|if|else|endif|ifdef|ifndef|elif|undef)\b|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|\b0[xX][\da-fA-F]+[uUlL]*\b|\b\d+(?:\.\d*)?(?:[eE][+-]?\d+)?[fFuUlL]*\b|\b[A-Za-z_]\w*\b/g;
const keyword = /^(?:__global__|__device__|__host__|__shared__|__constant__|__restrict__|__forceinline__|extern|const|for|while|if|else|return|using|namespace|template|typename|class|struct|auto|static|inline|volatile|constexpr|break|switch|case|continue|default|do|operator|new|delete)$/;
const type = /^(?:int|float|double|void|short|long|unsigned|signed|bool|char|size_t|uint\w*|half|dim3)$/;
const builtin = /^(?:threadIdx|blockIdx|blockDim|gridDim|warpSize|__sync\w*|__shfl\w*|atomic\w*)$/;

function highlight(code) {
    let offset = 0;
    let html = '';
    for (const token of code.matchAll(tokenPattern)) {
        const [value] = token;
        const kind = value.startsWith('/') ? 'comment' :
            value.startsWith('#') ? 'directive' :
            /^["'\d]/.test(value) || /^(?:true|false|nullptr)$/.test(value) ? 'literal' :
            keyword.test(value) ? 'keyword' :
            type.test(value) ? 'type' :
            builtin.test(value) ? 'builtin' :
            /^[A-Z][A-Z_0-9]+$/.test(value) ? 'macro' :
            /^[ \t]*\(/.test(code.slice(token.index + value.length, token.index + value.length + 20)) ? 'function' : '';
        html += escape(code.slice(offset, token.index));
        html += kind ? value.split('\n').map(line => `<span class="syntax-${kind}">${escape(line)}</span>`).join('\n') : escape(value);
        offset = token.index + value.length;
    }
    return (html + escape(code.slice(offset))).split('\n');
}

function renderCode() {
    const lines = highlight(edit.value);
    $('code-layer').innerHTML = lines.map(line => `<div class="code-line">${line || ' '}</div>`).join('');
    $('gutter-lines').innerHTML = lines.map((_, index) => `<div>${index + 1}</div>`).join('');
    codeStarts = [0, ...Array.from(edit.value.matchAll(/\n/g), newline => newline.index + 1)];
    highlighted = null;
    operandLines = [];
    updatePosition(false);
    syncScroll();
}

function currentLine() {
    let left = 0;
    let right = codeStarts.length;
    while (right - left > 1) {
        const middle = Math.floor((left + right) / 2);
        if (codeStarts[middle] <= edit.selectionStart) left = middle;
        else right = middle;
    }
    return left + 1;
}

function paintLines(first, last = first) {
    if (highlighted?.[0] === first && highlighted[1] === last) return;
    for (const container of [$('code-layer'), $('gutter-lines')]) {
        container.querySelectorAll('.active-line').forEach(line => line.classList.remove('active-line'));
        for (let line = first; line <= last; line++) container.children[line - 1]?.classList.add('active-line');
    }
    highlighted = [first, last];
}

function updatePosition(selectGraph = true) {
    const line = currentLine();
    const column = edit.selectionStart - codeStarts[line - 1] + 1;
    $('editor-position').textContent = `Ln ${line}, Col ${column}`;
    paintLines(line);
    if (!selectGraph || analysisTimer) return;
    const stage = analysis && stageAtPosition(analysis.stages, line, column, selectedStageId);
    paintOperand(stage);
    if (stage && stage.id !== selectedStageId) {
        selectedStageId = stage.id;
        drawGraph();
    }
}

function textPoint(line, offset) {
    const walker = document.createTreeWalker(line, NodeFilter.SHOW_TEXT);
    let node;
    while ((node = walker.nextNode())) {
        if (offset <= node.length) return [node, offset];
        offset -= node.length;
    }
    return [line, line.childNodes.length];
}

function paintOperand(stage, reveal = false) {
    for (const line of operandLines) line.classList.remove('operand-highlight');
    operandLines = [];
    if (!stage?.column || !stage.operandEndLine || !stage.operandEndColumn) return;
    const layer = $('code-layer');
    let left = Infinity;
    let right = -Infinity;
    for (let number = stage.line; number <= stage.operandEndLine; number++) {
        const line = layer.children[number - 1];
        if (!line) continue;
        const start = number === stage.line ? stage.column - 1 : 0;
        const end = number === stage.operandEndLine ? stage.operandEndColumn - 1 : line.textContent.length;
        if (end <= start) continue;
        const range = document.createRange();
        range.setStart(...textPoint(line, start));
        range.setEnd(...textPoint(line, end));
        const rect = range.getBoundingClientRect();
        line.style.setProperty('--operand-left', `${rect.left - line.getBoundingClientRect().left}px`);
        line.style.setProperty('--operand-width', `${rect.width}px`);
        line.classList.add('operand-highlight');
        operandLines.push(line);
        left = Math.min(left, rect.left);
        right = Math.max(right, rect.right);
    }
    if (!reveal || !operandLines.length) return;
    const viewport = edit.getBoundingClientRect();
    const visibleRight = viewport.left + edit.clientWidth - 9;
    const visibleLeft = viewport.left + 8;
    if (left < visibleLeft || right > visibleRight) {
        edit.scrollLeft += Math.min(left - visibleLeft, right - visibleRight);
        syncScroll();
    }
}

function syncScroll() {
    $('code-layer').scrollTop = edit.scrollTop;
    $('code-layer').scrollLeft = edit.scrollLeft;
    $('gutter-lines').style.transform = `translateY(${-edit.scrollTop}px)`;
}

function jumpToStage(stage, focus = true) {
    if (!stage?.line) return;
    setTab('source');
    const line = Math.min(stage.line, codeStarts.length);
    const end = Math.min(stage.endLine ?? line, codeStarts.length);
    const start = codeStarts[line - 1];
    const sourceLine = edit.value.slice(start, codeStarts[line] ?? edit.value.length);
    const column = stage.column ? Math.min(stage.column - 1, sourceLine.length) : sourceLine.match(/^[ \t]*/)[0].length;
    if (focus) edit.focus({ preventScroll: true });
    edit.setSelectionRange(start + column, start + column);
    const y = (line - 1) * 19;
    if (y < edit.scrollTop || end * 19 + 12 > edit.scrollTop + edit.clientHeight) {
        edit.scrollTop = Math.max(0, y - 4 * 19);
    }
    updatePosition(false);
    paintLines(line, end);
    syncScroll();
    paintOperand(stage, true);
}

function drawGraph() {
    renderGraph($('graph-mount'), analysis, {
        selectedId: selectedStageId,
        launch: group().launch,
        onSelect(stage) {
            selectedStageId = stage.id;
            drawGraph();
            if (!graphFocused) jumpToStage(stage, false);
        },
        onSource(stage) {
            if (graphFocused) setGraphFocus(false);
            jumpToStage(stage);
            $('source-title').scrollIntoView({ block: 'nearest' });
        },
    });
}

function updateAnalysis(prefer = false) {
    clearTimeout(analysisTimer);
    analysisTimer = null;
    analysis = analyzeCuda(source(), { launch: group().launch ?? undefined });
    const line = currentLine();
    const column = edit.selectionStart - codeStarts[line - 1] + 1;
    const nearCaret = stageAtPosition(analysis.stages, line, column, selectedStageId);
    selectedStageId = (prefer ? analysis.preferredStageId : nearCaret?.id ??
        analysis.stages.find(stage => stage.id === selectedStageId)?.id) ?? analysis.preferredStageId;
    drawGraph();
}

function setGraphFocus(focus) {
    graphFocused = focus;
    $('panes').classList.toggle('graph-focus', focus);
    const toggle = $('graph-focus');
    toggle.setAttribute('aria-pressed', focus);
    toggle.innerHTML = icon(focus ? 'collapse' : 'expand') + `<span>${focus ? 'Split view' : 'Focus graph'}</span>`;
    if (analysis) drawGraph();
    if (!focus) syncScroll();
}

function renderEditorState() {
    $('dirty-indicator').hidden = !draft();
    $('restore-source').hidden = !draft();
    $('diff-tab').disabled = !baseline();
    $('editor-state').textContent = draft() ? (storageStatus === 'local' ? 'Draft · saved locally' : 'Draft · unsaved') : 'CUDA C++ · UTF-8';
}

function openSelected() {
    $('project-title').textContent = group().name;
    $('filename').textContent = active().file;
    $('filename').title = active().file;
    edit.value = source();
    edit.setSelectionRange(0, 0);
    edit.scrollTop = 0;
    edit.scrollLeft = 0;
    setTab('source');
    renderSidebar();
    renderLaunch();
    renderEditorState();
    renderCode();
    updateAnalysis(true);
    renderExperiments();
}

function select(item) {
    if (!item || item.id === active()?.id) return;
    state.activeGroup = item.groupId;
    state.activeByGroup[item.groupId] = item.id;
    persist();
    openSelected();
}

const timing = value => value >= 100 ? value.toFixed(1) : value >= 10 ? value.toFixed(1) : value >= 1 ? value.toFixed(2) : value.toPrecision(3);

function renderExperiments() {
    const items = groupRevisions();
    const selected = active();
    const pinned = baseline();
    const selectedReport = selected.report;
    $('experiment-count').textContent = items.length;
    $('baseline-context').innerHTML = pinned ? icon('pin', 11) + `<span>Baseline · ${escape(pinned.name)}</span>` : 'No pinned baseline';
    $('baseline-context').title = pinned ? 'Pinned source baseline' : 'Pin a snapshot to compare';
    $('experiment-context').textContent = selectedReport ? [selectedReport.gpu, selectedReport.shape, selectedReport.dtype].join(' · ') : '';
    $('experiment-context').title = $('experiment-context').textContent;
    $('experiments-body').innerHTML = items.map(item => {
        const { report, note, parentId } = item;
        const isSelected = item.id === selected.id;
        const stale = isSelected && draft() && Boolean(report);
        const stats = stale ? null : runtimeStats(report);
        const max = stats ? items.reduce((slowest, candidate) =>
            comparable(item, candidate) ? Math.max(slowest, runtimeStats(candidate.report).time) : slowest, 0) : 0;
        const status = stale ? 'Stale' : !report ? '—' :
            `<span class="run-correct${report.correct ? '' : ' failed'}">${icon(report.correct ? 'check' : 'close', 12)} ${report.correct ? 'Pass' : 'Fail'}</span>`;
        const comparisons = stats ? comparisonBaselines(item, pinned) : [];
        const deltas = comparisons.map(base => {
            const multiplier = base.time / stats.time;
            if (!Number.isFinite(multiplier)) return '';
            const change = 100 * (stats.time / base.time - 1);
            const title = `${change >= 0 ? '+' : '−'}${Math.abs(change).toFixed(1)}% runtime vs. ${base.name}`;
            const label = base.kind === 'paired' || comparisons.length > 1 ? ` ${base.kind}` : '';
            return `<span class="number ${multiplier > 1 ? 'positive' : multiplier < 1 ? 'negative' : ''}" title="${escape(title)}">${multiplier.toFixed(2)}×${label}</span>`;
        }).filter(Boolean);
        const delta = deltas.length ? `<span class="delta-values">${deltas.join('')}</span>` : item.id === pinned?.id ? 'Pinned' : '—';
        const label = report ? report.demo ? 'Demo' : 'Measured' : '';
        const parent = revision(parentId);
        const details = [note, parent ? 'From ' + parent.name : '', report && !report.demo ? `${report.gpu} · ${report.shape} · ${report.dtype} · ${report.samplesUs.length} samples` : ''].filter(Boolean).join(' · ');
        const action = (name, key, symbol, pressed) => fileButton(name, key, symbol, pressed);
        return `<tr class="${isSelected ? 'selected' : ''}" data-row="${escape(item.id)}">
            <td><button type="button" class="source-link" data-revision="${escape(item.id)}" title="${escape(details || item.name)}">${icon('branch', 13)}<span>${escape(item.name)}</span></button>
            ${label ? ` <span class="row-label ${report.demo ? 'demo' : ''}">${label}</span>` : ''}
            ${parent ? ` <span class="row-parent" title="${escape('From ' + parent.name)}">↳ ${escape(parent.name)}</span>` : ''}</td>
            <td>${status}</td>
            <td>${stats ? `<div class="runtime"><span class="runtime-value">${timing(stats.time)} µs</span><span class="runtime-track" aria-hidden="true"><span style="width:${Math.max(2, 100 * (stats.time / max))}%"></span></span></div>` : '—'}</td>
            <td>${stats ? `<span class="number">${timing(stats.mad)} µs</span>` : '—'}</td>
            <td>${delta}</td>
            <td><div class="toolbar row-actions">${action('Fork ' + item.name, 'fork', 'branch')}${action((pinned?.id === item.id ? 'Unpin ' : 'Pin ') + item.name + ' as baseline', 'pin', 'pin', pinned?.id === item.id)}</div></td>
        </tr>`;
    }).join('');
    const hasDemo = items.some(item => item.report?.demo);
    $('experiment-footer').innerHTML = draft() ? 'Draft edits are unmeasured. Restore the source or benchmark the draft to see timings.' :
        hasDemo ? '<strong>Demo</strong> results are illustrative. Run a local benchmark to record measured results.' :
        items.some(item => item.report) ? 'Runtime bars are scaled within each matching device, input, and data type.' :
            'Run a local benchmark or import a report to add timing and correctness.';
}

function addProject(name, file, code) {
    if (!code.trim()) {
        message('Add CUDA source before opening a kernel.', true);
        return;
    }
    if (code.length > maxSourceLength) {
        message('CUDA source exceeds 500,000 characters.', true);
        return;
    }
    const id = 'local:' + localId();
    state.groups[id] = { id, name, icon: 'file' };
    state.revisions.unshift({ id, name: 'Initial source', file, groupId: id, source: code });
    state.activeByGroup[id] = id;
    state.baseline[id] = id;
    select(revision(id));
}

function sourceDialog() {
    showDialog('Add CUDA source', `<form><label>File name<input class="field" name="file" value="kernel.cu" maxlength="100"></label>
        <label>Paste CUDA source<textarea name="source" rows="8" spellcheck="false" placeholder="__global__ void …"></textarea></label>
        <div class="dialog-actions"><button class="button" id="browse-source" type="button">${icon('file')} Open .cu file</button><button class="button primary" type="submit">Open pasted source</button></div></form>`, data => {
        const code = data.get('source');
        if (!code.trim() || code.length > maxSourceLength) {
            message(code.trim() ? 'CUDA source exceeds 500,000 characters.' : 'Paste CUDA source first.', true);
            return;
        }
        const filename = cleanFile(data.get('file'));
        dialog.close();
        addProject(filename.replace(/\.[^.]+$/, ''), filename, code);
    });
    $('browse-source').addEventListener('click', () => $('source-file').click());
}

function snapshotDialog(parent = active(), fork = false) {
    showDialog(fork ? 'Fork snapshot' : 'Save snapshot', `<form>
        <p>Based on ${escape(parent.name)}.</p>
        <label>Name<input class="field" name="name" value="${escape(parent.name + (fork ? ' fork' : ' variant'))}" required maxlength="90" autofocus></label>
        <label>Notes <textarea name="note" rows="3" maxlength="500" placeholder="What changed?"></textarea></label>
        <div class="dialog-actions"><button class="button primary" type="submit">${fork ? 'Create fork' : 'Save snapshot'}</button></div>
        </form>`, data => {
        const name = data.get('name').trim();
        const code = fork ? parent.source : source();
        if (!name || !code.trim()) {
            message(!name ? 'Enter a snapshot name.' : 'A snapshot needs CUDA source.', true);
            return;
        }
        const item = {
            id: 'local:' + localId(), groupId: parent.groupId, parentId: parent.id, name,
            note: data.get('note').trim(), file: parent.file, source: code,
        };
        state.revisions.unshift(item);
        if (!fork) delete state.drafts[parent.id];
        dialog.close();
        select(item);
        message(fork ? 'Fork created.' : 'Snapshot saved.');
    });
}

function restoreDialog() {
    showDialog('Restore snapshot source?', `<form><p>Restore ${escape(active().name)} and discard the edits in this draft.</p>
        <div class="dialog-actions"><button class="button" type="button" id="cancel-restore">Cancel</button><button class="button primary" type="submit">Restore source</button></div></form>`, () => {
        delete state.drafts[active().id];
        persist();
        dialog.close();
        openSelected();
        message('Snapshot source restored.');
    });
    $('cancel-restore').addEventListener('click', () => dialog.close());
}

function configureDialog() {
    const launch = group().launch;
    const triple = (value, max) => {
        const values = value.trim().split(/[\s,×x]+/).map(Number);
        if (values.length !== 3 || values.some(number => !Number.isSafeInteger(number) || number < 1 || number > max)) return null;
        return values;
    };
    showDialog('Configure launch', `<form>
        <p>Set the launch dimensions used by static analysis.</p>
        <label>Threads per block (x, y, z)<input class="field" name="block" value="${launch?.block?.join(', ') ?? ''}" placeholder="32, 8, 1" required></label>
        <label>Blocks per grid (x, y, z)<input class="field" name="grid" value="${launch?.grid?.join(', ') ?? ''}" placeholder="128, 64, 1"></label>
        <div class="dialog-actions"><button class="button" type="button" id="reset-launch">Clear launch</button><button class="button primary" type="submit">Apply dimensions</button></div></form>`, data => {
        const block = triple(data.get('block'), 1024);
        const grid = data.get('grid').trim() ? triple(data.get('grid'), 2 ** 31 - 1) : null;
        if (!block || block.reduce((size, dimension) => size * dimension, 1) > 1024 || (data.get('grid').trim() && !grid)) {
            message('Use three positive dimensions and at most 1024 threads per block.', true);
            return;
        }
        group().launch = { ...launch, block, grid };
        persist();
        dialog.close();
        renderLaunch();
        updateAnalysis();
    });
    $('reset-launch').addEventListener('click', () => {
        delete group().launch;
        persist();
        dialog.close();
        renderLaunch();
        updateAnalysis();
    });
}

function download(code, name) {
    const url = URL.createObjectURL(new Blob([code], { type: 'text/plain;charset=utf-8' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function benchDialog() {
    const selected = active();
    const isTranspose = group().id === 'transpose';
    const file = cleanFile('candidate_' + selected.file);
    const base = baseline();
    const paired = Boolean(base && (base.id !== selected.id || draft()));
    const baselineFile = base ? cleanFile('baseline_' + base.file) : '';
    const command = `python3 kernelvis.py bench ${shellQuote(file)}${isTranspose ? '' : ' --harness /path/to/harness'} --parent-id ${shellQuote(selected.id)} --name ${shellQuote(selected.name + (draft() ? ' draft' : ' run'))}`;
    const renderCommand = (includeBaseline = false) => command + (includeBaseline ? ' --baseline ' + shellQuote(baselineFile) : '');
    showDialog('Benchmark on a local GPU', `
        <p>${isTranspose ? 'The transpose harness uses nvcc and an NVIDIA GPU. It checks output against a reference and times a 4096 × 2048 FP32 input.' :
            'Use a trusted harness for this kernel. It receives the source path and returns correctness and timing samples.'}</p>
        <p>Download the source into the repository directory and run the command there.</p>
        <div class="toolbar"><button id="download-candidate" class="button" type="button">${icon('download')} Working source</button>
        ${paired ? `<button id="download-baseline" class="button" type="button">${icon('download')} Pinned baseline</button>` : ''}</div>
        ${paired ? '<label class="paired-field"><input id="paired-benchmark" type="checkbox"> Benchmark the pinned baseline in the same run</label>' : ''}
        <pre class="command" id="bench-command"></pre>
        <p>${online ? 'Completed results appear in Experiments here.' : 'Run kernelvis.py serve for automatic updates.'} Add <code>--output result.json</code> to move a report from another machine.</p>
        <div class="dialog-actions"><button class="button" id="dialog-import" type="button">${icon('import')} Import report</button><button class="button primary" id="copy-command" type="button">${icon('copy')} Copy command</button></div>`);
    const commandText = () => renderCommand($('paired-benchmark')?.checked);
    $('bench-command').textContent = commandText();
    $('paired-benchmark')?.addEventListener('change', () => { $('bench-command').textContent = commandText(); });
    $('download-candidate').addEventListener('click', () => download(source(), file));
    $('download-baseline')?.addEventListener('click', () => download(base.source, baselineFile));
    $('dialog-import').addEventListener('click', () => $('report-file').click());
    $('copy-command').addEventListener('click', async () => {
        try {
            await navigator.clipboard.writeText(commandText());
            $('copy-command').textContent = 'Copied';
        } catch {
            const range = document.createRange();
            range.selectNodeContents($('bench-command'));
            const selection = getSelection();
            selection.removeAllRanges();
            selection.addRange(range);
        }
    });
}

function ingestReports(data, manual = false) {
    const reports = Array.isArray(data) ? data : [data];
    const pending = [];
    const ids = new Set(state.revisions.map(item => item.id));
    let invalid = 0;
    for (const report of reports) {
        if (!validReport(report)) {
            invalid++;
            continue;
        }
        const id = 'report:' + report.id;
        if (ids.has(id)) continue;
        ids.add(id);
        pending.push({ id, report });
    }
    const count = pending.length;
    pending.sort((first, second) => Date.parse(first.report.createdAt) - Date.parse(second.report.createdAt));
    while (pending.length) {
        const waiting = new Set(pending.map(item => item.id));
        const next = pending.findIndex(({ report }) => !waiting.has('report:' + report.parentId) && !waiting.has(report.parentId));
        const [{ id, report }] = pending.splice(Math.max(next, 0), 1);
        const parent = revision(report.parentId) ?? revision('report:' + report.parentId);
        const match = parent ?? state.revisions.find(item => item.source === report.source);
        const groupId = match?.groupId ?? id;
        const file = match?.file ?? cleanFile(report.name.replace(/\.cu$/, '') + '.cu');
        if (!Object.hasOwn(state.groups, groupId)) {
            state.groups[groupId] = { id: groupId, name: report.name, icon: 'flask' };
            state.activeByGroup[groupId] = id;
            state.baseline[groupId] = id;
        }
        const { id: reportId, name, source: text, createdAt, gpu, shape, dtype, correct, samplesUs, baselineUs, baselineName, note } = report;
        state.revisions.unshift({
            id, groupId, name, file, parentId: parent?.id ?? match?.id, note, source: text,
            report: { reportId, createdAt, gpu, shape, dtype, correct, samplesUs, baselineUs, baselineName },
        });
    }
    if (count) {
        persist();
        renderSidebar();
        renderExperiments();
    }
    if (manual || count) {
        const accepted = count ? `Added ${count} benchmark ${count === 1 ? 'report' : 'reports'}.` : 'No new reports.';
        message(accepted + (invalid ? ` Skipped ${invalid} invalid ${invalid === 1 ? 'report' : 'reports'}.` : ''), Boolean(invalid));
    }
}

async function refreshReports() {
    try {
        const response = await fetch(new URL('/api/reports', location.href), { cache: 'no-store', signal: AbortSignal.timeout(3500) });
        online = response.ok;
        if (response.ok) ingestReports(await response.json());
    } catch {
        online = false;
    }
    setTimeout(refreshReports, online ? 3000 : 8000);
}

function loadState(fallback) {
    try {
        storedWorkspace = localStorage.getItem(storageKey);
        const saved = JSON.parse(storedWorkspace);
        if (saved?.groups?.[saved.activeGroup] && saved.revisions?.some(item => item.id === saved.activeByGroup?.[saved.activeGroup])) {
            for (const [id, example] of Object.entries(fallback.groups)) {
                const launch = saved.groups[id]?.launch;
                if (launch && !launch.parameters && example.launch.parameters &&
                    ['input', 'grid', 'block'].every(key => launch[key]?.join() === example.launch[key]?.join())) {
                    launch.parameters = example.launch.parameters;
                }
            }
            return saved;
        }
    } catch {
        // A blocked or invalid browser store starts with the bundled workspace.
    }
    return fallback;
}

$('close-dialog').addEventListener('click', () => dialog.close());

try {
    state = loadState(await loadExamples());
    openSelected();
    persist();
    $('workbench').setAttribute('aria-busy', 'false');
    refreshReports();
} catch (error) {
    $('project-title').textContent = 'Workspace unavailable';
    $('workbench').setAttribute('aria-busy', 'false');
    message(`Could not open the workspace. Start it with python3 kernelvis.py serve.`, true);
    console.error(error);
    throw error;
}

$('projects').addEventListener('click', event => {
    const id = event.target.closest('[data-group]')?.dataset.group;
    if (id) select(revision(state.activeByGroup[id]));
});
$('revisions').addEventListener('click', event => {
    select(revision(event.target.closest('[data-revision]')?.dataset.revision));
});
$('launch-info').addEventListener('click', event => {
    if (event.target.closest('[data-action="configure"]')) configureDialog();
});
$('experiments-body').addEventListener('click', event => {
    const row = event.target.closest('[data-row]');
    if (!row) return;
    const item = revision(row.dataset.row);
    const action = event.target.closest('[data-action]')?.dataset.action;
    if (action === 'fork') snapshotDialog(item, true);
    else if (action === 'pin') {
        if (baseline()?.id === item.id) delete state.baseline[item.groupId];
        else state.baseline[item.groupId] = item.id;
        persist();
        renderSidebar();
        renderExperiments();
        renderEditorState();
        setTab(tab);
        const rowButton = Array.from($('experiments-body').rows).find(candidate => candidate.dataset.row === item.id);
        rowButton?.querySelector('[data-action="pin"]').focus();
    } else if (event.target.closest('[data-revision]')) select(item);
});

window.addEventListener('storage', event => {
    if (event.storageArea === localStorage && (event.key === storageKey || event.key === null) && event.newValue !== storedWorkspace) {
        updateStorageStatus('conflict');
        message('Another tab saved the workspace. Export changes here before refreshing.', true);
    }
});
$('export-workspace').addEventListener('click', () => {
    download(JSON.stringify(state, null, 2), 'kernelvis-workspace.json');
});

$('graph-focus').addEventListener('click', () => setGraphFocus(!graphFocused));
$('source-tab').addEventListener('click', () => setTab('source'));
$('diff-tab').addEventListener('click', () => setTab('diff'));
$('save-snapshot').addEventListener('click', () => snapshotDialog());
$('restore-source').addEventListener('click', restoreDialog);
$('export-source').addEventListener('click', () => download(source(), active().file));
$('open-source').addEventListener('click', sourceDialog);
$('import-report').addEventListener('click', () => $('report-file').click());
$('benchmark').addEventListener('click', benchDialog);
$('source-file').addEventListener('change', async event => {
    const [file] = event.target.files;
    event.target.value = '';
    if (!file) return;
    try {
        const bytes = await file.arrayBuffer();
        const code = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(bytes);
        if (!code.trim() || code.length > maxSourceLength) throw new Error('Use a nonempty CUDA file under 500,000 characters.');
        if (dialog.open) dialog.close();
        const filename = cleanFile(file.name);
        addProject(filename.replace(/\.[^.]+$/, ''), filename, code);
    } catch (error) {
        message(error.message || 'Could not open CUDA source.', true);
    }
});
$('report-file').addEventListener('change', async event => {
    const [file] = event.target.files;
    event.target.value = '';
    if (!file) return;
    try {
        const result = JSON.parse(await file.text());
        if (dialog.open) dialog.close();
        ingestReports(result, true);
    } catch {
        message('Could not read a benchmark report from this JSON file.', true);
    }
});

edit.addEventListener('scroll', syncScroll);
edit.addEventListener('input', () => {
    if (edit.value.length > maxSourceLength) {
        edit.value = source();
        message('CUDA source exceeds 500,000 characters.', true);
        return;
    }
    if (edit.value === active().source.replace(/\r\n?/g, '\n')) delete state.drafts[active().id];
    else state.drafts[active().id] = edit.value;
    persist();
    renderEditorState();
    renderCode();
    renderExperiments();
    clearTimeout(analysisTimer);
    analysisTimer = setTimeout(updateAnalysis, 120);
});
edit.addEventListener('click', () => updatePosition());
edit.addEventListener('keyup', () => updatePosition());
document.addEventListener('selectionchange', () => {
    if (document.activeElement === edit) updatePosition();
});
let releasedTab = false;
edit.addEventListener('blur', () => { releasedTab = false; });
edit.addEventListener('keydown', event => {
    if (event.key === 'Escape') {
        releasedTab = true;
        return;
    }
    if (event.key === 'Tab' && !event.shiftKey && !releasedTab) {
        event.preventDefault();
        if (!document.execCommand('insertText', false, '    ')) {
            edit.setRangeText('    ', edit.selectionStart, edit.selectionEnd, 'end');
            edit.dispatchEvent(new Event('input', { bubbles: true }));
        }
    }
    releasedTab = false;
});
document.addEventListener('keydown', event => {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 's' && !dialog.open) {
        event.preventDefault();
        snapshotDialog();
    }
});
