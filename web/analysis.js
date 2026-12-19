const word = '[A-Za-z_]\\w*';
const byteSizes = new Map([
  ['char', 1], ['short', 2], ['half', 2], ['__half', 2], ['int', 4], ['float', 4],
  ['unsigned', 4], ['double', 8], ['long long', 8], ['int32_t', 4], ['uint32_t', 4],
]);
const stageLimit = 256;

function blank(text) {
  return text.replace(/[^\r\n]/g, ' ');
}

function matchEnd(text, open, close) {
  let depth = 0;
  for (let i = 0; i < text.length; i++) {
    if (text[i] === open) depth++;
    if (text[i] === close && --depth === 0) return i;
  }
  return -1;
}

// Only the arithmetic common to simple CUDA indexes is modeled.
function evaluate(text, values, combine) {
  if (text.length > 512) return null;
  const tokens = text.match(/0[xX][\da-fA-F]+|\d+|[A-Za-z_]\w*(?:\.[xyz]\b)?|[^\s]/g) ?? [];
  let position = 0;
  function term() {
    const token = tokens[position++];
    if (token === '(') {
      const inside = expression(1);
      return tokens[position++] === ')' ? inside : null;
    }
    if (token === '-' || token === '+') return combine('u' + token, term());
    return values(token);
  }
  function expression(minimum) {
    let left = term();
    while (position < tokens.length) {
      const operator = tokens[position];
      const priority = '+-'.includes(operator) ? 1 : '*/%'.includes(operator) ? 2 : 0;
      if (priority < minimum) break;
      position++;
      left = combine(operator, left, expression(priority + 1));
    }
    return left;
  }
  const result = expression(1);
  return position === tokens.length ? result : null;
}

function integer(operator, left, right) {
  if (left === null || right === null) return null;
  const operations = {
    '+': () => left + right, '-': () => left - right, '*': () => left * right,
    '/': () => Math.trunc(left / right), '%': () => left % right,
    'u+': () => left, 'u-': () => -left,
  };
  const result = operations[operator]();
  return Number.isSafeInteger(result) ? result : null;
}

function blockShape(launch) {
  if (!Array.isArray(launch?.block) || launch.block.length < 1 || launch.block.length > 3) return null;
  const [x, y = 1, z = 1] = launch.block;
  const shape = [x, y, z];
  return shape.every(dimension => Number.isInteger(dimension) && dimension > 0) && x * y * z <= 1024 ? shape : null;
}

function warpModel(shape) {
  const laneCount = shape ? Math.min(32, shape[0] * shape[1] * shape[2]) : 1;
  const lanes = Array.from({ length: laneCount }, (_, lane) => lane);
  const uniform = base => ({ base, offsets: lanes.map(() => 0) });
  const values = new Map();
  for (const [axis, name] of ['x', 'y', 'z'].entries()) {
    values.set('blockIdx.' + name, uniform(null));
    values.set('gridDim.' + name, uniform(null));
    if (!shape) continue;
    const axisStep = shape.slice(0, axis).reduce((size, dimension) => size * dimension, 1);
    values.set('blockDim.' + name, uniform(shape[axis]));
    values.set('threadIdx.' + name, { base: 0, offsets: lanes.map(lane => Math.floor(lane / axisStep) % shape[axis]) });
  }

  function combine(operator, left, right = uniform(0)) {
    if (!left || !right) return null;
    const base = integer(operator, left.base, right.base);
    const leftUniform = left.offsets.every(offset => offset === 0);
    const rightUniform = right.offsets.every(offset => offset === 0);
    if (leftUniform && rightUniform) return uniform(base);
    let offsets;
    if (['+', '-', 'u+', 'u-'].includes(operator)) {
      offsets = lanes.map(lane => integer(operator, left.offsets[lane], right.offsets[lane]));
    } else if (operator === '*' && leftUniform && left.base !== null) {
      offsets = right.offsets.map(offset => integer('*', left.base, offset));
    } else if (operator === '*' && rightUniform && right.base !== null) {
      offsets = left.offsets.map(offset => integer('*', right.base, offset));
    } else if (left.base !== null && right.base !== null && base !== null) {
      offsets = lanes.map(lane => integer('-', integer(operator, left.base + left.offsets[lane], right.base + right.offsets[lane]), base));
    } else {
      return null;
    }
    return offsets.includes(null) ? null : { base, offsets };
  }

  return { uniform, values, combine };
}

function indexesAt(text, start) {
  const indexes = [];
  let position = start;
  for (;;) {
    const open = text.slice(position).match(/^\s*\[/);
    if (!open) break;
    const indexStart = position + open[0].length;
    const end = matchEnd(text.slice(indexStart - 1), '[', ']');
    if (end < 0) break;
    position = indexStart + end;
    indexes.push(text.slice(indexStart, position - 1).trim());
  }
  return { indexes, end: position };
}

function* fragments(text) {
  let start = 0;
  let depth = 0;
  for (let i = 0; i < text.length; i++) {
    if ('(['.includes(text[i])) depth++;
    if (')]'.includes(text[i])) depth--;
    if (depth !== 0 || !';{}'.includes(text[i])) continue;
    yield { text: text.slice(start, i), start, end: i, delimiter: text[i] };
    start = i + 1;
  }
}

function controlPrefix(text) {
  const headers = [];
  let offset = 0;
  for (;;) {
    const alternate = text.slice(offset).match(/^\s*else\b/);
    if (alternate) {
      headers.push({ kind: 'else', text: '' });
      offset += alternate[0].length;
      continue;
    }
    const header = text.slice(offset).match(/^\s*(for|if|while|switch)\s*\(/);
    if (!header) break;
    const parenthesis = offset + header[0].length - 1;
    const end = matchEnd(text.slice(parenthesis), '(', ')');
    if (end < 0) break;
    headers.push({ kind: header[1], text: text.slice(parenthesis + 1, parenthesis + end) });
    offset = parenthesis + end + 1;
  }
  return { headers, offset };
}

function readBanks(array, indexes, evaluateIndex, writes) {
  if (array.bytes !== 4 || array.shape.length !== indexes.length || array.shape.some(dimension => !dimension)) return null;
  const indexesByAxis = indexes.map(evaluateIndex);
  if (indexesByAxis.some(index => !index || index.base === null)) return null;
  const words = Array.from({ length: indexesByAxis[0].offsets.length }, (_, lane) => {
    let wordAddress = 0;
    for (const [axis, index] of indexesByAxis.entries()) {
      const coordinate = index.base + index.offsets[lane];
      if (coordinate < 0 || coordinate >= array.shape[axis]) return null;
      wordAddress = wordAddress * array.shape[axis] + coordinate;
    }
    return Number.isSafeInteger(wordAddress) ? wordAddress : null;
  });
  if (words.includes(null)) return null;
  const lanesByBank = Array.from({ length: 32 }, () => []);
  words.forEach((address, lane) => lanesByBank[address % 32].push({ address, lane }));
  const distinctByBank = lanesByBank.map(lanes => new Set(lanes.map(lane => lane.address)).size);
  return {
    lanesByBank,
    distinctByBank,
    conflict: Math.max(...distinctByBank),
    usedBanks: distinctByBank.filter(Boolean).length,
    aliasedWrite: writes && new Set(words).size < words.length,
    broadcast: !writes && new Set(words).size < words.length,
    lanes: words.length,
  };
}

function laneStride(indexes, evaluateIndex) {
  if (indexes.length !== 1) return null;
  const offsets = evaluateIndex(indexes[0])?.offsets;
  if (!offsets || offsets.length < 2) return null;
  const stride = offsets[1] - offsets[0];
  return offsets.every((offset, lane) => offset === offsets[0] + lane * stride) ? stride : null;
}

function findKernels(code) {
  const kernels = [];
  const pairs = new Map();
  const stack = [];
  for (const bracket of code.matchAll(/[(){}]/g)) {
    if ('({'.includes(bracket[0])) stack.push(bracket);
    else if (stack.at(-1)?.[0] === (bracket[0] === ')' ? '(' : '{')) pairs.set(stack.pop().index, bracket.index);
  }
  for (const qualifier of code.matchAll(/\b__global__\b/g)) {
    const declaration = code.slice(qualifier.index, qualifier.index + 1024);
    const signature = declaration.match(/^__global__\s+(?:__launch_bounds__\s*\([^()]*\)\s*)?(?:[\w:*&]+\s+)*([A-Za-z_]\w*)\s*\(/);
    if (!signature) continue;
    const parameterStart = qualifier.index + signature[0].length - 1;
    const parameterEnd = pairs.get(parameterStart);
    if (parameterEnd === undefined) continue;
    const opener = code.slice(parameterEnd + 1).match(/^\s*\{/);
    if (!opener) continue;
    const bodyStart = parameterEnd + opener[0].length + 1;
    const bodyEnd = pairs.get(bodyStart - 1);
    if (bodyEnd === undefined) continue;
    kernels.push({ name: signature[1], start: qualifier.index, bodyStart, bodyEnd, parameters: code.slice(parameterStart + 1, parameterEnd) });
  }
  return kernels;
}

export function analyzeCuda(source, { launch } = {}) {
  const stages = [];
  const warnings = [];
  const setup = { kernel: null, stages, warnings, preferredStageId: null, sharedBytes: null };
  // shortcut: the editor analyzes files up to 250,000 characters synchronously, use a worker and incremental parsing for larger sources.
  if (source.length > 250_000) {
    warnings.push('This file exceeds the 250,000-character limit for live analysis.');
    return setup;
  }
  const masked = source.replace(/\/\*[\s\S]*?(?:\*\/|$)|\/\/[^\r\n]*|"(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*'/g, blank);
  const code = masked.replace(/^[\t ]*#(?:\\\r?\n|[^\r\n])*/gm, blank);
  const kernels = findKernels(code);
  const kernel = kernels[0];
  if (!kernel) return setup;
  if (kernels.length > 1) warnings.push(`Showing ${kernel.name}, the first of ${kernels.length} CUDA kernels in this file.`);
  const macroBranches = /^[\t ]*#[\t ]*if(?:def|ndef)?\b/m.test(masked);
  if (macroBranches) warnings.push('Conditional compilation is unresolved. The graph shows source from each branch.');
  const shape = macroBranches ? null : blockShape(launch);
  const model = warpModel(shape);
  const base = { values: model.values, shared: new Map(), declared: new Set(), writes: new Set(), loop: false, conditional: false };
  const scopes = [base];
  const globals = new Set();
  let sharedBytes = 0;
  const lineStarts = [0, ...Array.from(source.matchAll(/\n/g), match => match.index + 1)];
  function lineOf(position) {
    let lower = 0;
    let upper = lineStarts.length;
    while (lower + 1 < upper) {
      const middle = (lower + upper) >>> 1;
      if (lineStarts[middle] > position) upper = middle;
      else lower = middle;
    }
    return lower + 1;
  }

  function valueOf(expression, scope) {
    return evaluate(expression, token => {
      if (/^(?:0[xX][\da-fA-F]+|0[0-7]*|[1-9]\d*)$/.test(token)) {
        const value = /^0[0-7]+$/.test(token) ? Number.parseInt(token, 8) : Number(token);
        return Number.isSafeInteger(value) ? model.uniform(value) : null;
      }
      return scope.values.get(token) ?? null;
    }, model.combine);
  }
  function bind(expression, scope) {
    const variable = expression.match(/^\s*((?:(?:const|constexpr|unsigned|signed|volatile)\s+)*(?:(?:int|auto|long|short|size_t|u?int\d+_t)\s+)+)?([A-Za-z_]\w*)\s*=(?!=)\s*([\s\S]+)$/);
    if (!variable) return;
    const [, declaration, name, initializer] = variable;
    if (declaration) scope.declared.add(name);
    if (!scope.declared.has(name)) scope.writes.add(name);
    scope.values.set(name, valueOf(initializer, scope));
  }

  function mutationName(expression) {
    const mutation = expression.match(/^\s*(?:([A-Za-z_]\w*)\s*(?:[-+]{2}|(?:[<>+*/%|&^-]{1,2})?=(?!=))|[-+]{2}\s*([A-Za-z_]\w*))/);
    return mutation?.[1] ?? mutation?.[2];
  }

  // Read preceding numeric definitions, and model scalar arguments as warp-uniform.
  const definitions = masked.slice(0, kernel.start).matchAll(/^\s*#\s*define[\t ]+(\w+)[\t ]+([^\r\n]+)|\b(?:constexpr|const)\s+(?:int|unsigned|size_t)\s+(\w+)\s*=\s*([^;]+);/gm);
  for (const definition of definitions) {
    const value = valueOf(definition[2] ?? definition[4], base);
    base.values.set(definition[1] ?? definition[3], value);
  }
  for (const parameter of kernel.parameters.split(',')) {
    const name = parameter.match(/([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)*$/)?.[1];
    if (!name) continue;
    if (/[*\[]/.test(parameter)) globals.add(name);
    else if (/\b(?:int|unsigned|long|short|size_t|u?int\d+_t)\b/.test(parameter) && !parameter.includes('&')) {
      const configured = launch?.parameters?.[name];
      base.values.set(name, model.uniform(Number.isSafeInteger(configured) ? configured : null));
    }
  }

  const sharedWrites = new Map();
  let lastBarrier;
  let clipped = false;
  function addStage(kind, title, expression, start, end, scope, details = {}) {
    const stage = {
      id: `${kind}-${start - kernel.bodyStart}`, kind, title, expression, order: stages.length,
      line: lineOf(start), endLine: lineOf(end), loop: scope.loop,
      conditional: scope.conditional, dependencies: [], ...details,
    };
    stages.push(stage);
    return stage;
  }

  function closeScope(scope, outer) {
    for (const name of scope.writes) {
      outer.values.delete(name);
      if (!outer.declared.has(name)) outer.writes.add(name);
    }
  }

  for (const fragment of fragments(code.slice(kernel.bodyStart, kernel.bodyEnd))) {
    if (stages.length >= stageLimit) {
      clipped = true;
      break;
    }
    const outer = scopes.at(-1);
    if (fragment.delimiter === '}') {
      if (scopes.length > 1) closeScope(scopes.pop(), scopes.at(-1));
      continue;
    }
    const { headers, offset } = controlPrefix(fragment.text);
    const nested = headers.length > 0 || fragment.delimiter === '{';
    const scope = nested ? {
      values: new Map(outer.values), shared: new Map(outer.shared), declared: new Set(), writes: new Set(),
      loop: outer.loop || headers.some(header => ['for', 'while'].includes(header.kind)),
      conditional: outer.conditional || headers.some(header => ['if', 'else', 'switch', 'while'].includes(header.kind)),
    } : outer;
    for (const header of headers) {
      if (header.kind !== 'for') continue;
      const [initial, , update] = header.text.split(';');
      bind(initial, scope);
      for (const part of (update ?? '').split(',')) {
        const name = mutationName(part);
        if (name && !scope.declared.has(name)) scope.writes.add(name);
      }
    }
    if (fragment.delimiter === '{') {
      scopes.push(scope);
      continue;
    }
    const statement = fragment.text.slice(offset).trim();
    const statementStart = kernel.bodyStart + fragment.start + offset + fragment.text.slice(offset).search(/\S/);
    const end = kernel.bodyStart + fragment.end;
    const indexValue = expression => valueOf(expression, scope);
    const declaration = statement.match(new RegExp(`^(extern\\s+)?__shared__\\s+((?:${word}\\s+)+)(${word})\\s*(?=\\[)`));
    if (declaration) {
      const dimensions = indexesAt(statement, declaration[0].length).indexes;
      const type = declaration[2].trim().replace(/\b(?:volatile|const|signed|unsigned)\s+/g, '');
      const array = {
        name: declaration[3], type, bytes: byteSizes.get(type),
        shape: dimensions.map(dimension => indexValue(dimension)?.base ?? null),
      };
      const size = array.shape.reduce((total, dimension) => total * dimension, array.bytes);
      array.footprint = !declaration[1] && Number.isSafeInteger(size) && size > 0 && array.shape.every(dimension => dimension > 0) ? size : null;
      sharedBytes = sharedBytes === null || array.footprint === null ? null : sharedBytes + array.footprint;
      scope.shared.set(array.name, array);
      continue;
    }

    const reads = [];
    const writes = [];
    for (const match of statement.matchAll(/\b([A-Za-z_]\w*)\s*(?=\[)/g)) {
      const array = scope.shared.get(match[1]);
      if (!array && !globals.has(match[1])) continue;
      if (stages.length + reads.length + writes.length >= stageLimit) {
        clipped = true;
        break;
      }
      const { indexes, end: accessEnd } = indexesAt(statement, match.index + match[0].length);
      if (indexes.length === 0) continue;
      const assignment = match.index === 0 && statement.slice(accessEnd).match(/^\s*(=|[+*%/|&^-]=)(?!=)/)?.[1];
      const access = { name: match[1], array, indexes, expression: statement.slice(match.index, accessEnd), offset: match.index };
      if (!assignment || assignment !== '=') reads.push(access);
      if (assignment) writes.push(access);
    }

    function memoryStage(access, writesMemory) {
      const { array, indexes, expression, name } = access;
      const space = array ? 'shared' : 'global';
      const action = writesMemory ? 'write' : 'read';
      const title = array ? `Shared ${action}` : writesMemory ? 'Global store' : 'Global load';
      const stage = addStage(`${space}-${action}`, title, expression, statementStart + access.offset, end, scope, {
        array: name, shape: array?.shape, footprint: array?.footprint,
        banks: array && shape ? readBanks(array, indexes, indexValue, writesMemory) : null,
        stride: !array && shape ? laneStride(indexes, indexValue) : null,
      });
      if (array && writesMemory) sharedWrites.set(array, stage);
      if (array && !writesMemory) {
        if (sharedWrites.has(array)) stage.dependencies.push(sharedWrites.get(array).id);
        if (lastBarrier && sharedWrites.get(array)?.order < lastBarrier.order) stage.dependencies.push(lastBarrier.id);
      }
      return stage;
    }

    const readStages = reads.map(access => memoryStage(access, false));
    const calledArithmetic = /\b(?:fmaxf?|fminf?|expf?|logf?|rsqrtf?|sqrtf?|fmaf?|fabsf?|powf?|__shfl\w*)\s*\(/.test(statement);
    const compoundAssignment = /(?:\+=|-=|\*=|\/=|%=)/.test(statement);
    let rhs = writes.length ? statement.split(/=(?!=)/).slice(1).join('=') : '';
    // Index arithmetic describes addressing; only the remaining operators describe elementwise math.
    for (const access of reads) rhs = rhs.replace(access.expression, 'value');
    const arithmetic = calledArithmetic || compoundAssignment || /[+*/%^-]|<<(?![<=])|>>(?![>=])/.test(rhs.replace(/(?:\d+[eEpP])[+-](?=\d)/g, '0'));
    const hasBarrier = /\b(?:__syncthreads(?:_(?:count|and|or))?|__syncwarp)\s*\(/.test(statement);
    let computeStage;
    if (arithmetic && !hasBarrier) {
      computeStage = addStage('compute', 'Compute', statement.replace(/\s+/g, ' '), statementStart, end, scope);
      computeStage.dependencies.push(...readStages.map(stage => stage.id));
    }
    if (hasBarrier) {
      const warp = /\b__syncwarp\s*\(/.test(statement);
      const barrier = addStage('barrier', warp ? 'Warp barrier' : 'Block barrier', statement, statementStart, end, scope, { warp });
      if (!warp) lastBarrier = barrier;
    }
    for (const access of writes) {
      const stage = memoryStage(access, true);
      stage.dependencies.push(...(computeStage ? [computeStage.id] : readStages.map(read => read.id)));
    }

    bind(statement, scope);
    if (!/^\s*(?:[A-Za-z_]\w*\s+)*[A-Za-z_]\w*\s*=(?!=)/.test(statement)) {
      const name = mutationName(statement);
      if (name) {
        scope.values.delete(name);
        if (!scope.declared.has(name)) scope.writes.add(name);
      }
    }
    if (nested) closeScope(scope, outer);
  }

  if (stages.length > stageLimit) {
    stages.length = stageLimit;
    clipped = true;
  }
  if (clipped) warnings.push(`Showing the first ${stageLimit} recognized stages.`);
  for (const stage of stages) {
    if (stage.banks?.aliasedWrite) warnings.push(`L${stage.line} · multiple modeled lanes write the same shared word.`);
    if (stage.banks?.conflict > 1) warnings.push(`L${stage.line} · potential ${stage.banks.conflict}-way shared bank conflict.`);
    if (stage.kind === 'barrier' && !stage.warp && stage.conditional) warnings.push(`L${stage.line} · block barrier appears inside a conditional region.`);
    if (Math.abs(stage.stride) > 1) warnings.push(`L${stage.line} · modeled global lane stride is ${Math.abs(stage.stride)} elements.`);
  }
  if (!shape && !macroBranches && stages.some(stage => stage.kind.endsWith('read') || stage.kind.endsWith('write'))) warnings.push('Configure a CUDA block size to model warp access patterns.');
  const preferred = stages.find(stage => stage.banks?.aliasedWrite || stage.banks?.conflict > 1 || Math.abs(stage.stride) > 1) ?? stages.find(stage => stage.kind === 'shared-read') ?? stages[0];
  return { ...setup, kernel: kernel.name, preferredStageId: preferred?.id ?? null, sharedBytes: macroBranches || clipped ? null : sharedBytes };
}
