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
  if (typeof text !== 'string' || text.length > 512) return null;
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
  const uniform = base => ({ base, offsets: lanes.map(() => 0), blockUniform: true, loopVariant: false });
  const values = new Map();
  for (const [axis, name] of ['x', 'y', 'z'].entries()) {
    values.set('blockIdx.' + name, uniform(null));
    values.set('gridDim.' + name, uniform(null));
    if (!shape) continue;
    const axisStep = shape.slice(0, axis).reduce((size, dimension) => size * dimension, 1);
    values.set('blockDim.' + name, uniform(shape[axis]));
    values.set('threadIdx.' + name, {
      base: 0, offsets: lanes.map(lane => Math.floor(lane / axisStep) % shape[axis]),
      blockUniform: shape[axis] === 1, loopVariant: false, threadAxis: axis,
    });
  }

  function combine(operator, left, right = uniform(0)) {
    if (!left || !right) return null;
    const base = integer(operator, left.base, right.base);
    const leftUniform = left.offsets.every(offset => offset === 0);
    const rightUniform = right.offsets.every(offset => offset === 0);
    const blockUniform = left.blockUniform && right.blockUniform;
    const loopVariant = left.loopVariant || right.loopVariant;
    if (leftUniform && rightUniform) return { ...uniform(base), blockUniform, loopVariant };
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
    return offsets.includes(null) ? null : { base, offsets, blockUniform, loopVariant };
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

function delimiterPairs(text) {
  const pairs = new Map();
  const stack = [];
  for (const bracket of text.matchAll(/[()[\]{}]/g)) {
    const order = '([{)]}'.indexOf(bracket[0]);
    if (order < 3) stack.push(bracket);
    else if (stack.at(-1)?.[0] === '([{'[order - 3]) pairs.set(stack.pop().index, bracket.index);
  }
  return pairs;
}

function* sourceStatements(text) {
  const pairs = delimiterPairs(text);
  const content = /\S/g;
  const keyword = /(for|while|if|switch)\s*\(/y;
  const doKeyword = /do\b/y;
  const elseKeyword = /\s*else\b/y;
  function nextContent(offset) {
    content.lastIndex = offset;
    return content.exec(text)?.index ?? text.length;
  }
  function headerAt(start) {
    keyword.lastIndex = start;
    const match = keyword.exec(text);
    if (!match) return null;
    const open = keyword.lastIndex - 1;
    const end = pairs.get(open);
    return end === undefined ? null : { kind: match[1], text: text.slice(open + 1, end), end };
  }
  function parse(offset, limit, depth) {
    const start = nextContent(offset);
    if (start >= limit || depth > 96) return null;
    if (text[start] === '{' && pairs.has(start)) return { kind: 'block', start, end: pairs.get(start) + 1 };
    const header = headerAt(start);
    if (header) {
      const body = parse(header.end + 1, limit, depth + 1);
      if (!body) return null;
      const node = { ...header, start, end: body.end, headerEnd: header.end, body };
      if (node.kind === 'if') {
        elseKeyword.lastIndex = body.end;
        const alternate = elseKeyword.exec(text);
        if (alternate) {
          const branch = parse(elseKeyword.lastIndex, limit, depth + 1);
          if (branch) {
            node.alternate = { kind: 'else', start: alternate.index, end: branch.end, body: branch };
            node.end = branch.end;
          }
        }
      }
      return node;
    }
    doKeyword.lastIndex = start;
    if (doKeyword.test(text)) {
      const body = parse(doKeyword.lastIndex, limit, depth + 1);
      const tail = body && headerAt(nextContent(body.end));
      if (tail?.kind === 'while') {
        const semicolon = nextContent(tail.end + 1);
        if (text[semicolon] === ';') return { kind: 'do-while', text: tail.text, start, end: semicolon + 1, body, headerEnd: tail.end };
      }
    }
    for (let end = start; end < limit; end++) {
      if (text[end] === ';') return { kind: 'statement', start, end: end + 1, text: text.slice(start, end).trimEnd() };
      end = pairs.get(end) ?? end;
    }
    return null;
  }
  function* walk(node, depth) {
    if (depth > 96) return;
    if (node.kind === 'statement') {
      yield { node, phase: 'statement' };
      return;
    }
    yield { node, phase: 'enter' };
    if (node.body) yield* walk(node.body, depth + 1);
    else {
      for (let offset = node.start + 1; offset < node.end - 1;) {
        const child = parse(offset, node.end - 1, depth + 1);
        if (!child) break;
        yield* walk(child, depth + 1);
        offset = child.end;
      }
    }
    yield { node, phase: 'leave' };
    if (node.alternate) yield* walk(node.alternate, depth);
  }
  yield* walk({ kind: 'block', start: -1, end: text.length + 1 }, 0);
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

function scalar(value) {
  return value?.blockUniform && !value.loopVariant ? value.base : null;
}

function predictIterations(variable, start, condition, update, indexValue, body, lastStart) {
  const predicate = condition.match(/^\s*([A-Za-z_]\w*)\s*(<=|>=|==|!=|<|>)\s*([^<>=!]+)$/);
  if (predicate?.[1] !== variable || start === null || /\b(?:break|return|goto|throw)\b/.test(body)) return null;
  const identifiers = /[A-Za-z_]\w*(?:\.[xyz]\b)?/g;
  const conditionNames = predicate[3].match(identifiers) ?? [];
  if (conditionNames.includes(variable)) return null;
  const bound = scalar(indexValue(predicate[3]));
  if (bound === null) return null;
  const controls = new Set([variable, ...conditionNames]);
  let step;
  let positiveStep;
  if (new RegExp(`^(?:\\+\\+\\s*${variable}|${variable}\\s*\\+\\+)$`).test(update)) {
    step = value => value + 1;
    positiveStep = 1;
  }
  else if (new RegExp(`^(?:--\\s*${variable}|${variable}\\s*--)$`).test(update)) step = value => value - 1;
  else {
    const operation = update.match(new RegExp(`^${variable}\\s*(<<|>>|[+*/%-])=\\s*(.+)$`)) ??
      update.match(new RegExp(`^${variable}\\s*=\\s*${variable}\\s*(<<|>>|[+*/%-])\\s*(.+)$`));
    if (!operation) return null;
    const operandNames = operation[2].match(identifiers) ?? [];
    if (operandNames.includes(variable)) return null;
    const operand = scalar(indexValue(operation[2]));
    if (operand === null) return null;
    for (const name of operandNames) controls.add(name);
    if (operation[1] === '+' && operand > 0) positiveStep = operand;
    if (operation[1] === '<<' || operation[1] === '>>') {
      if (operand < 0 || operand > 30) return null;
      step = value => value < 0 ? null : integer(operation[1] === '<<' ? '*' : '/', value, 2 ** operand);
    } else step = value => integer(operation[1], value, operand);
  }
  for (const name of controls) {
    if (name.includes('.')) continue;
    const mutation = new RegExp(`(?:\\b${name}\\s*(?:[-+]{2}|(?:[<>+*/%|&^-]{1,2})?=(?!=))|(?:[-+]{2}|&(?!&))\\s*${name}\\b)`);
    if (mutation.test(body)) return null;
  }
  const tests = {
    '<': value => value < bound, '<=': value => value <= bound, '>': value => value > bound,
    '>=': value => value >= bound, '==': value => value === bound, '!=': value => value !== bound,
  };
  const passes = tests[predicate[2]];
  const values = [];
  let count = 0;
  let value = start;
  while (passes(value)) {
    if (count >= 4096) return null;
    if (values.length < 24) values.push(value);
    count++;
    const next = step(value);
    if (next === null || next === value || next < -2147483648 || next > 2147483647) return null;
    value = next;
  }
  if (lastStart !== null) {
    if (!positiveStep || !['<', '<='].includes(predicate[2])) return null;
    const lastCount = predicate[2] === '<' ? Math.ceil((bound - lastStart) / positiveStep) : Math.floor((bound - lastStart) / positiveStep) + 1;
    if (Math.max(0, lastCount) !== count || lastStart + count * positiveStep > 2147483647) return null;
  }
  return { count, values, valuesLane: lastStart === null ? null : 0 };
}

function findKernels(code) {
  const kernels = [];
  const pairs = delimiterPairs(code);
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
  const base = { values: model.values, shared: new Map(), declared: new Set(), writes: new Set(), loops: [], guards: [] };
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
    if (!variable) return null;
    const [, declaration, name, initializer] = variable;
    if (declaration) scope.declared.add(name);
    if (!scope.declared.has(name)) scope.writes.add(name);
    scope.values.set(name, valueOf(initializer, scope));
    return name;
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
  let lastSharedWrite;
  let clipped = false;
  function addStage(kind, title, expression, start, end, scope, details = {}) {
    const line = lineOf(start);
    const loopPath = scope.loops.map(loop => loop.id);
    const stage = {
      id: `${kind}-${start - kernel.bodyStart}`, kind, title, expression, order: stages.length,
      line, column: start - lineStarts[line - 1] + 1, endLine: lineOf(end),
      loop: loopPath.length > 0, loopId: loopPath.at(-1) ?? null, loopDepth: loopPath.length, loopPath,
      conditional: scope.guards.length > 0, dependencies: [], ...details,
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

  const body = code.slice(kernel.bodyStart, kernel.bodyEnd);
  for (const { node, phase } of sourceStatements(body)) {
    if (stages.length >= stageLimit) {
      clipped = true;
      break;
    }
    const outer = scopes.at(-1);
    if (phase === 'leave') {
      if (outer.loopStage) {
        const loop = outer.loopStage;
        const children = stages.slice(loop.order + 1);
        loop.loopInfo.stageCount = children.filter(stage => stage.kind !== 'loop').length;
        const computes = children.filter(stage => stage.kind === 'compute' && stage.loopId === loop.id);
        const guard = computes[0]?.activeGuard;
        const stopsPass = /\bcontinue\b/.test(body.slice(node.body.start, node.body.end));
        if (guard && !stopsPass && loop.loopInfo.values && loop.loopInfo.valuesLane === null && computes.every(stage => stage.activeGuard === guard)) {
          const axisSize = shape[guard.axis];
          const parallelAxes = shape.reduce((count, size) => count * size, 1) / axisSize;
          loop.loopInfo.activeThreads = loop.loopInfo.values.map(value => Math.max(0, Math.min(axisSize, value)) * parallelAxes);
          loop.loopInfo.activeThreadsKind = 'compute';
        }
        const shared = children.find(stage => stage.shape?.length === 2 && stage.loopId === loop.id);
        if (loop.loopInfo.activeThreads && loop.loopInfo.activeThreads.some((count, index, counts) => index > 0 && count < counts[index - 1])) {
          const statistic = computes.every(stage => stage.statistic === computes[0].statistic) ? computes[0].statistic : null;
          const reduction = { maximum: 'Reduce partial maxima', minimum: 'Reduce partial minima', sum: 'Reduce partial sums' };
          loop.title = reduction[statistic] ?? 'Shrink active threads each round';
          const synchronizes = children.some(stage => stage.kind === 'barrier' && !stage.warp && stage.loopId === loop.id && !stage.conditional);
          loop.summary = `The ${loop.loopInfo.variable} gets smaller each round, so fewer threads combine partial values.${synchronizes ? ' The entire block still waits at the barrier each round.' : ''}`;
        } else if (shared && loop.loopInfo.count !== null) {
          const loadsTile = children.some(stage => stage.kind === 'shared-write' && stage.array === shared.array);
          loop.title = loadsTile ? `Load ${shared.array} in passes` : `Read ${shared.array} in passes`;
          loop.summary = `Each thread advances ${loop.loopInfo.variable} across ${loop.loopInfo.count} sequential offsets while lanes work in parallel within each pass.`;
        } else if (computes.length === 1) {
          const sweep = {
            'Update the running maximum': 'Scan for a maximum',
            'Update the running minimum': 'Scan for a minimum',
            'Add to the exponential sum': 'Sum the exponentials',
            'Normalize the exponentiated value': 'Write normalized values',
          };
          loop.title = sweep[computes[0].title] ?? loop.title;
        }
      }
      closeScope(scopes.pop(), scopes.at(-1));
      continue;
    }
    if (phase === 'enter') {
      const scope = {
        values: new Map(outer.values), shared: new Map(outer.shared), declared: new Set(), writes: new Set(),
        loops: outer.loops, guards: outer.guards,
      };
      if (['for', 'while', 'do-while'].includes(node.kind)) {
        const [initial, condition, update] = node.kind === 'for' ? node.text.split(';').map(part => part.trim()) : ['', node.text, ''];
        const initialVariable = bind(initial, scope);
        const variable = update ? mutationName(update) : initialVariable;
        const startValue = scope.values.get(variable);
        const first = scalar(startValue);
        const axis = shape && !startValue?.loopVariant ? startValue?.threadAxis : null;
        const variesByAxis = first === null && Number.isInteger(axis);
        const loopBody = body.slice(node.body.start, node.body.end);
        const prediction = variable && condition && update && !macroBranches
          ? predictIterations(variable, variesByAxis ? startValue.base : first, condition, update,
            expression => valueOf(expression, scope), loopBody, variesByAxis ? shape[axis] - 1 : null)
          : null;
        for (const part of (update ?? '').split(',')) {
          const name = mutationName(part);
          if (name && !scope.declared.has(name)) scope.writes.add(name);
        }
        const mutations = /\b([A-Za-z_]\w*)\s*(?:[-+]{2}|(?:[<>+*/%|&^-]{1,2})?=(?!=))|[-+]{2}\s*([A-Za-z_]\w*)/g;
        const mutated = [variable, ...Array.from(loopBody.matchAll(mutations), match => match[1] ?? match[2])];
        for (const name of mutated) {
          const value = scope.values.get(name);
          if (value) scope.values.set(name, { ...value, loopVariant: true });
        }
        const start = kernel.bodyStart + node.start;
        const end = kernel.bodyStart + node.end - 1;
        const header = node.kind === 'do-while' ? `do { … } while (${node.text})` : body.slice(node.start, node.headerEnd + 1);
        const loopInfo = {
          kind: node.kind, header: header.replace(/\s+/g, ' '), variable: variable ?? null,
          count: prediction?.count ?? null, values: prediction?.values ?? null, valuesLane: prediction?.valuesLane ?? null,
          activeThreads: null, stageCount: 0,
          bodyLine: lineOf(kernel.bodyStart + node.body.start), bodyEndLine: lineOf(kernel.bodyStart + node.body.end - 1), endLine: lineOf(end),
        };
        const title = node.kind === 'for' && variable ? `Repeat over ${variable}` : node.kind === 'do-while' ? 'Repeat after each condition check' : 'Repeat while condition holds';
        const summary = prediction
          ? `Each thread advances ${variable} through ${prediction.count} sequential ${prediction.count === 1 ? 'iteration' : 'iterations'} under the modeled launch configuration.${prediction.valuesLane === 0 ? ' The starting index varies by thread.' : ''}`
          : 'Threads repeat the body in order. The analyzer could not resolve a single trip count from the bounds and updates.';
        scope.loopStage = addStage('loop', title, loopInfo.header, start, end, outer, { summary, loopInfo });
        scope.loops = [...outer.loops, scope.loopStage];
      }
      if (['if', 'else', 'switch', 'while'].includes(node.kind)) {
        const predicate = node.text?.match(/^\s*([A-Za-z_]\w*(?:\.[xyz])?)\s*<\s*([A-Za-z_]\w*)\s*$/);
        const axis = predicate && scope.values.get(predicate[1])?.threadAxis;
        const guard = Number.isInteger(axis) ? { axis, bound: predicate[2] } : null;
        scope.guards = [...outer.guards, guard];
      }
      scopes.push(scope);
      continue;
    }
    const scope = outer;
    const statement = node.text;
    const statementStart = kernel.bodyStart + node.start;
    const end = kernel.bodyStart + node.end - 1;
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

    const comparison = statement.match(/\b(?:fmaxf?|fminf?)\s*\(/)?.[0];
    const accumulator = writes.find(access => access.array && access.indexes.length === 1);
    const ownIndex = accumulator?.indexes[0];
    const partner = accumulator && reads.find(access => access.array === accumulator.array &&
      access.indexes.length === 1 && access.indexes[0].startsWith(ownIndex) && /^\s*\+/.test(access.indexes[0].slice(ownIndex.length)));
    const own = partner && reads.find(access => access.array === accumulator.array && access.indexes[0] === ownIndex);
    const sharedFormula = own && partner && reads.length === 2
      ? statement.slice(accumulator.expression.length).trim().replace(own.expression, 'partial').replace(partner.expression, 'partial')
      : '';
    const statistic = /^=\s*fmaxf?\s*\(\s*partial\s*,\s*partial\s*\)$/.test(sharedFormula) ? 'maximum'
      : /^=\s*fminf?\s*\(\s*partial\s*,\s*partial\s*\)$/.test(sharedFormula) ? 'minimum'
        : /^\+=\s*partial$/.test(sharedFormula) ? 'sum' : null;
    const scalarAssignment = statement.match(/^(?:[A-Za-z_]\w*\s+)*([A-Za-z_]\w*)\s*=(?!=)\s*([\s\S]+)$/);

    function memoryStage(access, writesMemory) {
      const { array, indexes, expression, name } = access;
      const space = array ? 'shared' : 'global';
      const action = writesMemory ? 'write' : 'read';
      const reached = shape && !scope.loops.some(loop => loop.loopInfo.count === 0);
      const banks = array && reached ? readBanks(array, indexes, indexValue, writesMemory) : null;
      const stride = !array && reached ? laneStride(indexes, indexValue) : null;
      const statementVerb = writesMemory ? 'Store' : 'Load';
      let title = array ? writesMemory ? `Write to ${name}` : `Read from ${name}` : `${statementVerb} ${name} values`;
      let summary = array
        ? `${writesMemory ? 'Write' : 'Read'} ${expression} in the block’s shared memory.`
        : `${statementVerb} ${expression} in global memory.`;
      if (array && indexes.length === 2) {
        const varies = indexes.map(index => indexValue(index)?.offsets.some(offset => offset !== 0) ?? null);
        const direction = varies[0] === true && varies[1] === false ? 'column' : varies[0] === false && varies[1] === true ? 'row' : null;
        if (direction) {
          title = `${writesMemory ? 'Write' : 'Read'} a ${direction} of ${name}`;
          summary = `Neighboring lanes ${action} along a ${direction} of the shared array ${name} in the modeled warp.`;
        }
      } else if (statistic && access.array === accumulator.array) {
        const role = !writesMemory && access === own ? 'own' : !writesMemory && access === partner ? 'partner' : null;
        if (role) {
          const index = indexValue(indexes[0])?.base;
          const ownBase = indexValue(ownIndex)?.base;
          title = `Read ${role} ${statistic}`;
          summary = role === 'own' ? `Each participating thread reads its running ${statistic} from ${name}.` :
            `Each participating thread reads a partner’s ${statistic} from ${name}${Number.isSafeInteger(index) && Number.isSafeInteger(ownBase) ? ` ${index - ownBase} entries away in the first modeled round` : ''}.`;
          if (Number.isSafeInteger(index)) summary += ` Lane 0 reads ${name}[${index}] in this round.`;
        } else if (writesMemory) {
          title = `Store combined ${statistic}`;
          summary = `Write the combined ${statistic} back to the current thread’s position in ${name} for the next round.`;
        }
      } else if (array && writesMemory) {
        const storedValue = statement.slice(access.offset + expression.length).match(/^\s*=\s*([A-Za-z_]\w*)\s*$/)?.[1];
        if (storedValue) {
          title = `Store ${storedValue} in ${name}`;
          summary = `Write each participating thread’s ${storedValue} into shared memory at ${expression}.`;
        }
      } else if (array && scalarAssignment?.[2] === expression) {
        const destination = scalarAssignment[1];
        title = `Read ${expression.length > 24 ? name : expression} into ${destination}`;
        summary = `Set ${destination} from shared memory at ${expression}.`;
        if (banks?.broadcast && banks.usedBanks === 1) summary += ' Lanes in the modeled warp read the same element.';
      } else if (array && banks?.broadcast && banks.usedBanks === 1) {
        title = `Read a common value from ${name}`;
        summary = `Lanes in the modeled warp read the same shared element at ${expression}.`;
      } else if (!array && Math.abs(stride) === 1) {
        title = `${statementVerb} adjacent ${name} values`;
        const columnRead = reads.find(read => read.array?.shape.length === 2 && read.indexes.length === 2 &&
          indexValue(read.indexes[0])?.offsets.some(Boolean) && indexValue(read.indexes[1])?.offsets.every(offset => offset === 0));
        summary = writesMemory && columnRead
          ? `Write elements read down a column of ${columnRead.name} into adjacent global locations in ${name}.`
          : `Neighboring lanes ${writesMemory ? 'store' : 'load'} adjacent ${name} elements in the modeled warp.`;
      } else if (!array && Math.abs(stride) > 1) {
        title = `${statementVerb} strided ${name} values`;
        summary = `Neighboring lanes access ${name} elements ${Math.abs(stride)} positions apart in the modeled warp.`;
      }
      const start = statementStart + access.offset;
      const operandEnd = start + expression.length;
      const operandEndLine = lineOf(operandEnd);
      const stage = addStage(`${space}-${action}`, title, expression, statementStart + access.offset, end, scope, {
        summary, array: name, shape: array?.shape, footprint: array?.footprint, banks, stride,
        operandEndLine, operandEndColumn: operandEnd - lineStarts[operandEndLine - 1] + 1,
      });
      if (array && writesMemory) {
        sharedWrites.set(array, stage);
        lastSharedWrite = stage;
      }
      if (array && !writesMemory) {
        if (sharedWrites.has(array)) stage.dependencies.push(sharedWrites.get(array).id);
        if (lastBarrier && sharedWrites.get(array)?.order < lastBarrier.order) stage.dependencies.push(lastBarrier.id);
      }
      return stage;
    }

    const readStages = reads.map(access => memoryStage(access, false));
    const calledArithmetic = statement.match(/\b(fmaxf?|fminf?|expf?|logf?|rsqrtf?|sqrtf?|fmaf?|fabsf?|powf?|__shfl\w*)\s*\(/)?.[1];
    const compoundAssignment = /(?:\+=|-=|\*=|\/=|%=)/.test(statement);
    const target = statement.match(/^\s*(?:float|double|half|__half)?\s*([A-Za-z_]\w*)\s*=(?!=)\s*(.+)$/s);
    const valueArithmetic = target && (reads.length || /^(?:float|double|half|__half)\s/.test(statement) ||
      (scope.loops.length && new RegExp(`\\b${target[1]}\\b`).test(target[2])));
    const infinity = target?.[2].trim().match(/^([+-]?)\s*CUDART_INF(?:_F)?$/);
    let rhs = writes.length ? statement.split(/=(?!=)/).slice(1).join('=') : valueArithmetic ? target[2] : '';
    // Index arithmetic describes addressing; only the remaining operators describe elementwise math.
    for (const access of reads) rhs = rhs.replace(access.expression, 'value');
    const arithmetic = infinity || calledArithmetic || compoundAssignment || /[+*/%^-]|<<(?![<=])|>>(?![>=])/.test(rhs.replace(/(?:\d+[eEpP])[+-](?=\d)/g, '0'));
    const hasBarrier = /\b(?:__syncthreads(?:_(?:count|and|or))?|__syncwarp)\s*\(/.test(statement);
    let computeStage;
    if (arithmetic && !hasBarrier) {
      const exponential = /\bexpf?\s*\(/.test(statement);
      const destination = writes[0]?.name ?? target?.[1] ?? mutationName(statement);
      const initializes = target && /^(?:float|double|half|__half)\s/.test(statement);
      const verb = initializes ? 'Initialize' : 'Update';
      let title = destination ? `${verb} ${destination}` : calledArithmetic ? `Evaluate ${calledArithmetic}()` : 'Apply compound assignment';
      let summary = 'Evaluate the arithmetic in this statement for each participating thread.';
      if (infinity) {
        title = `${verb} ${destination} to ${infinity[1] === '-' ? '−∞' : '∞'}`;
        summary = `Set ${destination} to ${infinity[1] === '-' ? 'negative' : 'positive'} infinity in each participating thread.`;
      } else if (statistic) {
        title = statistic === 'sum' ? 'Add the two partial sums' : statistic === 'maximum' ? 'Keep the larger partial maximum' : 'Keep the smaller partial minimum';
        summary = statistic === 'sum' ? 'Add the current thread’s partial sum to its partner’s partial sum.' : `Compare the current thread’s running ${statistic} with its partner’s value and keep the ${statistic}.`;
      } else if (exponential) {
        const expStart = rhs.match(/^\s*expf?\s*\(/)?.[0].length;
        const expEnd = expStart === undefined ? -1 : matchEnd(rhs.slice(expStart - 1), '(', ')');
        const divides = expEnd !== -1 && /^\s*\//.test(rhs.slice(expStart + expEnd));
        const accumulates = /\+=\s*expf?\s*\(/.test(statement);
        title = divides ? 'Normalize the exponentiated value' : accumulates ? 'Add to the exponential sum' : 'Evaluate the exponential';
        summary = divides ? 'Evaluate the exponential and divide by the denominator in this statement.' : accumulates ? 'Evaluate the exponential and accumulate it in the running result.' : 'Evaluate the exponential for the current input.';
      } else if (comparison) {
        title = comparison.startsWith('fmax') ? 'Update the running maximum' : 'Update the running minimum';
      } else if (rhs.includes('*') && rhs.includes('+')) {
        title = 'Multiply and add values';
      } else if (compoundAssignment && /\+=/.test(statement)) {
        title = 'Accumulate a running total';
      }
      const guard = scope.guards.length === 1 ? scope.guards[0] : null;
      const activeGuard = guard && guard.bound === scope.loops.at(-1)?.loopInfo.variable ? guard : null;
      computeStage = addStage('compute', title, statement.replace(/\s+/g, ' '), statementStart, end, scope, { summary, activeGuard, statistic });
      computeStage.dependencies.push(...readStages.map(stage => stage.id));
    }
    if (hasBarrier) {
      const warp = /\b__syncwarp\s*\(/.test(statement);
      const recentWrite = lastSharedWrite && (!lastBarrier || lastSharedWrite.order > lastBarrier.order) ? lastSharedWrite : null;
      const title = warp ? 'Wait for participating warp lanes' : recentWrite ? `Wait for ${recentWrite.array} writes` : 'Wait for the entire block';
      const summary = warp ? 'Synchronize the warp lanes selected by the mask.' : recentWrite
        ? `All block threads rendezvous before continuing, making earlier writes to ${recentWrite.array} visible across the block.`
        : 'All block threads rendezvous here before proceeding to the next stage.';
      const barrier = addStage('barrier', title, statement, statementStart, end, scope, { warp, summary });
      if (recentWrite) barrier.dependencies.push(recentWrite.id);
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
