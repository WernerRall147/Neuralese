/*
 * Neuralese in the browser: strict JSON, probability transcripts and logprob requests.
 *
 * This is a port of neuralese/analysis.py (parse_json), neuralese/lab/transcript.py
 * (normalize, analyze, superposition) and neuralese/lab/client.py (build_request, fetch).
 * The two implementations must agree: tests/test_site.py runs this file in Node and
 * compares its output with the Python package, so change them together.
 *
 * It is a classic script rather than a module, so it runs unchanged in browsers and in
 * Node's vm for the tests. It touches no DOM and stores nothing.
 */
(function (root) {
  'use strict';

  const LN2 = Math.log(2);
  const MAX_DEPTH = 64;
  const MAX_STEPS = 100000;
  const MAX_ALTERNATIVES = 100;
  const MAX_RESPONSE_BYTES = 32 * 1024 * 1024;
  const FETCH_FORMAT = 'neuralese-fetch/1';
  // OpenAI reports -9999.0 when a sampled token falls outside the top 20.
  const SENTINEL_LOGPROB = -9999.0;
  const STYLES = ['openai-chat', 'ollama-generate'];
  const DEFAULT_BASE_URLS = {
    'openai-chat': 'http://127.0.0.1:11434/v1',
    'ollama-generate': 'http://127.0.0.1:11434',
  };
  const DEFAULT_MODEL = 'smollm2:135m';
  const LIMITATIONS = [
    'Logprobs describe the output distribution only; hidden states are not exposed.',
    'Entropy is a lower bound computed from the visible top-k alternatives.',
    'A transcript shows competing continuations, not reasons or intent.',
  ];
  const CRASH_HINT = " Hint: Ollama's model runner crashed. This has been seen on both its GPU " +
    'and CPU runners; retrying usually works. If it persists, run `ollama stop <model>` and retry.';

  class InvalidMessage extends Error {
    constructor(message) {
      super(message);
      this.name = 'InvalidMessage';
    }
  }

  class FetchError extends Error {
    constructor(message) {
      super(message);
      this.name = 'FetchError';
    }
  }

  const isObject = value => value !== null && typeof value === 'object' && !Array.isArray(value);
  const has = (object, key) => Object.prototype.hasOwnProperty.call(object, key);
  // Like Python's dict.get: missing keys and inherited properties read as undefined.
  const get = (object, key) => (has(object, key) ? object[key] : undefined);
  const missing = value => value === undefined || value === null;
  const sum = values => values.reduce((total, value) => total + value, 0);
  const isNumber = value => typeof value === 'number' && Number.isFinite(value);

  // ---------------------------------------------------------------- strict JSON

  const NUMBER = /-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?/y;
  const HEX4 = /^[0-9a-fA-F]{4}$/;
  const SIMPLE_ESCAPES = '"\\/bfnrt';
  const LITERALS = [['true', true], ['false', false], ['null', null]];
  // Python's default limit for int(str), which json.loads applies to integer literals.
  const MAX_INT_DIGITS = 4300;
  const ARRAY_INDEX = /^(?:0|[1-9][0-9]*)$/;

  // Python keeps three things JavaScript loses: dict key order (JavaScript lists keys such as
  // "2" first), exact integers, and the difference between 65 and 65.0. parseJson returns
  // integers beyond 2^53 as BigInt and records the other two here, for stringify and the
  // transcript parsers below.
  const KEY_ORDER = new WeakMap();  // object -> its keys in source order, when JavaScript reorders them
  const FLOAT_SLOTS = new WeakMap();  // array or object -> indices or keys of whole-number floats
  const keysOf = object => KEY_ORDER.get(object) || Object.keys(object);
  const isFloat = (container, slot) => Boolean(FLOAT_SLOTS.get(container)?.has(slot));

  function markFloat(container, slot) {
    if (!FLOAT_SLOTS.has(container)) FLOAT_SLOTS.set(container, new Set());
    FLOAT_SLOTS.get(container).add(slot);
  }

  /** Parse untrusted JSON like analysis.parse_json: no duplicate keys, finite numbers,
   * at most 64 levels of nesting. */
  function parseJson(text) {
    if (typeof text !== 'string') throw new InvalidMessage('Invalid JSON: expected text');
    let i = 0;
    let floatLiteral = false;  // Whether the last number read had a fraction or an exponent.
    const n = text.length;
    const fail = what => {
      throw new InvalidMessage(`Invalid JSON: ${what} at character ${i}`);
    };
    const space = () => {
      while (i < n) {
        const c = text.charCodeAt(i);
        if (c !== 32 && c !== 9 && c !== 10 && c !== 13) break;
        i += 1;
      }
    };
    const string = () => {
      const start = i;
      let escaped = false;
      i += 1;
      for (;;) {
        if (i >= n) fail('unterminated string');
        const c = text.charCodeAt(i);
        if (c === 34) break;
        if (c < 32) fail('control character in string');
        if (c === 92) {
          const e = text.charAt(i + 1);
          if (e === 'u') {
            if (!HEX4.test(text.slice(i + 2, i + 6))) fail('invalid \\u escape');
            i += 6;
          } else if (e !== '' && SIMPLE_ESCAPES.includes(e)) {
            i += 2;
          } else {
            fail('invalid escape');
          }
          escaped = true;
        } else {
          i += 1;
        }
      }
      i += 1;
      // The literal has been validated, so the built-in parser only decodes escapes.
      return escaped ? JSON.parse(text.slice(start, i)) : text.slice(start + 1, i - 1);
    };
    const number = () => {
      NUMBER.lastIndex = i;
      const match = NUMBER.exec(text);
      if (!match) fail('invalid number');
      const literal = match[0];
      floatLiteral = /[.eE]/.test(literal);
      let value = Number(literal);
      if (floatLiteral) {
        if (!Number.isFinite(value)) throw new InvalidMessage('JSON numbers must be finite');
      } else if (!Number.isSafeInteger(value)) {
        if (literal.replace('-', '').length > MAX_INT_DIGITS) fail(`integer longer than ${MAX_INT_DIGITS} digits`);
        value = BigInt(literal);
      }
      i += literal.length;
      return value;
    };
    const value = depth => {
      if (depth > MAX_DEPTH) throw new InvalidMessage(`JSON nesting exceeds ${MAX_DEPTH} levels`);
      space();
      const c = text.charAt(i);
      if (c === '{') {
        i += 1;
        const object = {};
        const keys = new Set();
        let reordered = false;
        space();
        if (text.charAt(i) === '}') {
          i += 1;
          return object;
        }
        for (;;) {
          space();
          if (text.charAt(i) !== '"') fail('expected a string key');
          const key = string();
          if (keys.has(key)) throw new InvalidMessage(`Duplicate JSON key: ${key}`);
          keys.add(key);
          reordered = reordered || ARRAY_INDEX.test(key);
          space();
          if (text.charAt(i) !== ':') fail("expected ':'");
          i += 1;
          const item = value(depth + 1);
          if (typeof item === 'number' && floatLiteral && Number.isInteger(item)) markFloat(object, key);
          // defineProperty keeps a key such as "__proto__" an ordinary own property.
          Object.defineProperty(object, key, {
            value: item, writable: true, enumerable: true, configurable: true,
          });
          space();
          if (text.charAt(i) === ',') {
            i += 1;
          } else if (text.charAt(i) === '}') {
            i += 1;
            if (reordered) KEY_ORDER.set(object, [...keys]);
            return object;
          } else {
            fail("expected ',' or '}'");
          }
        }
      }
      if (c === '[') {
        i += 1;
        const array = [];
        space();
        if (text.charAt(i) === ']') {
          i += 1;
          return array;
        }
        for (;;) {
          const item = value(depth + 1);
          if (typeof item === 'number' && floatLiteral && Number.isInteger(item)) markFloat(array, array.length);
          array.push(item);
          space();
          if (text.charAt(i) === ',') {
            i += 1;
          } else if (text.charAt(i) === ']') {
            i += 1;
            return array;
          } else {
            fail("expected ',' or ']'");
          }
        }
      }
      if (c === '"') return string();
      if (c === '-' || (c >= '0' && c <= '9')) return number();
      for (const [word, result] of LITERALS) {
        if (text.startsWith(word, i)) {
          i += word.length;
          return result;
        }
      }
      return fail(c === '' ? 'unexpected end of input' : `unexpected character ${JSON.stringify(c)}`);
    };
    const result = value(0);
    space();
    if (i < n) fail('extra data');
    return result;
  }

  /** Write JSON like json.dumps on what parse_json returned: keys keep their source order,
   * large integers stay exact and whole-number floats keep their ".0". Use it, not
   * JSON.stringify, for anything that came from parseJson. */
  function stringify(value, indent = 0) {
    const write = (item, depth, float) => {
      if (typeof item === 'bigint') return String(item);
      if (typeof item === 'number') {
        if (!Number.isFinite(item)) return 'null';
        const text = String(item);
        return float && /^-?[0-9]+$/.test(text) ? `${text}.0` : text;
      }
      if (item === null || typeof item !== 'object') return JSON.stringify(item) ?? 'null';
      const array = Array.isArray(item);
      const parts = array
        ? Array.from(item, (child, k) => write(child, depth + 1, isFloat(item, k)))
        : keysOf(item).filter(key => item[key] !== undefined && typeof item[key] !== 'function')
          .map(key => `${JSON.stringify(key)}${indent ? ': ' : ':'}${write(item[key], depth + 1, isFloat(item, key))}`);
      const [open, close] = array ? '[]' : '{}';
      if (!parts.length) return open + close;
      const inner = indent ? `\n${' '.repeat(indent * (depth + 1))}` : '';
      const outer = indent ? `\n${' '.repeat(indent * depth)}` : '';
      return open + inner + parts.join(`,${inner}`) + outer + close;
    };
    return write(value, 0, false);
  }

  // ------------------------------------------------------- probability transcripts

  function asText(value, where) {
    if (typeof value !== 'string') throw new InvalidMessage(`${where} must be a string`);
    return value;
  }

  function asLogprob(value, where) {
    if (typeof value === 'bigint') {
      // Python's float() rounds a large integer the same way and refuses one beyond a double.
      value = Number(value);
      if (!Number.isFinite(value)) throw new InvalidMessage(`${where} is out of range`);
    }
    if (!isNumber(value)) throw new InvalidMessage(`${where} must be a finite number`);
    if (value > 1e-3) throw new InvalidMessage(`${where} must be a log-probability (<= 0)`);
    // Anything below the sentinel is equally "effectively impossible or unreported".
    return Math.max(Math.min(value, 0), SENTINEL_LOGPROB);
  }

  function asBytes(value, where) {
    if (missing(value)) return null;
    // Integers only, as in Python: a float such as 65.0 is not a byte value.
    if (!Array.isArray(value) || value.some((b, k) =>
      typeof b !== 'number' || !Number.isInteger(b) || isFloat(value, k) || b < 0 || b > 255)) {
      throw new InvalidMessage(`${where} must be a list of byte values`);
    }
    return value;
  }

  function alternatives(items, where) {
    if (missing(items)) return [];
    if (!Array.isArray(items) || items.length > MAX_ALTERNATIVES) {
      throw new InvalidMessage(`${where} must be a list of at most ${MAX_ALTERNATIVES} entries`);
    }
    const top = items.map((item, index) => {
      if (!isObject(item)) throw new InvalidMessage(`${where}[${index}] must be an object`);
      return {
        token: asText(get(item, 'token'), `${where}[${index}].token`),
        logprob: asLogprob(get(item, 'logprob'), `${where}[${index}].logprob`),
      };
    });
    return top.sort((a, b) => b.logprob - a.logprob);  // Stable, like Python's sorted().
  }

  function entries(list, where) {
    if (!Array.isArray(list) || list.length > MAX_STEPS) {
      throw new InvalidMessage(`${where} must be a list of at most ${MAX_STEPS} entries`);
    }
    return list.map((entry, index) => {
      const place = `${where}[${index}]`;
      if (!isObject(entry)) throw new InvalidMessage(`${place} must be an object`);
      return {
        token: asText(get(entry, 'token'), `${place}.token`),
        logprob: asLogprob(get(entry, 'logprob'), `${place}.logprob`),
        bytes: asBytes(get(entry, 'bytes'), `${place}.bytes`),
        top: alternatives(get(entry, 'top_logprobs'), `${place}.top_logprobs`),
      };
    });
  }

  function legacy(logprobs) {
    const tokens = get(logprobs, 'tokens');
    const values = get(logprobs, 'token_logprobs');
    let tops = get(logprobs, 'top_logprobs');
    if (missing(tops) && Array.isArray(tokens)) tops = new Array(tokens.length).fill(null);
    if (![tokens, values, tops].every(Array.isArray) ||
        !(tokens.length === values.length && values.length === tops.length && tops.length <= MAX_STEPS)) {
      throw new InvalidMessage('Legacy logprobs need equal-length tokens and token_logprobs');
    }
    const steps = [];
    tokens.forEach((token, index) => {
      const value = values[index];
      const top = tops[index];
      if (value === null) return;  // Echoed prompt tokens have no prediction.
      if (top !== null && !isObject(top)) {
        throw new InvalidMessage(`top_logprobs[${index}] must be an object`);
      }
      steps.push({
        token: asText(token, `tokens[${index}]`),
        logprob: asLogprob(value, `token_logprobs[${index}]`),
        bytes: null,
        top: alternatives(
          top === null ? [] : keysOf(top).map(t => ({ token: t, logprob: top[t] })),
          `top_logprobs[${index}]`,
        ),
      });
    });
    return steps;
  }

  /** Normalize a saved fetch, OpenAI (chat or legacy) or Ollama response. */
  function normalize(document) {
    let request = null;
    if (isObject(document) && get(document, 'format') === FETCH_FORMAT) {
      request = missing(get(document, 'request')) ? null : document.request;
      document = get(document, 'response');
    }
    if (!isObject(document)) throw new InvalidMessage('Expected a JSON object response');
    const model = typeof get(document, 'model') === 'string' ? document.model : null;
    let source;
    let steps;
    if (has(document, 'choices')) {
      const choices = document.choices;
      if (!Array.isArray(choices) || !choices.length || !isObject(choices[0])) {
        throw new InvalidMessage('choices must be a nonempty list of objects');
      }
      const logprobs = get(choices[0], 'logprobs');
      if (isObject(logprobs) && has(logprobs, 'content')) {
        source = 'openai-chat';
        steps = entries(logprobs.content, 'logprobs.content');
      } else if (isObject(logprobs) && has(logprobs, 'tokens')) {
        source = 'openai-completions';
        steps = legacy(logprobs);
      } else {
        throw new InvalidMessage(
          'Response has no logprobs; request them with logprobs=true and top_logprobs=k');
      }
    } else if (has(document, 'logprobs')) {
      source = 'ollama';
      steps = entries(document.logprobs, 'logprobs');
    } else {
      throw new InvalidMessage(
        'Unrecognized response: expected OpenAI choices[].logprobs or Ollama logprobs');
    }
    if (!steps.length) throw new InvalidMessage('Response contains no generated-token logprobs');
    let text;
    if (steps.every(step => step.bytes !== null)) {
      const bytes = new Uint8Array(sum(steps.map(step => step.bytes.length)));
      let offset = 0;
      for (const step of steps) {
        bytes.set(step.bytes, offset);
        offset += step.bytes.length;
      }
      text = new TextDecoder('utf-8', { ignoreBOM: true }).decode(bytes);
    } else {
      text = steps.map(step => step.token).join('');
    }
    return { source_format: source, model, request, text, steps };
  }

  /** Add per-step uncertainty measurements and a summary to a normalized transcript.
   * Only the top-k alternatives are visible, so entropy is a lower bound: unseen
   * probability mass is treated as a single outcome. */
  function analyze(transcript, branchThreshold = 0.5) {
    const steps = transcript.steps.map(step => {
      let probabilities = step.top.map(alt => Math.exp(alt.logprob));
      let total = sum(probabilities);
      if (total > 1) {
        probabilities = probabilities.map(p => p / total);
        total = 1.0;
      }
      const tail = 1.0 - total;
      let entropy = -sum(probabilities.filter(p => p > 0).map(p => p * Math.log(p)));
      if (tail > 1e-12) entropy -= tail * Math.log(tail);
      const index = step.top.findIndex(alt => alt.token === step.token);
      const rank = index < 0 ? null : index + 1;
      const unknown = step.logprob <= SENTINEL_LOGPROB;
      const topP = probabilities.length ? probabilities[0] : Math.exp(step.logprob);
      return {
        token: step.token,
        p: Math.exp(step.logprob),
        surprisal_bits: unknown ? null : -step.logprob / LN2,
        outside_reported_top: unknown,
        entropy_bits_lower_bound: entropy / LN2,
        visible_mass: total,
        rank,
        margin_bits: step.top.length > 1 ? (step.top[0].logprob - step.top[1].logprob) / LN2 : null,
        branch: topP < branchThreshold || (rank !== null && rank !== 1) || unknown,
        alternatives: step.top
          .map((alt, k) => ({ token: alt.token, p: probabilities[k] }))
          .filter(alt => alt.token !== step.token),
      };
    });
    const count = steps.length;
    const known = steps.filter(s => s.surprisal_bits !== null).map(s => s.surprisal_bits);
    const meanSurprisal = known.length ? sum(known) / known.length : null;
    let perplexity = known.length ? Math.pow(2, meanSurprisal) : null;
    if (perplexity !== null && !Number.isFinite(perplexity)) perplexity = null;
    return {
      evidence: 'probability_transcript',
      source_format: transcript.source_format,
      model: transcript.model,
      request: transcript.request,
      text: transcript.text,
      steps,
      summary: {
        tokens: count,
        perplexity,
        mean_surprisal_bits: meanSurprisal,
        tokens_outside_reported_top: count - known.length,
        mean_entropy_bits_lower_bound: sum(steps.map(s => s.entropy_bits_lower_bound)) / count,
        mean_visible_mass: sum(steps.map(s => s.visible_mass)) / count,
        branch_points: steps.flatMap((s, i) => (s.branch ? [i] : [])),
        least_confident: steps.map((s, i) => i).sort((a, b) => steps[a].p - steps[b].p).slice(0, 5),
      },
      limitations: LIMITATIONS.slice(),
    };
  }

  const show = token => JSON.stringify(token);

  /** The text with {chosen|alternatives} written at every branch point. */
  function superposition(steps, limit = 3) {
    return steps.map(step => {
      if (step.branch && step.alternatives.length) {
        const options = [step.token, ...step.alternatives.slice(0, limit).map(alt => alt.token)];
        return '{' + options.map(option => show(option).slice(1, -1)).join('|') + '}';
      }
      return step.token;
    }).join('');
  }

  // ------------------------------------------- already-analyzed lab output (--json)

  const need = (condition, message) => {
    if (!condition) throw new InvalidMessage(message);
  };
  const isProbability = value => isNumber(value) && value >= 0 && value <= 1 + 1e-9;
  const numberOrNull = value => value === null || isNumber(value);
  const tokenEntry = value => isObject(value) && typeof get(value, 'token') === 'string';

  function checkProbabilityTranscript(document) {
    const steps = get(document, 'steps');
    need(Array.isArray(steps) && steps.length > 0 && steps.length <= MAX_STEPS,
      'A probability transcript needs a nonempty list of steps');
    steps.forEach((step, index) => {
      need(tokenEntry(step) && isProbability(get(step, 'p')) &&
        isNumber(get(step, 'entropy_bits_lower_bound')) && isNumber(get(step, 'visible_mass')) &&
        typeof get(step, 'branch') === 'boolean' && numberOrNull(get(step, 'surprisal_bits')) &&
        numberOrNull(get(step, 'margin_bits')) && (get(step, 'rank') === null || Number.isInteger(get(step, 'rank'))),
        `steps[${index}] is not a probability-transcript step`);
      const alts = get(step, 'alternatives');
      need(Array.isArray(alts) && alts.length <= MAX_ALTERNATIVES &&
        alts.every(alt => tokenEntry(alt) && isProbability(get(alt, 'p'))),
        `steps[${index}].alternatives must be a list of {token, p}`);
    });
    const summary = get(document, 'summary');
    need(isObject(summary) && Number.isInteger(get(summary, 'tokens')) &&
      numberOrNull(get(summary, 'perplexity')) && isNumber(get(summary, 'mean_entropy_bits_lower_bound')) &&
      isNumber(get(summary, 'mean_visible_mass')) && Array.isArray(get(summary, 'branch_points')) &&
      summary.branch_points.every(Number.isInteger),
      'The probability transcript has no valid summary');
  }

  function checkLayerTranscript(document) {
    const tokens = get(document, 'tokens');
    const layers = get(document, 'layers');
    need(Array.isArray(tokens) && tokens.length > 0 && tokens.length <= 4096 && tokens.every(tokenEntry),
      'A layer transcript needs a list of tokens');
    need(Array.isArray(layers) && layers.length > 0 && layers.length <= 1024,
      'A layer transcript needs a nonempty list of layers');
    need(tokens.length * layers.length <= 1000000, 'This layer transcript is too large to show');
    layers.forEach((row, l) => {
      const positions = get(row, 'positions');
      need(isObject(row) && Number.isInteger(get(row, 'layer')) && Array.isArray(positions) &&
        positions.length === tokens.length, `layers[${l}] must have one entry per token`);
      positions.forEach((entry, p) => {
        const top = get(entry, 'top');
        need(isObject(entry) && Array.isArray(top) && top.length > 0 && top.length <= MAX_ALTERNATIVES &&
          top.every(t => tokenEntry(t) && isProbability(get(t, 'p'))) &&
          isNumber(get(entry, 'entropy_bits')) && isNumber(get(entry, 'kl_to_final_bits')),
          `layers[${l}].positions[${p}] is not a layer-transcript entry`);
      });
    });
    const convergence = get(document, 'convergence_layer');
    need(Array.isArray(convergence) && convergence.length === tokens.length &&
      convergence.every(Number.isInteger), 'convergence_layer must have one layer per token');
  }

  function checkLayerProfile(document) {
    const layers = get(document, 'layers');
    need(Array.isArray(layers) && layers.length > 0 && layers.length <= 1024,
      'A layer profile needs a nonempty list of layers');
    layers.forEach((row, index) => need(isObject(row) && Number.isInteger(get(row, 'layer')) &&
      isProbability(get(row, 'agrees_with_final')) && isNumber(get(row, 'kl_to_final_bits')) &&
      isNumber(get(row, 'entropy_bits')) && isNumber(get(row, 'norm_position_0')) &&
      numberOrNull(get(row, 'norm_other_positions')) && numberOrNull(get(row, 'anisotropy')) &&
      isNumber(get(row, 'current_token_median_rank')) && numberOrNull(get(row, 'next_token_median_rank')),
    `layers[${index}] is not a layer-profile row`));
    const tokens = get(document, 'tokens');
    need(Array.isArray(tokens) && tokens.every(tokenEntry), 'A layer profile needs a list of tokens');
  }

  /** Work out what a pasted document is, validate it, and return what to draw. */
  function interpret(document) {
    const evidence = isObject(document) ? get(document, 'evidence') : undefined;
    if (evidence === 'probability_transcript') {
      checkProbabilityTranscript(document);
      const layers = get(document, 'layer_transcript');
      if (!missing(layers)) {
        need(isObject(layers), 'layer_transcript must be an object');
        checkLayerTranscript(layers);
      }
      return { kind: 'probability', transcript: document, layerTranscript: missing(layers) ? null : layers, computed: false };
    }
    if (evidence === 'layer_transcript') {
      checkLayerTranscript(document);
      return { kind: 'layer', layerTranscript: document, computed: false };
    }
    if (evidence === 'layer_profile') {
      checkLayerProfile(document);
      return { kind: 'profile', profile: document, computed: false };
    }
    return { kind: 'probability', transcript: analyze(normalize(document)), layerTranscript: null, computed: true };
  }

  // -------------------------------------------------------------------- requests

  function bounded(value, name, low, high, kind) {
    const valid = kind === 'float' ? isNumber(value) : typeof value === 'number' && Number.isInteger(value);
    if (!valid) throw new InvalidMessage(`${name} must be a number`);
    if (!(low <= value && value <= high)) throw new InvalidMessage(`${name} must be between ${low} and ${high}`);
    return value;
  }

  /** Return {path, body} for a request that asks for per-token logprobs. */
  function buildRequest(style, model, prompt, options = {}) {
    const system = missing(options.system) ? null : options.system;
    if (!STYLES.includes(style)) throw new InvalidMessage(`style must be one of ${STYLES.join(', ')}`);
    if (typeof model !== 'string' || !model.trim() || model.length > 200) {
      throw new InvalidMessage('model must be nonempty text of at most 200 characters');
    }
    if (typeof prompt !== 'string' || !prompt.trim() || prompt.length > 100000) {
      throw new InvalidMessage('prompt must be nonempty text of at most 100000 characters');
    }
    if (system !== null && (typeof system !== 'string' || system.length > 100000)) {
      throw new InvalidMessage('system must be text of at most 100000 characters');
    }
    const topLogprobs = bounded(options.topLogprobs ?? 5, 'top_logprobs', 0, 20, 'int');
    const maxTokens = bounded(options.maxTokens ?? 64, 'max_tokens', 1, 4096, 'int');
    const temperature = bounded(options.temperature ?? 0.0, 'temperature', 0, 2, 'float');
    const seed = missing(options.seed) ? null : bounded(options.seed, 'seed', 0, 2 ** 31 - 1, 'int');
    if (style === 'openai-chat') {
      const messages = system ? [{ role: 'system', content: system }] : [];
      messages.push({ role: 'user', content: prompt });
      const body = {
        model, messages, max_tokens: maxTokens, temperature, logprobs: true, top_logprobs: topLogprobs,
      };
      if (seed !== null) body.seed = seed;
      return { path: '/chat/completions', body };
    }
    if (system) throw new InvalidMessage('ollama-generate sends a raw prompt; put any system text in it');
    const generation = { num_predict: maxTokens, temperature };
    if (seed !== null) generation.seed = seed;
    return {
      path: '/api/generate',
      body: {
        model, prompt, raw: true, stream: false, logprobs: true, top_logprobs: topLogprobs, options: generation,
      },
    };
  }

  /** Strip surrounding whitespace; never include the key itself in an error. */
  function cleanApiKey(value, source = 'The API key') {
    const key = (value || '').trim();
    if (!key) throw new InvalidMessage(`${source} is not set or empty`);
    if (/[\s\p{C}\p{Z}]/u.test(key)) throw new InvalidMessage(`${source} contains whitespace or control characters`);
    return key;
  }

  function endpoint(baseUrl) {
    let url;
    try {
      url = new URL(baseUrl || '');
    } catch (error) {
      url = null;
    }
    if (!url || !['http:', 'https:'].includes(url.protocol) || !url.hostname ||
        url.search || url.hash || url.username || url.password) {
      throw new InvalidMessage('base URL must look like http(s)://host[:port][/path]');
    }
    return url;
  }

  /** Python's client._is_loopback: localhost or a loopback IP address. */
  function isLoopbackHost(hostname) {
    const host = hostname.toLowerCase();
    return host === 'localhost' || host === '[::1]' || /^127\.\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(host);
  }

  /** Chrome's Local Network Access wants requests to local services declared up front. */
  function targetAddressSpace(hostname) {
    const host = hostname.toLowerCase();
    if (isLoopbackHost(host) || host.endsWith('.localhost')) return 'loopback';
    if (/^10\./.test(host) || /^192\.168\./.test(host) || /^172\.(1[6-9]|2\d|3[01])\./.test(host) ||
        /^169\.254\./.test(host) || host.endsWith('.local') || /^\[f[cd]/.test(host) || /^\[fe[89ab]/.test(host)) {
      return 'local';
    }
    return 'public';
  }

  async function readBytes(response, limit, truncate) {
    const chunks = [];
    let size = 0;
    if (response.body && typeof response.body.getReader === 'function') {
      const reader = response.body.getReader();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        size += value.byteLength;
        if (size > limit) {
          await reader.cancel();
          if (!truncate) throw new FetchError('Response exceeds 32 MiB');
          break;
        }
      }
    } else {
      const buffer = new Uint8Array(await response.arrayBuffer());
      if (buffer.byteLength > limit && !truncate) throw new FetchError('Response exceeds 32 MiB');
      chunks.push(buffer);
      size = buffer.byteLength;
    }
    const all = new Uint8Array(size);
    let offset = 0;
    for (const chunk of chunks) {
      all.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return truncate ? all.subarray(0, Math.min(size, limit)) : all;
  }

  /** POST a logprob request from the browser and return a neuralese-fetch/1 envelope,
   * with the same refusals as client.fetch. The key goes only to the endpoint. */
  async function fetchEvidence(baseUrl, style, path, body, options = {}) {
    const url0 = endpoint(baseUrl);
    const keyHeader = options.keyHeader || 'authorization';
    if (!['authorization', 'api-key'].includes(keyHeader)) {
      throw new InvalidMessage('key_header must be authorization or api-key');
    }
    const apiKey = options.apiKey ? cleanApiKey(options.apiKey) : null;
    if (apiKey && url0.protocol !== 'https:' && !isLoopbackHost(url0.hostname)) {
      throw new InvalidMessage('Refusing to send an API key over plain HTTP to a non-loopback host');
    }
    const url = baseUrl.replace(/\/+$/, '') + path;
    const headers = { 'Content-Type': 'application/json', Accept: 'application/json' };
    if (apiKey) {
      if (keyHeader === 'api-key') headers['api-key'] = apiKey;
      else headers.Authorization = `Bearer ${apiKey}`;
    }
    const controller = new AbortController();
    const timeoutMs = options.timeoutMs || 120000;
    const init = {
      method: 'POST', headers, body: JSON.stringify(body), mode: 'cors', credentials: 'omit',
      cache: 'no-store', redirect: 'manual', referrerPolicy: 'no-referrer', signal: controller.signal,
    };
    const space = targetAddressSpace(url0.hostname);
    if (space !== 'public') init.targetAddressSpace = space;
    const fetchImpl = options.fetchImpl || root.fetch;
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      let response;
      try {
        response = await fetchImpl(url, init);
      } catch (error) {
        if (controller.signal.aborted) throw new FetchError(`${url} did not answer within ${timeoutMs / 1000} s`);
        throw new FetchError(`Cannot reach ${url}`);
      }
      if (response.type === 'opaqueredirect' || (response.status >= 300 && response.status < 400)) {
        throw new FetchError(`${url} redirected; redirects are not followed`);
      }
      if (!response.ok) {
        const detail = new TextDecoder('utf-8').decode(await readBytes(response, 2000, true)).trim();
        const hint = detail.includes('model runner has unexpectedly stopped') ? CRASH_HINT : '';
        throw new FetchError(`${url} returned HTTP ${response.status}: ${detail.slice(0, 500)}${hint}`);
      }
      const raw = await readBytes(response, MAX_RESPONSE_BYTES, false);
      let document;
      try {
        document = parseJson(new TextDecoder('utf-8', { fatal: true }).decode(raw));
      } catch (error) {
        throw new FetchError(`Response is not valid JSON: ${error.message}`);
      }
      return {
        format: FETCH_FORMAT,
        fetched_at: new Date().toISOString(),
        request: { url, style, body },
        response: document,
      };
    } catch (error) {
      if (controller.signal.aborted && !(error instanceof FetchError)) {
        throw new FetchError(`${url} did not answer within ${timeoutMs / 1000} s`);
      }
      throw error;
    } finally {
      clearTimeout(timer);
    }
  }

  // ------------------------------------------------ commands to reproduce a request

  const quote = text => (/^[\w@%+=:,./-]+$/.test(text) ? text : `'${text.replace(/'/g, "'\\''")}'`);

  /** The same request as a POSIX curl command; the key stays in $API_KEY. */
  function curlCommand(url, body, options = {}) {
    const lines = [`curl -sS ${quote(url)}`, "-H 'Content-Type: application/json'"];
    if (options.withKey) {
      lines.push(options.keyHeader === 'api-key' ? '-H "api-key: $API_KEY"' : '-H "Authorization: Bearer $API_KEY"');
    }
    lines.push(`-d ${quote(JSON.stringify(body))}`);
    return lines.join(' \\\n  ');
  }

  /** The equivalent neuralese-lab fetch command, with only non-default options. */
  function cliCommand(style, baseUrl, model, prompt, options = {}) {
    const parts = ['neuralese-lab fetch', quote(prompt)];
    if (style !== 'openai-chat') parts.push('--style', style);
    if (baseUrl.replace(/\/+$/, '') !== DEFAULT_BASE_URLS[style]) parts.push('--base-url', quote(baseUrl));
    if (model !== DEFAULT_MODEL) parts.push('--model', quote(model));
    if (!missing(options.system) && options.system !== '') parts.push('--system', quote(options.system));
    if ((options.topLogprobs ?? 5) !== 5) parts.push('--top-logprobs', String(options.topLogprobs));
    if ((options.maxTokens ?? 64) !== 64) parts.push('--max-tokens', String(options.maxTokens));
    if ((options.temperature ?? 0) !== 0) parts.push('--temperature', String(options.temperature));
    if (!missing(options.seed)) parts.push('--seed', String(options.seed));
    if (options.withKey) {
      parts.push('--api-key-env', 'API_KEY');
      if (options.keyHeader === 'api-key') parts.push('--key-header', 'api-key');
    }
    parts.push('--save', 'evidence.json');
    return parts.join(' ');
  }

  root.NeuraleseCore = Object.freeze({
    LN2, MAX_DEPTH, MAX_STEPS, MAX_ALTERNATIVES, MAX_RESPONSE_BYTES, FETCH_FORMAT, SENTINEL_LOGPROB,
    STYLES, DEFAULT_BASE_URLS, DEFAULT_MODEL, LIMITATIONS,
    InvalidMessage, FetchError,
    parseJson, stringify, normalize, analyze, superposition, show, interpret,
    checkProbabilityTranscript, checkLayerTranscript, checkLayerProfile,
    buildRequest, cleanApiKey, endpoint, isLoopbackHost, targetAddressSpace, fetchEvidence,
    curlCommand, cliCommand,
  });
})(globalThis);
