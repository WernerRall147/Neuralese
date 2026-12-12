/*
 * The playground: load an example, paste or upload JSON, or call an endpoint, then draw it.
 * Nothing is stored. An API key is read from the form when a request is sent and is never
 * written into the page, the commands, the downloaded evidence or browser storage.
 */
(function () {
  'use strict';

  const core = window.NeuraleseCore;
  const v = window.NeuraleseViews;
  const { el } = v;
  const $ = id => document.getElementById(id);
  const PRESETS = {
    'ollama-chat': { style: 'openai-chat', base: 'http://127.0.0.1:11434/v1', model: 'smollm2:135m', header: 'authorization' },
    'ollama-native': { style: 'ollama-generate', base: 'http://127.0.0.1:11434', model: 'smollm2:135m', header: 'authorization' },
    openai: { style: 'openai-chat', base: 'https://api.openai.com/v1', model: 'gpt-4o-mini', header: 'authorization' },
    azure: { style: 'openai-chat', base: 'https://YOUR-RESOURCE.openai.azure.com/openai/v1', model: 'YOUR-DEPLOYMENT', header: 'api-key' },
  };
  const ACCEPTED = 'The playground reads: OpenAI-compatible chat or completions responses with logprobs, Ollama ' +
    'responses with logprobs, files saved by neuralese-lab fetch --save, and the --json output of ' +
    'neuralese-lab fetch, parse, talk, lens or profile.';
  const SHOWN_LIMIT = 2 * 1024 * 1024;
  let evidence = null;

  function setStatus(message, kind = 'info') {
    $('status').textContent = message;
    $('status').dataset.kind = kind;
  }

  /** Report a failure and clear earlier results, so an error never sits above another document's output. */
  function showError(message) {
    setStatus(message, 'error');
    evidence = null;
    $('output').replaceChildren();
    $('output-section').hidden = true;
  }

  function selectTab(name) {
    for (const tab of ['examples', 'paste', 'api']) {
      $(`tab-${tab}`).setAttribute('aria-selected', String(tab === name));
      $(`panel-${tab}`).hidden = tab !== name;
    }
  }

  function render(document, label) {
    const result = core.interpret(document);
    const output = $('output');
    output.replaceChildren();
    if (result.kind === 'probability') {
      output.append(v.probabilityView(result.transcript));
      if (result.layerTranscript) {
        output.append(el('h3', { text: 'Every layer, for the whole exchange' }), v.layerView(result.layerTranscript));
      }
    } else if (result.kind === 'layer') {
      output.append(v.layerView(result.layerTranscript));
    } else {
      output.append(v.profileView(result.profile));
    }
    $('output-label').replaceChildren(...(label ? [label] : []));
    $('output-section').hidden = false;
    $('download').hidden = !evidence;
    return result;
  }

  function friendly(error) {
    const message = error && error.message ? error.message : String(error);
    return /Unrecognized response|Expected a JSON object/.test(message) ? `${message}. ${ACCEPTED}` : message;
  }

  function analyzeText(text, label) {
    if (new Blob([text]).size > core.MAX_RESPONSE_BYTES) {
      throw new core.InvalidMessage('That is more than 32 MiB. Use neuralese-lab parse for files this large.');
    }
    const result = render(core.parseJson(text), label);
    const what = result.kind === 'probability' ? `${result.transcript.summary.tokens} tokens` :
      result.kind === 'layer' ? `${result.layerTranscript.layers.length} layers × ${result.layerTranscript.tokens.length} positions` :
        `${result.profile.layers.length} layers`;
    setStatus(`Showing ${what}${result.computed ? ', analyzed in your browser' : ''}.`, 'ok');
    $('output-section').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  function attempt(work) {
    try {
      work();
    } catch (error) {
      showError(friendly(error));
    }
  }

  // ------------------------------------------------------------------- examples

  async function loadExamples() {
    const box = $('examples');
    try {
      const response = await fetch('examples/index.json');
      const index = JSON.parse(await response.text());
      box.replaceChildren(...index.examples.map(example => {
        const button = el('button', { attrs: { type: 'button' } }, [
          el('strong', { text: example.title }), el('small', { text: example.kind }),
        ]);
        button.addEventListener('click', () => showExample(example, button));
        return button;
      }));
      box.after(el('p', { className: 'note', text: index.about }));
    } catch (error) {
      box.replaceChildren(el('p', { className: 'note', text: `Could not load the examples (${error.message}).` }));
    }
  }

  async function showExample(example, button) {
    button.disabled = true;
    try {
      const path = `examples/${example.file}`;
      const response = await fetch(path);
      if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
      const text = await response.text();
      evidence = null;
      $('paste').value = text.length <= SHOWN_LIMIT ? text : '';
      const label = el('div', { className: 'example-label' }, [
        el('p', { text: example.description }),
        el('p', { className: 'note', text: `Source: ${example.source}` }),
        el('pre', { className: 'command', text: example.command }),
        el('p', { className: 'note' }, ['Raw file: ', el('a', { text: example.file, attrs: { href: path, download: example.file } })]),
      ]);
      analyzeText(text, label);
    } catch (error) {
      showError(friendly(error));
    } finally {
      button.disabled = false;
    }
  }

  // --------------------------------------------------------------- paste / upload

  function readFile(file) {
    if (!file) return;
    if (file.size > core.MAX_RESPONSE_BYTES) {
      showError('That file is more than 32 MiB. Use neuralese-lab parse for files this large.');
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      evidence = null;
      const text = String(reader.result);
      $('paste').value = text.length <= SHOWN_LIMIT ? text : '';
      attempt(() => analyzeText(text, el('p', { className: 'note', text: `From ${file.name}` })));
    };
    reader.onerror = () => showError(`Could not read ${file.name}.`);
    reader.readAsText(file);
  }

  // ------------------------------------------------------------------ call an API

  function applyPreset(name) {
    const preset = PRESETS[name];
    if (!preset) return;
    $('style').value = preset.style;
    $('base').value = preset.base;
    $('model').value = preset.model;
    $('key-header').value = preset.header;
  }

  const number = (id, fallback) => {
    const raw = $(id).value.trim();
    return raw === '' ? fallback : Number(raw);
  };

  function formRequest() {
    const style = $('style').value;
    const system = $('system').value;
    const options = {
      system: system.trim() ? system : null,
      topLogprobs: number('top', 5), maxTokens: number('max', 64),
      temperature: number('temperature', 0), seed: number('seed', null),
    };
    const { path, body } = core.buildRequest(style, $('model').value.trim(), $('prompt').value, options);
    const base = $('base').value.trim();
    core.endpoint(base);
    const withKey = Boolean($('key').value.trim());
    const keyHeader = $('key-header').value;
    $('curl').textContent = core.curlCommand(base.replace(/\/+$/, '') + path, body, { withKey, keyHeader });
    $('cli').textContent = core.cliCommand(style, base, $('model').value.trim(), $('prompt').value,
      { ...options, withKey, keyHeader });
    return { style, base, path, body, keyHeader };
  }

  async function ask() {
    const button = $('fetch-go');
    let request;
    try {
      request = formRequest();
    } catch (error) {
      showError(friendly(error));
      return;
    }
    button.disabled = true;
    setStatus(`Asking ${request.base} …`);
    try {
      const envelope = await core.fetchEvidence(request.base, request.style, request.path, request.body, {
        apiKey: $('key').value, keyHeader: request.keyHeader,
      });
      evidence = envelope;
      const text = core.stringify(envelope, 2);
      $('paste').value = text.length <= SHOWN_LIMIT ? text : '';
      analyzeText(text, el('p', { className: 'note', text: `Fetched from ${envelope.request.url} at ${envelope.fetched_at}` }));
    } catch (error) {
      showError(friendly(error));
      if (error.name === 'FetchError' && error.message.startsWith('Cannot reach')) {
        $('cors-help').open = true;
        setStatus(`${error.message}. If the server is running, it may not allow requests from this page (CORS); ` +
          'see "Connecting to Ollama on your computer" below.', 'error');
      }
    } finally {
      button.disabled = false;
    }
  }

  function download() {
    if (!evidence) return;
    const url = URL.createObjectURL(new Blob([core.stringify(evidence, 2)], { type: 'application/json' }));
    const anchor = el('a', { attrs: { href: url, download: 'evidence.json' } });
    document.body.append(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async function checkLocalAccess() {
    // Chrome's Local Network Access: only report a denial; never trigger a prompt on load.
    try {
      const status = await navigator.permissions.query({ name: 'loopback-network' });
      const update = () => { $('lna-note').hidden = status.state !== 'denied'; };
      status.addEventListener('change', update);
      update();
    } catch (error) {
      // Browsers without Local Network Access do not know this permission.
    }
  }

  // ----------------------------------------------------------------------- wiring

  function init() {
    for (const tab of ['examples', 'paste', 'api']) $(`tab-${tab}`).addEventListener('click', () => selectTab(tab));
    document.querySelectorAll('.origin').forEach(node => { node.textContent = window.location.origin; });
    $('analyze').addEventListener('click', () => {
      evidence = null;
      attempt(() => analyzeText($('paste').value, null));
    });
    $('upload').addEventListener('click', () => $('file').click());
    $('file').addEventListener('change', event => readFile(event.target.files[0]));
    $('paste').addEventListener('dragover', event => event.preventDefault());
    $('paste').addEventListener('drop', event => {
      event.preventDefault();
      readFile(event.dataTransfer.files[0]);
    });
    $('clear-input').addEventListener('click', () => {
      $('paste').value = '';
      setStatus('');
    });
    $('preset').addEventListener('change', event => applyPreset(event.target.value));
    $('style').addEventListener('change', () => { $('preset').value = 'custom'; });
    $('fetch-go').addEventListener('click', ask);
    $('clear-key').addEventListener('click', () => {
      $('key').value = '';
      setStatus('The key was removed from this page.', 'ok');
    });
    $('download').addEventListener('click', download);
    $('commands').addEventListener('toggle', () => {
      if ($('commands').open) {
        try {
          formRequest();
        } catch (error) {
          $('curl').textContent = $('cli').textContent = friendly(error);
        }
      }
    });
    loadExamples();
    checkLocalAccess();
  }

  init();
})();
