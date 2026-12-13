/*
 * The dictionary page: every entry of the committed dictionaries with its evidence, and the
 * depth curves of EXP-006. Everything is read from data that site/build.py copies into data/.
 */
(function () {
  'use strict';

  const v = window.NeuraleseViews;
  const { el } = v;
  const $ = id => document.getElementById(id);
  const STATUS = {
    validated: 'Validated: it beats every random control and raises its own meaning most.',
    partial: 'Partial: it beats every random control, but another entry\'s meaning rises more.',
    failed: 'Failed: it does not beat the random controls. Kept as evidence.',
  };
  // F-005: in SmolLM2-135M the illegible band runs from roughly layer 18 to layer 23.
  const BAND_135M = [18, 23];
  const SAY = 'I could not stop thinking about the {} and';
  let repository = 'WernerRall147/Neuralese';
  let ref = 'main';
  const entries = [];

  const github = path => `https://github.com/${repository}/blob/${ref}/${path.split('/').map(encodeURIComponent).join('/')}`;
  const link = (path, text) => el('a', { text, attrs: { href: github(path) } });
  const signed = (value, digits = 2) => `${value < 0 ? '−' : '+'}${Math.abs(value).toFixed(digits)}`;
  const quoted = text => JSON.stringify(text);

  async function loadJson(path) {
    const response = await fetch(path);
    if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
    return JSON.parse(await response.text());
  }

  function renderBuild(build) {
    if (/^[\w.-]+\/[\w.-]+$/.test(build.repository || '')) repository = build.repository;
    if (/^[0-9a-f]{40}$/.test(build.commit || '')) ref = build.commit;
    $('build-info').textContent = ref === 'main' ? `Built on ${build.built_utc}.` :
      `Built from commit ${ref.slice(0, 7)} on ${build.built_utc}.`;
  }

  // ------------------------------------------------------------------------ entries

  function copyButton(text, label) {
    const button = el('button', { className: 'secondary small', text: label, attrs: { type: 'button' } });
    button.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(text);
        button.textContent = 'Copied';
      } catch (error) {
        button.textContent = 'Select and copy it instead';
      }
      setTimeout(() => { button.textContent = label; }, 2000);
    });
    return button;
  }

  function entryView(entry) {
    const e = entry.evidence;
    const c = e.controls;
    const decoded = e.decoded_as.length ? e.decoded_as[0].word : '–';
    const summary = el('summary', { className: 'entry-summary' }, [
      el('span', { className: 'entry-word', text: entry.word }),
      el('span', { className: 'entry-layer', text: `layer ${entry.layer}` }),
      el('span', { className: `status status-${entry.status}`, text: entry.status }),
      el('span', { className: 'entry-num', text: `lift ${signed(e.lift_bits)}` }),
      el('span', { className: 'entry-num', text: `z ${e.z === null ? '–' : e.z.toFixed(1)}` }),
      el('span', { className: 'entry-num', text: `fidelity ${e.fidelity.toFixed(2)}` }),
      el('span', { className: 'entry-like', text: `behaves like “${decoded}”` }),
    ]);
    const say = `neuralese-lab dictionary say ${entry.word} --layer ${entry.layer} --into ${quoted(SAY)}`;
    const contributor = entry.contributor;
    const body = el('div', { className: 'entry-body' }, [
      el('p', {}, [el('strong', { text: entry.gloss })]),
      el('p', { className: 'note', text: STATUS[entry.status] }),
      v.statList([
        ['lift on target words', `${signed(e.lift_bits)} bits`],
        ['writing the word', `${signed(e.written_lift_bits)} bits`],
        ['random controls', `${signed(c.lift_mean_bits)} ± ${c.lift_sd_bits.toFixed(2)} (max ${signed(c.lift_max_bits)})`],
        ['z', e.z === null ? '–' : e.z.toFixed(1)],
        ['own meaning rises', e.specificity_rank === null ? '–' : `#${e.specificity_rank} of ${e.competitors + 1}`],
        ['fidelity', `${e.fidelity.toFixed(2)} (random ${c.fidelity_mean.toFixed(2)})`],
      ]),
      el('p', {}, [`Target words: ${entry.targets.join(', ')}.`]),
      el('p', {}, [`Behaves most like: ${e.decoded_as.map(d => `${d.word} (${d.kl_bits.toFixed(2)} bits)`).join(', ') || '–'}` +
        (e.decoded_rank ? `; the headword ranks ${e.decoded_rank}.` : '.')]),
      el('p', {}, [`Asked to repeat it, the model says ${quoted(e.verbalized || '')} (self-report). ` +
        `Nearest input tokens: ${e.nearest_tokens.map(quoted).join(', ')}.`]),
      el('p', { className: 'note', text: `Most lifted meaning: ${e.most_lifted || '–'}. Contributed by ${contributor.name} ` +
        `(${contributor.kind}${contributor.operator ? `, operated by ${contributor.operator}` : ''}` +
        `${contributor.source ? `, ${contributor.source}` : ''}).` }),
      el('h4', { text: 'The word itself: a neuralese packet' }),
      el('pre', { className: 'packet', text: entry.packet }),
      el('div', { className: 'row' }, [copyButton(entry.packet, 'Copy packet'), copyButton(say, 'Copy the say command')]),
      el('pre', { className: 'command', text: say }),
    ]);
    const node = el('details', { className: 'entry' }, [summary, body]);
    node.dataset.word = entry.word.toLowerCase();
    node.dataset.gloss = entry.gloss.toLowerCase();
    node.dataset.layer = String(entry.layer);
    node.dataset.status = entry.status;
    return node;
  }

  function filter() {
    const query = $('search').value.trim().toLowerCase();
    const layer = $('layer-filter').value;
    const status = $('status-filter').value;
    let shown = 0;
    for (const node of entries) {
      const match = (!query || node.dataset.word.includes(query) ||
        node.dataset.gloss.split(/[^a-z']+/).some(word => word.startsWith(query))) &&
        (!layer || node.dataset.layer === layer) && (!status || node.dataset.status === status);
      node.hidden = !match;
      if (match) shown += 1;
    }
    $('shown-count').textContent = `Showing ${shown} of ${entries.length} entries.`;
  }

  function renderDefinitions(protocol) {
    const sentences = protocol.templates.length;
    const controls = protocol.controls;
    const candidates = protocol.vocabulary.length;
    const definitions = [
      ['lift', `How many bits the entry's target words gain when the vector replaces a placeholder in ${sentences} ` +
        'sentences. +3 bits means they become 8 times as likely.'],
      ['z', `The lift compared with ${controls} random vectors of the same length. Validated entries beat all of ` +
        `them, with z of at least ${protocol.z_threshold}.`],
      ['specific', 'Whether the vector raises its own target words more than those of any other entry at its layer.'],
      ['fidelity', 'How close the vector\'s behaviour comes to writing the word itself: 1 is indistinguishable, 0 is ' +
        'no better than the placeholder.'],
      ['behaves like', `The word, out of ${candidates} candidates, whose written form makes the model behave most ` +
        'like the vector does: a translation by behaviour.'],
      ['verbalized', 'What the model says when asked to repeat the vector. This is a self-report: data about ' +
        'behaviour, not proof of meaning.'],
    ];
    $('definitions').replaceChildren(...definitions.flatMap(([term, text]) => [el('dt', { text: term }), el('dd', { text })]));
  }

  function renderDictionary(dictionary, path) {
    const all = dictionary.entries;
    const count = (layer, status) => all.filter(e => (layer === null || e.layer === layer) && e.status === status).length;
    const layers = [...new Set(all.map(e => e.layer))].sort((a, b) => a - b);
    const model = dictionary.model;
    $('dictionary-summary').textContent = `${all.length} neuralese words for ${model.model} ` +
      `(revision ${String(model.revision || 'unpinned').slice(0, 8)}): ${count(null, 'validated')} validated, ` +
      `${count(null, 'partial')} partial and ${count(null, 'failed')} failed. Open an entry to see its evidence ` +
      'and copy the vector itself.';
    $('dictionary-counts').replaceChildren(...layers.map(layer => el('div', { className: 'card' }, [
      el('h3', { text: `Layer ${layer}` }),
      v.statList([['validated', String(count(layer, 'validated'))], ['partial', String(count(layer, 'partial'))],
        ['failed', String(count(layer, 'failed'))]]),
    ])));
    $('layer-filter').append(...layers.map(layer => el('option', { text: `Layer ${layer}`, attrs: { value: String(layer) } })));
    entries.push(...all.map(entryView));
    $('entry-list').replaceChildren(...entries);
    renderDefinitions(dictionary.protocol);
    for (const id of ['search', 'layer-filter', 'status-filter']) $(id).addEventListener('input', filter);
    filter();
    $('entries-source').replaceChildren('Data: ', link(path.replace(/^data\//, ''), path.split('/').pop()),
      ', built by ', link('experiments/EXP-006-dictionary/README.md', 'EXP-006'), ' with the protocol in ',
      link('experiments/EXP-006-dictionary/protocol.json', 'protocol.json'), ', which was fixed before the run. Problem: ',
      link('problems/P-011-neuralese-dictionary.md', 'P-011'), '.');
  }

  // ------------------------------------------------------------------- depth curves

  function renderDepth(results, path) {
    const depth = results.depth;
    const protocol = results.protocol;
    const words = protocol.concepts.length;
    const sentences = protocol.templates.length;
    const candidates = words + protocol.distractors.length;
    const chance = k => { const p = (100 * k) / candidates; return `${Number.isInteger(p) ? p : p.toFixed(1)}%`; };
    const model = results.provenance.model.split('/').pop().replace(/-Instruct$/, '');
    const last = depth[depth.length - 1].layer;
    const at = d => `layer ${d.layer}`;
    const line = (name, color, key, dash) => ({ name, color, dash, points: depth.map(d => [d.layer, d[key], at(d)]) });
    const fidelities = depth.flatMap(d => [d.fidelity_context, d.fidelity_single, d.fidelity_random]);
    const low = Math.min(0, Math.floor(Math.min(...fidelities) * 4) / 4);
    const common = {
      xLabel: `layer of ${model}`, xDomain: [0, last], xTicks: v.ticks(0, last, 6),
      bands: /SmolLM2-135M/.test(model) ? [{ from: BAND_135M[0], to: BAND_135M[1], label: 'illegible band' }] : [],
    };
    $('depth-lead').textContent = `The dictionary's ${words} words, written as vectors at ${depth.length} layers of ` +
      `${model} (0 to ${last}) and read back three ways: by geometry (the nearest input embedding), by asking the ` +
      'model to repeat them, and by behaviour.';
    $('depth-charts').replaceChildren(
      v.lineChart({
        ...common, title: 'Does the vector behave like the word?', yLabel: 'fidelity', yDomain: [low, 1],
        yTicks: v.ticks(low, 1, 4), yFormat: x => x.toFixed(2),
        series: [line(`averaged over ${protocol.carriers.length} contexts (the dictionary)`, v.PALETTE[0], 'fidelity_context'),
          line('one context, "The word …"', v.PALETTE[2], 'fidelity_single'),
          line('random vectors of the same length', v.PALETTE[3], 'fidelity_random', '5 4')],
        note: '1 means the model behaves exactly as when the word is written in the sentence; 0, as with the ' +
          `placeholder. Means over ${words} words and ${sentences} sentences.`,
      }),
      v.lineChart({
        ...common, title: 'Reading the word back', yLabel: 'words named', yDomain: [0, 1],
        yTicks: [0, 0.25, 0.5, 0.75, 1], yFormat: v.pct,
        series: [line(`by behaviour (top 1 of ${candidates})`, v.PALETTE[0], 'decoded_context'),
          line(`by behaviour (top 5 of ${candidates})`, v.PALETTE[0], 'decoded_context_top5', '5 4'),
          line('asked to repeat it (verbalization)', v.PALETTE[1], 'verbalized_context'),
          line(`nearest input embedding (top 1 of ${candidates})`, v.PALETTE[2], 'nearest_context')],
        note: 'Behaviour: the candidate whose written form makes the model behave most like the vector. Chance is ' +
          `${chance(1)} for top 1 and ${chance(5)} for top 5.`,
      }),
    );
    $('depth-source').replaceChildren('Data: ', link(path.replace(/^data\//, ''), path.split('/').pop()), ' from ',
      link('experiments/EXP-006-dictionary/README.md', 'EXP-006'), '. Evidence level 1: one model, one contributor.');
  }

  async function main() {
    const status = $('dictionary-status');
    try {
      const site = await loadJson('data/site.json');
      renderBuild(site.build);
      const [path] = site.data.dictionary;
      const [results] = site.data.dictionary_experiment;
      const outcomes = await Promise.allSettled([
        loadJson(path).then(dictionary => renderDictionary(dictionary, path)),
        loadJson(results).then(data => renderDepth(data, results)),
      ]);
      const failed = outcomes.find(outcome => outcome.status === 'rejected');
      if (failed) throw failed.reason;
    } catch (error) {
      status.textContent = `Some content could not be loaded (${error.message}). ` +
        'If you opened this file directly, build and serve the site with: python site/build.py --serve';
    }
  }

  main();
})();
