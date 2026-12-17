/*
 * The home page: a live example, the findings and open problems, and charts drawn from the
 * committed experiment data that site/build.py copies into data/.
 */
(function () {
  'use strict';

  const core = window.NeuraleseCore;
  const v = window.NeuraleseViews;
  const { el } = v;
  const $ = id => document.getElementById(id);
  const LEVELS = { 0: 'observation', 1: 'measured', 2: 'replicated', 3: 'generalized', 4: 'causal' };
  // F-005: in SmolLM2-135M the illegible band runs from roughly layer 18 to layer 23.
  const BAND_135M = [18, 23];
  let repository = 'WernerRall147/Neuralese';
  let ref = 'main';

  const github = path => `https://github.com/${repository}/blob/${ref}/${path.split('/').map(encodeURIComponent).join('/')}`;
  const link = (path, text) => el('a', { text, attrs: { href: github(path) } });
  const joined = (items, separator = ', ') => items.flatMap((item, index) => (index ? [separator, item] : [item]));

  async function loadText(path) {
    const response = await fetch(path);
    if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
    return response.text();
  }

  const loadJson = async path => JSON.parse(await loadText(path));

  function renderBuild(build) {
    if (/^[\w.-]+\/[\w.-]+$/.test(build.repository || '')) repository = build.repository;
    if (/^[0-9a-f]{40}$/.test(build.commit || '')) ref = build.commit;
    const info = $('build-info');
    if (ref !== 'main') {
      info.append('Built from commit ', el('a', { text: ref.slice(0, 7), attrs: { href: `https://github.com/${repository}/commit/${ref}` } }),
        ` on ${build.built_utc}${build.local_changes ? ', with local changes' : ''}.`);
    } else {
      info.append(`Built on ${build.built_utc}.`);
    }
  }

  function renderFindings(findings) {
    $('finding-count').textContent = String(findings.length);
    $('findings-body').replaceChildren(...findings.map(finding => el('tr', {}, [
      el('td', {}, [link(finding.path, finding.id)]),
      el('td', { text: finding.title }),
      el('td', {}, [el('span', {
        className: `level level-${finding.level}`, text: String(finding.level),
        attrs: { title: `Evidence level ${finding.level}: ${LEVELS[finding.level] || 'unknown'}` },
      })]),
      el('td', {}, joined(finding.experiments.map(experiment => link(experiment.path, experiment.id)))),
    ])));
  }

  function renderProblems(problems) {
    $('problems').replaceChildren(...problems.map(problem => el('div', { className: 'card' }, [
      el('h4', {}, [link(problem.path, problem.id), ` · ${problem.title}`]),
      el('p', { className: 'note', text: `${problem.status} · ${problem.difficulty} · ${problem.compute}` }),
      problem.good_first ? el('span', { className: 'pill', text: 'good first project' }) : null,
    ])));
  }

  async function renderDemo() {
    const result = core.interpret(core.parseJson(await loadText('examples/ollama-chat-grass.json')));
    $('demo').replaceChildren(v.probabilityView(result.transcript));
  }

  const shortName = model => model.split('/').pop().replace(/-Instruct$/, '');

  function renderAtlas(documents, paths) {
    const models = documents
      .map((doc, index) => ({ doc, path: paths[index] }))
      .sort((a, b) => a.doc.provenance.d_model - b.doc.provenance.d_model)
      .map(({ doc, path }, k) => {
        const n = doc.provenance.layers;
        const rows = doc.identity.layers;
        // The rule from experiments/EXP-004-atlas/compare.py.
        const illegible = rows.filter(r => r.verbalized < 0.10 && r.agrees_with_final < 0.50).map(r => r.layer / n);
        const readable = doc.profile.summary.prediction_from_layer;
        return {
          name: shortName(doc.provenance.model), color: v.PALETTE[k % v.PALETTE.length], n, rows, path,
          band: illegible.length ? [Math.min(...illegible), Math.max(...illegible)] : null,
          readable: Number.isInteger(readable) ? readable / n : null,
        };
      });
    const series = key => models.map(m => ({
      name: m.name, color: m.color, points: m.rows.map(r => [r.layer / m.n, r[key], `layer ${r.layer} of ${m.n}`]),
    }));
    const common = {
      xLabel: 'relative depth (layer ÷ number of layers)', xDomain: [0, 1], yDomain: [0, 1],
      xTicks: [0, 0.2, 0.4, 0.6, 0.8, 1], yTicks: [0, 0.25, 0.5, 0.75, 1], xFormat: x => x.toFixed(1), yFormat: v.pct,
    };
    $('atlas-charts').replaceChildren(
      v.lineChart({
        ...common, title: 'The model names its own word', yLabel: 'words named', series: series('verbalized'),
        note: 'Each word\'s hidden state is patched into a "repeat the word" prompt, and the model says what it is. ' +
          '52–53 word tokens in six sentences per model.',
      }),
      v.lineChart({
        ...common, title: 'The logit lens agrees with the final layer', yLabel: 'positions', series: series('agrees_with_final'),
        note: 'Share of positions in the same sentences where reading the layer through the output vocabulary gives the final top prediction.',
      }),
      v.rangeStrip({
        title: 'Where each model is illegible, and where the logit lens starts to read',
        rows: models.map(m => ({ name: m.name, color: m.color, range: m.band, marker: m.readable })),
        rangeLabel: 'illegible band', markerLabel: 'logit lens readable from',
        note: 'Bars: measured layers where the model names under 10% of words and the logit lens agrees with the final ' +
          'layer on under half of the positions. Diamonds: the first layer where it agrees on at least half of the ' +
          'positions of a 19–20-token sentence.',
      }),
    );
    $('atlas-source').replaceChildren(
      'Data: ', ...joined(models.map(m => link(m.path.replace(/^data\//, ''), m.path.split('/').pop()))),
      ' from ', link('experiments/EXP-004-atlas/README.md', 'EXP-004'), '. Claims: ',
      link('findings/F-011-atlas-patterns-generalize.md', 'F-011'), '. Evidence level 1: one contributor, four models.',
    );
  }

  function renderBand(data, path) {
    const alice = data.results.alice;
    const same = data.same_tokens;
    const last = alice.layers[alice.layers.length - 1].layer;
    const at = r => `layer ${r.layer}`;
    const common = {
      xLabel: 'layer of SmolLM2-135M', xDomain: [0, last], xTicks: v.ticks(0, last, 6), yDomain: [0, 1],
      yTicks: [0, 0.25, 0.5, 0.75, 1], yFormat: v.pct, bands: [{ from: BAND_135M[0], to: BAND_135M[1], label: 'illegible band' }],
    };
    $('band-charts').replaceChildren(
      v.lineChart({
        ...common, title: `Naming the current word: the same ${same.word_tokens} words as EXP-001`, yLabel: 'words named',
        series: [
          { name: 'nearest input embedding', color: v.PALETTE[3], points: same.layers.map(r => [r.layer, r.nearest, at(r)]) },
          { name: 'the model itself (verbalization)', color: v.PALETTE[1], points: same.layers.map(r => [r.layer, r.verbalized, at(r)]) },
          { name: 'linear identity probe', color: v.PALETTE[0], points: same.layers.map(r => [r.layer, r.current, at(r)]) },
        ],
        note: 'The probe was fitted on Alice in Wonderland; these modern sentences are new to it.',
      }),
      v.lineChart({
        ...common, title: 'Held-out text: how much is memorization?', yLabel: 'tokens named',
        series: [
          { name: 'identity probe', color: v.PALETTE[0], points: alice.layers.map(r => [r.layer, r.current, at(r)]) },
          { name: 'control probe (can only memorize)', color: v.PALETTE[4], dash: '5 4', points: alice.layers.map(r => [r.layer, r.control, at(r)]) },
          { name: 'identity probe, token types unseen in training', color: v.PALETTE[3], points: alice.layers.map(r => [r.layer, r.current_unseen, at(r)]) },
        ],
        note: `${alice.counts.positions.toLocaleString('en')} held-out positions from the last chapters of Alice; ` +
          `${alice.counts.unseen_positions} hold a token type that never occurs in the training text.`,
      }),
      v.lineChart({
        title: 'Distance from the final prediction', xLabel: 'layer of SmolLM2-135M', yLabel: 'KL to final (bits, log scale)',
        xDomain: [0, last], xTicks: v.ticks(0, last, 6), yLog: true, yDomain: [0.1, 1000], yFormat: x => (x < 1 ? x.toFixed(1) : String(x)),
        bands: common.bands,
        series: [
          { name: 'logit lens', color: v.PALETTE[1], points: alice.layers.filter(r => r.layer < last).map(r => [r.layer, r.lens_kl_bits, at(r)]) },
          { name: 'linear shortcut', color: v.PALETTE[0], points: alice.layers.filter(r => r.layer < last).map(r => [r.layer, r.shortcut_kl_bits, at(r)]) },
        ],
        note: 'Both readers reach 0 bits at the final layer, which a log scale cannot show.',
      }),
    );
    $('band-source').replaceChildren(
      'Data: ', link(path.replace(/^data\//, ''), path.split('/').pop()), ' from ',
      link('experiments/EXP-005-linear-readouts/README.md', 'EXP-005'), '. Claims: ',
      link('findings/F-012-linear-shortcut-reads-early.md', 'F-012'), ', ',
      link('findings/F-013-identity-linearly-decodable-in-illegible-band.md', 'F-013'), '. Evidence level 1.',
    );
  }

  function renderHiddenCard(data, path) {
    const { summary, trials, messages, provenance } = data;
    const { layer, labels } = provenance.protocol;
    const channels = { text: 'English label', expected: 'Expected embedding', residual: `Layer ${layer} residual`,
      random: 'Random vector', blank: 'No message' };
    const readers = { nearest: 'Input embedding', lens: 'Logit lens', dictionary: 'Dictionary' };
    const channel = $('card-channel'), filter = $('card-filter'), number = $('card-number');
    const totals = summary.channels;
    const pick = row => row.p.indexOf(Math.max(...row.p));
    const header = text => el('th', { text, attrs: { scope: 'col' } });
    const cell = text => el('td', { text });
    let selected = trials[0], visible = trials;

    $('card-intro').textContent = `Two roles share ${shortName(provenance.engine.model)} weights. ` +
      `The sender sees a label. The listener gets a message and chooses among ${trials[0].cards.length} cards. ` +
      `With the layer-${layer} vector, the dictionary reader identified ${totals.residual.readers.dictionary.correct} ` +
      `of ${summary.trials} targets. The listener chose ${totals.residual.correct}.`;
    for (const [name, label] of Object.entries(channels)) {
      channel.append(el('option', { text: label, attrs: { value: name } }));
      const row = totals[name];
      $('card-scores').append(el('tr', {}, [cell(label), cell(`${row.correct}/${summary.trials}`), cell(row.mean_bytes.toFixed(2))]));
    }
    channel.value = 'residual';
    const withNext = trials.filter(trial => trial.target + 1 < trial.cards.length);
    const followed = withNext.filter(trial => pick(trial.channels.text) === trial.target + 1);
    $('card-limit').textContent = `Chance: ${summary.trials / trials[0].cards.length}/${summary.trials}. ` +
      `${labels.length} labels recur across ${summary.scenes} scenes. Trials are not independent. ` +
      `With literal English, the listener chose the card immediately after the target in ${followed.length} ` +
      `of ${withNext.length} trials where a next card existed. This pattern was noticed after the run.`;
    $('card-source').replaceChildren('Measured, one run. ', link('experiments/EXP-007-hidden-card/README.md', 'Protocol'),
      ' / ', link('findings/F-016-reading-is-not-listening.md', 'F-016'), ' / ',
      el('a', { text: 'Raw trials (JSON)', attrs: { href: path } }));

    function renderTrial() {
      selected = visible[number.valueAsNumber - 1];
      $('card-count').textContent = `${number.value} of ${visible.length}`;
      const { cards, target, trace_id: trace } = selected;
      const name = channel.value, row = selected.channels[name], chosen = pick(row);
      const payload = messages[cards[target]][name];
      $('card-summary').replaceChildren(v.statList([
        ['Target', cards[target]], ['Listener', cards[chosen]], ['Outcome', chosen === target ? 'Correct' : 'Missed'],
        ['Message bytes', new TextEncoder().encode(payload).length], ['Trace', trace],
      ]));
      $('card-choices').replaceChildren(...cards.map((word, index) => {
        const bar = el('span', { className: 'bar' });
        bar.style.width = v.pct(row.p[index], 4);
        return el('tr', { className: chosen === index ? 'chosen' : '' }, [
          el('th', { text: word, attrs: { scope: 'row' } }),
          el('td', {}, [el('span', { className: 'track', attrs: { 'aria-hidden': true } }, [bar])]),
          cell(v.pct(row.p[index], 1)),
        ]);
      }));
      $('card-reader-heading').textContent = row.reads ? 'Observer guesses' : 'Same trial, other channels';
      const columns = row.reads ? ['Reader', 'Label', 'KL bits'] : ['Channel', 'Choice'];
      const rows = row.reads ? Object.entries(readers).map(([method, label]) => {
        const guess = row.reads[method];
        return [label, cards[guess], row.kl_bits[guess].toFixed(4)];
      }) : Object.entries(channels).filter(([key]) => key !== name).map(([key, label]) =>
        [label, cards[pick(selected.channels[key])]]);
      $('card-reads').replaceChildren(el('thead', {}, [el('tr', {}, columns.map(header))]),
        el('tbody', {}, rows.map(values => el('tr', {}, values.map(cell)))));
      $('card-wire').hidden = !payload;
      $('card-wire-title').textContent = row.reads ? 'Transmitted packet' : 'Transmitted text';
      $('card-payload').textContent = payload;
      const download = $('card-download');
      if (download.href) URL.revokeObjectURL(download.href);
      if (payload) {
        const envelope = { sender: 'EXP-007 sender', receiver: 'EXP-007 listener', trace_id: trace,
          payload_type: row.reads ? 'neuralese_packet' : 'text', payload };
        download.href = URL.createObjectURL(new Blob([core.stringify(envelope, 2)], { type: 'application/json' }));
        download.download = `${trace}-${name}.json`;
      } else {
        download.removeAttribute('href');
      }
    }

    function showReaderTotals() {
      const totals = summary.channels[channel.value];
      $('card-reader-totals').hidden = $('card-distance').hidden = !totals.readers;
      if (!totals.readers) return;
      $('card-distance').textContent = 'KL measures how much the listener probabilities change when the guessed English label ' +
        'replaces the vector. Lower means closer behaviour, even when the choice is wrong.';
      $('card-reader-label').textContent = `${channels[channel.value]}: observer results over all ${summary.trials} trials`;
      $('card-reader-scores').replaceChildren(...Object.entries(readers).map(([key, label]) => {
        const score = totals.readers[key];
        return el('tr', {}, [cell(label), cell(`${score.correct}/${summary.trials}`),
          cell(score.listener_only), cell(score.kl_bits.toFixed(4))]);
      }));
      $('card-baselines').textContent = `Mean KL with the true label: ${totals.oracle_kl.toFixed(4)} bits. ` +
        `With a uniformly random label: ${totals.uniform_kl.toFixed(4)} bits. ` +
        'Listener only counts correct choices missed by the reader.';
    }

    function selectTrials() {
      showReaderTotals();
      visible = trials.filter(trial => filter.value === 'all' ||
        (pick(trial.channels[channel.value]) === trial.target) === (filter.value === 'hit'));
      number.disabled = $('card-trial').hidden = visible.length === 0;
      if (!visible.length) {
        $('card-count').textContent = 'No matching trials';
        return;
      }
      number.max = String(visible.length);
      number.value = String(Math.max(0, visible.indexOf(selected)) + 1);
      renderTrial();
    }
    filter.onchange = channel.onchange = selectTrials;
    number.oninput = renderTrial;
    selectTrials();
    $('card-replay').hidden = false;
  }

  function renderCalibration({ protocol, summary, order }) {
    const model = $('listener-model'), split = $('listener-split');
    const { selected, passed } = summary;
    const prompts = { original: 'Original', same: 'Add "same"', instruction: 'Direct instruction',
      examples: 'Copy examples', no_list: 'No card list' };
    const channels = { text: 'English', expected: 'Expected embedding', residual: 'Residual',
      random: 'Random vector', blank: 'Blank' };
    const cells = values => el('tr', {}, values.map(value => el('td', { text: value })));
    const hits = score => `${score.correct}/${score.trials}`;
    const baseline = summary.replay['smollm2-135m'].listeners;
    const check = order?.['smollm2-135m']?.[selected];
    if (check?.common_miss) {
      const before = baseline.original.channels, after = baseline[selected].channels;
      const { vocabulary, common_miss: miss } = check;
      $('update-result').textContent = `On the same three-card trials, SmolLM2 went from ${hits(before.text)} ` +
        `to ${hits(after.text)} correct with English after two copy examples. With a residual vector, ` +
        `it went from ${hits(before.residual)} to ${hits(after.residual)}. Qwen2.5 also reached ` +
        `${hits(summary.replay['qwen2.5-0.5b'].listeners[selected].channels.text)} with English.`;
      $('update-token').replaceChildren(`On fresh labels, SmolLM2 picked the right card ${vocabulary.restricted_correct}/${vocabulary.trials} ` +
        `times. Across the whole vocabulary, the target was its top token only ${hits(vocabulary)} times. ` +
        `Its most common error was repeating the final example's answer, `,
        el('code', { text: miss.token.trim() }), ` (${miss.count} trials). ` +
        'This was an exploratory check, not an independent replication.');
      $('update-links').replaceChildren(el('a', { text: 'Replay the original trials', attrs: { href: '#hidden-card' } }),
        ' / ', el('a', { text: 'Compare the listeners', attrs: { href: '#listener-calibration' } }),
        ' / ', link('findings/F-017-listener-prompt.md', 'Evidence and limitations'));
      $('research-update').hidden = false;
    }
    for (const [slug, pin] of Object.entries(protocol.models)) {
      model.append(el('option', { text: shortName(pin.model), attrs: { value: slug } }));
    }
    $('listener-intro').textContent = `Selected on separate English labels: ${prompts[selected]}. ` +
      (passed ? 'Both models passed the calibration and fresh-label checks.' :
        'At least one English check failed. The replay is exploratory.') +
      ' Scores measure choice among the displayed words, not free-form answers.';
    $('listener-prompts').replaceChildren(...['original', selected].map(name => el('div', {}, [
      el('h4', { text: prompts[name] }), el('pre', { className: 'command', text: protocol.listeners[name] }),
    ])));
    function update() {
      const replay = summary.replay[model.value], original = replay.listeners.original.channels;
      const changed = replay.listeners[selected].channels, control = summary[split.value][model.value];
      $('listener-result').replaceChildren(v.statList([
        ['Original English', hits(original.text)], ['Selected English', hits(changed.text)],
        ['Original residual', hits(original.residual)], ['Selected residual', hits(changed.residual)],
      ]));
      $('listener-pairs').replaceChildren(...Object.entries(channels).map(([key, label]) => {
        const { gained, lost } = replay.paired[key];
        return cells([label, hits(original[key]), hits(changed[key]), `${gained} / ${lost}`]);
      }));
      const gate = summary.gates[model.value][split.value];
      $('listener-words').textContent = `${protocol[split.value].join(', ')}. Selected prompt: ${gate ? 'pass' : 'fail'}.`;
      $('listener-controls').replaceChildren(...Object.entries(control).map(([key, score]) =>
        cells([prompts[key], hits(score), score.by_position.join(' / '), `${score.order_changes}/${score.scene_targets}`])));
      $('listener-positions').textContent = `Each slot was the target in ${control.original.position_trials[0]} trials. ` +
        'Order switches count cases where rotating the same cards changed the chosen word for the same target.';
      if (order) {
        const vocabulary = order[model.value][selected].vocabulary;
        $('listener-vocabulary').textContent = `Exploratory check on fresh validation labels: the selected English prompt ` +
          `ranked the target first among the cards in ${vocabulary.restricted_correct}/${vocabulary.trials} trials. ` +
          `Across the full vocabulary, the exact target token ranked first in ${hits(vocabulary)}.`;
        $('listener-vocabulary').hidden = false;
        const rows = [];
        for (const name of ['original', selected]) {
          for (const key of ['text', 'blank']) {
            const next = order[model.value][name][key].filter(slot => slot.both_next !== null);
            rows.push(cells([prompts[name], channels[key], ...next.map(slot => `${slot.both_next}/${slot.pairs}`)]));
          }
        }
        $('listener-swaps').replaceChildren(...rows);
        $('listener-order').hidden = false;
      }
    }
    model.onchange = split.onchange = update;
    update();
    $('listener-source').replaceChildren('Measured: ', link('findings/F-017-listener-prompt.md', 'F-017'),
      ' / ', link('experiments/EXP-008-listener-calibration/README.md', 'Protocol'),
      ' / ', link('experiments/EXP-008-listener-calibration/results.md', 'Full report'),
      ' / ', link('experiments/EXP-008-listener-calibration/results.json', 'Raw trials'));
    if (order) $('listener-source').append(' / ', link('experiments/EXP-008-listener-calibration/order.json', 'Swap trials'));
    $('listener-link').hidden = false;
    $('listener-calibration').hidden = false;
  }

  async function main() {
    const status = $('home-status');
    const initialHash = window.location.hash;
    const tasks = [renderDemo()];
    try {
      const site = await loadJson('data/site.json');
      renderBuild(site.build);
      renderFindings(site.findings);
      renderProblems(site.problems);
      if (site.listener_calibration) renderCalibration(site.listener_calibration);
      tasks.push(Promise.all(site.data.atlas.map(loadJson)).then(docs => renderAtlas(docs, site.data.atlas)));
      const linear = site.data.linear_readouts[0];
      tasks.push(loadJson(linear).then(data => renderBand(data, linear)));
      const replay = site.data.hidden_card[0];
      tasks.push(loadJson(replay).then(data => renderHiddenCard(data, replay)).catch(error => {
        $('card-intro').textContent = `The recorded trials could not be loaded: ${error.message}`;
      }));
    } catch (error) {
      tasks.push(Promise.reject(error));
    }
    const failures = (await Promise.allSettled(tasks)).filter(result => result.status === 'rejected');
    if (failures.length) {
      status.textContent = `Some content could not be loaded (${failures[0].reason.message}). ` +
        'If you opened this file directly, build and serve the site with: python site/build.py --serve';
    }
    if (initialHash && window.location.hash === initialHash && window.scrollY === 0) {
      const target = $(initialHash.slice(1));
      if (target && !target.hidden) target.scrollIntoView({ block: 'start' });
    }
  }

  main();
})();
