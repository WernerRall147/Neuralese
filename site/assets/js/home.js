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

  async function main() {
    const status = $('home-status');
    const tasks = [renderDemo()];
    try {
      const site = await loadJson('data/site.json');
      renderBuild(site.build);
      renderFindings(site.findings);
      renderProblems(site.problems);
      tasks.push(Promise.all(site.data.atlas.map(loadJson)).then(docs => renderAtlas(docs, site.data.atlas)));
      const linear = site.data.linear_readouts[0];
      tasks.push(loadJson(linear).then(data => renderBand(data, linear)));
    } catch (error) {
      tasks.push(Promise.reject(error));
    }
    const failures = (await Promise.allSettled(tasks)).filter(result => result.status === 'rejected');
    if (failures.length) {
      status.textContent = `Some content could not be loaded (${failures[0].reason.message}). ` +
        'If you opened this file directly, build and serve the site with: python site/build.py --serve';
    }
  }

  main();
})();
