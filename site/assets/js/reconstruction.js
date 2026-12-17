(function () {
  'use strict';

  const { el, pct } = window.NeuraleseViews;
  const core = window.NeuraleseCore;
  const $ = id => document.getElementById(id);
  const channels = { text: 'English', expected: 'Expected embedding', residual: 'Residual',
    random: 'Random vector', blank: 'Blank' };
  const option = (value, text) => el('option', { text, attrs: { value } });
  const cell = text => el('td', { text });
  const probability = value => value < 0.0001 ? value.toExponential(2) : pct(value, 2);

  async function load(path) {
    const response = await fetch(path);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response.json();
  }

  function meter(value, total) {
    const bar = el('progress', { attrs: { max: total, value, 'aria-hidden': true } });
    return el('td', {}, [bar, `${value}/${total}`]);
  }

  function render({ models, provenance, summary }, manifest, path) {
    const protocol = provenance.protocol;
    const checkpoint = $('checkpoint'), context = $('context'), listener = $('listener');
    const target = $('target'), packet = $('packet-channel');
    const headers = ['responses', 'totals'].map(id => Array.from($(id).parentElement.tHead.rows[0].cells, item => item.textContent));
    function appendRow(id, labels, style, values) {
      values.forEach((item, index) => { if (index) item.dataset.label = labels[index]; });
      $(id).append(el('tr', { className: style }, values));
    }
    const promptName = name => {
      const examples = protocol.examples[name];
      return examples.length ? examples.join(' then ') : name === 'plain' ? 'No examples' : 'Direct instruction';
    };
    for (const [slug, model] of Object.entries(models)) {
      checkpoint.append(option(slug, model.engine.model.split('/').pop().replace(/-Instruct$/, '')));
    }
    for (const [name, template] of Object.entries(protocol.senders)) {
      context.append(option(name, template.split(' {}')[0]));
    }
    for (const name of Object.keys(protocol.examples)) listener.append(option(name, promptName(name)));
    listener.value = summary.selected;
    for (const word of protocol.targets) target.append(option(word, word));
    for (const name of ['residual', 'expected', 'random']) packet.append(option(name, channels[name]));
    const ref = manifest.build.commit || 'main';
    const base = `https://github.com/${manifest.build.repository}/blob/${ref}/`;
    const link = (text, href) => el('a', { text, attrs: { href } });
    $('sources').append('Measured, one run. ', link('F-018', base + 'findings/F-018-open-reconstruction.md'),
      ' / ', link('Protocol', base + 'experiments/EXP-009-open-reconstruction/README.md'),
      ' / ', link('Full report', base + 'experiments/EXP-009-open-reconstruction/results.md'),
      ' / ', link('Raw trials (JSON)', path));

    function exportPacket() {
      const payload = models[checkpoint.value].messages[context.value][target.value][packet.value];
      const trace = `exp009-${checkpoint.value}-${context.value}-${protocol.targets.indexOf(target.value) + 1}`;
      const envelope = { sender: 'EXP-009 sender', receiver: 'EXP-009 listener', trace_id: trace,
        payload_type: 'neuralese_packet', payload };
      $('wire').textContent = payload;
      const anchor = $('export');
      if (anchor.href) URL.revokeObjectURL(anchor.href);
      anchor.href = URL.createObjectURL(new Blob([core.stringify(envelope, 2)], { type: 'application/json' }));
      anchor.download = `${trace}-${packet.value}.json`;
    }

    function update() {
      const model = models[checkpoint.value], scores = summary.models[checkpoint.value];
      const result = scores.reconstruction[listener.value][context.value];
      const trial = model.trials.find(row => row.context === context.value && row.prompt === listener.value && row.target === target.value);
      const answer = trial.channels.residual;
      $('sent').textContent = trial.target;
      $('channel-info').textContent = `Layer ${protocol.layer} residual / ${model.engine.d_model} dimensions`;
      $('received').textContent = core.show(answer.generated);
      $('outcome').textContent = `Exact token: ${answer.rank === 1 ? 'match' : 'miss'}. ` +
        `First word: ${answer.word === trial.target ? 'match' : 'miss'}. Target rank: ${answer.rank} of ${model.engine.vocab_size}.`;
      $('responses').replaceChildren();
      $('totals').replaceChildren();
      for (const [key, name] of Object.entries(channels)) {
        const response = trial.channels[key], total = result.channels[key];
        const style = key === 'residual' ? 'residual' : '';
        appendRow('responses', headers[0], style, [cell(name), cell(core.show(response.top_token)),
          cell(response.word ?? 'None'), cell(response.rank), cell(probability(response.target_p)), cell(response.kl_bits.toFixed(4))]);
        appendRow('totals', headers[1], style, [cell(name), meter(total.exact, result.trials),
          meter(total.words, result.trials), cell(probability(total.target_p)), cell(total.kl_bits.toFixed(4))]);
      }
      $('selection').textContent = `${promptName(summary.selected)} was selected on ${protocol.calibration.length} separate ` +
        `English words per model. ${summary.passed ? 'Both models passed calibration.' : 'Calibration failed; exploratory only.'} ` +
        `Showing ${listener.value === summary.selected ? 'the selected listener' : 'an alternate listener'}: ${promptName(listener.value)}.`;
      $('sender-input').textContent = protocol.senders[context.value].replace('{}', trial.target);
      const examples = protocol.examples[listener.value].map(word => protocol.example.replaceAll('{word}', word)).join('');
      $('listener-input').textContent = (listener.value === 'instruction' ? protocol.instruction : '') + examples +
        protocol.listener.replace('{}', protocol.placeholder);
      $('identity').textContent = `${model.engine.model} / ${model.engine.revision} / weights SHA-256: ${model.engine.fingerprint}`;
      const { misses, variants, follows_last: follows } = scores.bridge;
      $('contrast').textContent = `Of ${misses} original misses, ${variants.blue_red.misses_now_last} produced red ` +
        `after the examples were reversed, and ${variants.red_pen.misses_now_last} produced pen when pen replaced blue. ` +
        `The prediction ${follows ? 'passed' : 'failed'}.`;
      exportPacket();
    }

    for (const field of [checkpoint, context, listener, target]) field.onchange = update;
    packet.onchange = exportPacket;
    update();
    $('study').hidden = false;
    $('load-state').hidden = true;
  }

  async function main() {
    const manifest = await load('data/site.json');
    const path = manifest.data.open_reconstruction[0];
    render(await load(path), manifest, path);
  }

  main().catch(error => { $('load-state').textContent = `Unable to load the recorded trials: ${error.message}`; });
})();