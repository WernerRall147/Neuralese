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
    const bar = el('progress', { attrs: { max: total, value, 'aria-hidden': 'true' } });
    return el('td', {}, [bar, `${value}/${total}`]);
  }

  function appendRow(id, style, values) {
    const body = $(id), headers = body.parentElement.tHead.rows[0].cells;
    values.forEach((item, index) => { if (index) item.dataset.label = headers[index].textContent; });
    body.append(el('tr', { className: style }, values));
  }

  function setHeaders(id, label, names) {
    const table = $(id).parentElement;
    table.setAttribute('aria-label', label);
    table.tHead.rows[0].replaceChildren(...names.map(text => el('th', { text, attrs: { scope: 'col' } })));
  }

  function download(envelope, filename) {
    $('wire').textContent = envelope.payload;
    const anchor = $('export');
    if (anchor.href) URL.revokeObjectURL(anchor.href);
    anchor.href = URL.createObjectURL(new Blob([core.stringify(envelope, 2)], { type: 'application/json' }));
    anchor.download = filename;
  }

  function renderWritten({ models, provenance, summary }) {
    const protocol = provenance.protocol;
    const checkpoint = $('checkpoint'), context = $('context'), listener = $('listener');
    const target = $('target'), packet = $('packet-channel');
    const promptName = name => {
      const examples = protocol.examples[name];
      return examples.length ? examples.join(' then ') : name === 'plain' ? 'No examples' : 'Direct instruction';
    };
    for (const [name, template] of Object.entries(protocol.senders)) {
      context.append(option(name, template.split(' {}')[0]));
    }
    for (const name of Object.keys(protocol.examples)) listener.append(option(name, promptName(name)));
    listener.value = summary.selected;
    for (const word of protocol.targets) target.append(option(word, word));
    for (const name of ['residual', 'expected', 'random']) packet.append(option(name, channels[name]));

    function exportPacket() {
      const payload = models[checkpoint.value].messages[context.value][target.value][packet.value];
      const trace = `exp009-${checkpoint.value}-${context.value}-${protocol.targets.indexOf(target.value) + 1}`;
      const envelope = { sender: 'EXP-009 sender', receiver: 'EXP-009 listener', trace_id: trace,
        payload_type: 'neuralese_packet', payload };
      download(envelope, `${trace}-${packet.value}.json`);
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
        appendRow('responses', style, [cell(name), cell(core.show(response.top_token)),
          cell(response.word ?? 'None'), cell(response.rank), cell(probability(response.target_p)), cell(response.kl_bits.toFixed(4))]);
        appendRow('totals', style, [cell(name), meter(total.exact, result.trials),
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
  }

  function renderClues({ models, provenance }) {
    const protocol = provenance.protocol;
    const checkpoint = $('checkpoint'), target = $('target'), wording = $('wording');
    const depth = $('depth'), packet = $('packet-channel');
    const labels = { real: 'Real packet', direct: 'Direct clue', blank: 'Blank', random: 'Random vector', swapped: 'Swapped packet' };
    const depths = { primary: 'Primary', early: 'Early', late: 'Late' };
    const passed = Object.values(models).every(model => model.summary.passed);
    $('decision').textContent = `Two-model prediction at primary depth: ${passed ? 'passed' : 'failed'}. `;
    for (const item of checkpoint.options) {
      const { trials, depths } = models[item.value].summary;
      $('decision').append(el('span', { text: `${item.text}: ${depths.primary.real.hits}/${trials}.` }), ' ');
    }
    $('sent-label').textContent = 'Sender clue';
    $('received-label').textContent = 'Receiver first line';
    $('all-words').textContent = 'Across checkpoints';
    $('selection').textContent = 'At the primary layer, each checkpoint had to beat all three controls and recover at least one label from both clues.';
    setHeaders('responses', 'First words for this pair and scores across all concepts at the selected depth',
      ['Channel', 'Clue A', 'Clue B', 'All clues', 'Both clues', 'Of direct hits']);
    setHeaders('totals', 'Direct and real packet hits at every depth', ['Checkpoint', 'Direct clue', 'Early', 'Primary', 'Late']);
    for (const item of checkpoint.options) {
      const { trials, depths, passed } = models[item.value].summary;
      const layers = protocol.models[item.value].layers;
      appendRow('totals', '', [cell(`${item.text}: ${passed ? 'passed' : 'failed'}`),
        cell(`${depths.primary.direct.hits}/${trials}`), ...['early', 'primary', 'late'].map(name =>
          cell(`${depths[name].real.hits}/${trials} (L${layers[name]})`))]);
    }
    checkpoint.value = 'qwen2.5-0.5b';
    for (const item of protocol.items) target.append(option(item.answer, item.answer));
    for (const channel of ['real', 'random', 'swapped']) packet.append(option(channel, labels[channel]));
    $('listener-input').textContent = protocol.receiver;

    function update() {
      const model = models[checkpoint.value], layers = protocol.models[checkpoint.value].layers;
      const item = protocol.items[target.selectedIndex], index = Number(wording.value);
      const pair = model.trials.filter(row => row.item === target.selectedIndex);
      const selected = pair[index], donor = model.trials[selected.swapped_from];
      const name = depth.value, scores = model.summary.depths[name];
      const cases = pair.map(row => ({ ...row.responses[name], direct: row.direct, blank: model.blank,
        swapped: model.trials[row.swapped_from].responses[name].real }));
      const reply = cases[index].real;
      $('sent').textContent = item.clues[index];
      $('channel-info').textContent = `Layer ${layers[name]} of ${model.engine.layers} / ${model.engine.d_model} ${protocol.dtype} values`;
      $('received').textContent = reply.text.split(/[\r\n]/, 1)[0].trim() || (reply.ended && !reply.text ? 'Immediate stop' : 'Empty first line');
      $('outcome').textContent = `Target: ${item.answer}. First word: ${reply.first === item.answer ? 'match' : 'miss'}. ` +
        `Swapped source: ${protocol.items[donor.item].answer}, ${wording.selectedOptions[0].text}.`;
      $('other-clue').textContent = `${wording.options[1 - index].text}: ${item.clues[1 - index]}`;
      const paired = protocol.items.filter((candidate, itemIndex) => candidate.clues.every((clue, clueIndex) =>
        model.trials[itemIndex * 2 + clueIndex].responses[name].real.first === candidate.answer));
      $('paired').textContent = `Matched both clues at layer ${layers[name]}: ${paired.map(item => item.answer).join(', ') || 'none'}.`;
      $('responses').replaceChildren();
      const continuations = [];
      for (const [channel, label] of Object.entries(labels)) {
        const score = scores[channel], output = cases[index][channel];
        appendRow('responses', channel === 'real' ? 'residual' : '', [cell(label),
          ...cases.map(result => cell(result[channel].first ?? 'No word')),
          meter(score.hits, model.summary.trials), meter(score.both, model.summary.concepts),
          scores.direct.hits ? meter(score.also_direct, scores.direct.hits) : cell('n/a')]);
        continuations.push(`${label}: ${core.show(output.text)}\n${output.ids.join(' ')} (${output.ended ? 'stop' : 'token limit'})`);
      }
      $('continuations').textContent = continuations.join('\n\n');
      $('identity').textContent = `${model.engine.model} / ${model.engine.revision} / weights SHA-256: ${model.engine.fingerprint}`;
      const wires = { ...selected.packets[name], swapped: donor.packets[name].real };
      packet.onchange = () => {
        const source = packet.value === 'swapped' ? donor : selected;
        const clue = protocol.items[source.item].clues[source.clue];
        $('sender-input').textContent = protocol.sender.replace('{clue}', clue);
        $('packet-source').textContent = packet.value === 'random' ? 'Random direction matched to the source norm before rounding.' :
          `${labels[packet.value]} from the final colon of the sender prompt above.`;
        download({ sender: 'EXP-010 sender', receiver: 'EXP-010 listener',
          payload_type: 'neuralese_packet', payload: wires[packet.value] }, 'exp010-packet.json');
      };
      packet.onchange();
    }

    function changeModel() {
      const previous = depth.value || 'primary';
      const layers = protocol.models[checkpoint.value].layers;
      depth.replaceChildren(...Object.entries(depths).map(([key, label]) => option(key, `${label}: ${layers[key]}`)));
      depth.value = previous;
      update();
    }
    for (const field of [target, wording, depth]) field.onchange = update;
    checkpoint.onchange = changeModel;
    changeModel();
  }

  async function main() {
    const clues = new URLSearchParams(location.search).get('study') === 'clues';
    const mode = clues ? 'clues' : 'written';
    $(`${mode}-link`).setAttribute('aria-current', 'page');
    for (const part of document.querySelectorAll('[data-study]')) part.hidden = part.dataset.study !== mode;
    if (clues) {
      document.title = 'Word recovery from a clue | Neuralese';
      $('content').classList.add('clues');
      $('question').textContent = 'Can a vector carry a word the sender never saw?';
      $('setup').textContent = 'Recorded trials. The sender saw a clue, not the answer. The receiver shared its weights and got one pre-answer vector. Its prompt used "Description: unknown".';
    }
    const manifest = await load('data/site.json');
    const path = (clues ? manifest.data.derived_concepts : manifest.data.open_reconstruction)[0];
    const data = await load(path);
    for (const [slug, model] of Object.entries(data.models)) {
      $('checkpoint').append(option(slug, model.engine.model.split('/').pop().replace(/-Instruct$/, '')));
    }
    const base = `https://github.com/${manifest.build.repository}/blob/${manifest.build.commit || 'main'}/`;
    const finding = manifest.findings.find(item => item.id === (clues ? 'F-019' : 'F-018'));
    const protocol = base + finding.experiments[0].path;
    const link = (text, href) => el('a', { text, attrs: { href } });
    $('sources').append('Measured, one run. ', link(finding.id, base + finding.path),
      ' / ', link('Protocol', protocol), ' / ', link('Full report', protocol.replace(/README\.md$/, 'results.md')),
      ' / ', link('Raw trials (JSON)', path));
    if (clues) renderClues(data);
    else renderWritten(data);
    $('study').hidden = false;
    $('load-state').hidden = true;
  }

  main().catch(error => { $('load-state').textContent = `Unable to load the recorded trials: ${error.message}`; });
})();