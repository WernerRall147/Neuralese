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
  const firstLine = reply => reply.text.split(/[\r\n]/, 1)[0].trim() || (reply.ended && !reply.text ? 'Immediate stop' : 'Empty first line');
  const continuation = (label, output) => `${label}: ${core.show(output.text)}\n${output.ids.join(' ')} (${output.ended ? 'stop' : 'token limit'})`;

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
      $('received').textContent = firstLine(reply);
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
        continuations.push(continuation(label, output));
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

  function renderCalibration({ gates, provenance }, frozen) {
    const { protocol } = provenance;
    const field = $('written-checkpoint');
    const ratio = (score, metric = 'accepted') => `${score[metric]}/${score.trials}`;
    $('gate-rule').textContent = `Required: ${protocol.selection_min}/${protocol.selection.length} on selection and ` +
      `${protocol.validation_min}/${protocol.validation.length} on held-out names. Accepted answers start with the use or a fixed phrase. ` +
      'Exact counts the canonical word first. Only the winning prompt saw the held-out names.';
    $('freeze-id').textContent = `Written record SHA-256 (LF): ${provenance.calibration_lf_sha256}`;
    for (const [slug, gate] of Object.entries(gates)) {
      const name = provenance.checkpoints[slug].model.split('/').pop().replace(/-Instruct$/, '');
      field.append(option(slug, name));
      const status = gate.qualified ? 'replayed' : 'not replayed';
      $('decision').append(el('span', { text: `${name}: ${ratio(gate.validation)} held out, ${status}.` }), ' ');
    }
    field.value = $('checkpoint').value;
    function review() {
      const gate = gates[field.value];
      $('gate-scores').replaceChildren();
      for (const [name, score] of Object.entries(gate.selection)) {
        const selected = name === gate.winner;
        appendRow('gate-scores', selected ? 'residual' : '', [cell(name), cell(ratio(score)), cell(ratio(score, 'strict')),
          cell(selected ? ratio(gate.validation) : 'Not run'), cell(selected ? ratio(gate.validation, 'strict') : 'Not run')]);
      }
      $('validation-heading').textContent = `Held out: ${gate.winner} / ${gate.qualified ? 'qualified' : 'not qualified'}`;
      $('validation-rows').replaceChildren();
      frozen.models[field.value].validation.replies.forEach((reply, index) => {
        const item = protocol.validation[index];
        appendRow('validation-rows', '', [cell(item.object), cell(firstLine(reply)), cell(item.use)]);
      });
    }
    field.onchange = review;
    review();
  }

  function renderReuse({ models, provenance, gates }) {
    const items = provenance.items ?? provenance.protocol.items;
    const checkpoint = $('checkpoint'), target = $('target'), wording = $('wording');
    const site = $('position'), scope = $('scope'), packet = $('packet-channel');
    const labels = { real: 'Real packet', blank: 'Blank', random: 'Random vector', swapped: 'Swapped packet',
      word: 'Word-only', label: 'Written name', clue: 'Written clue' };
    if (!gates) {
      const passed = Object.values(models).every(model => model.summary.passed);
      $('decision').textContent = `Primary use prediction: ${passed ? 'passed' : 'failed'}. `;
      for (const item of checkpoint.options) {
        const result = models[item.value].summary.answer.absent;
        $('decision').append(el('span', { text: `${item.text}: ${result.channels.real.strict}/${result.trials}.` }), ' ');
      }
    }
    $('target-label').textContent = 'Source object';
    $('sent-label').textContent = gates ? 'Written name: reply' : 'EXP-010: Name';
    $('received-label').textContent = gates ? 'Packet: first word' : 'EXP-011: Use';
    $('all-words').textContent = 'Use and naming scores';
    setHeaders('responses', 'Recorded answer and offline use rankings for the selected clue',
      ['Input', 'First line', 'First word', 'Use rank', 'Use probability', 'Best use']);
    setHeaders('totals', 'Generated words and restricted rankings for the selected group',
      ['Input', 'Correct use', 'Mentions', 'Object first', `Best of ${items.length}`]);
    if (models['qwen2.5-0.5b']) checkpoint.value = 'qwen2.5-0.5b';
    checkpoint.disabled = checkpoint.options.length === 1;
    if (gates) site.options[1].text = 'Earlier item';
    for (const item of items) target.append(option(item.object, item.object));
    target.value = 'compass';
    for (const channel of ['real', 'random', 'swapped']) packet.append(option(channel, labels[channel]));

    function scores() {
      const summary = models[checkpoint.value].summary[site.value][scope.value];
      const switches = summary.prior_named ? `${summary.switches}/${summary.prior_named} previously correct names switched to the intended use.` :
        'No correct names in the original run for this group.';
      $('selection').textContent = `${checkpoint.selectedOptions[0].text}, ${site.selectedOptions[0].text.toLowerCase()}. ` +
        `${switches} Word-only fallbacks to blank: ${summary.word_fallbacks}/${summary.trials}.`;
      $('totals').replaceChildren();
      for (const [channel, label] of Object.entries(labels)) {
        const counts = summary.channels[channel];
        appendRow('totals', channel === 'real' ? 'residual' : '', [cell(label),
          ...['strict', 'mention', 'named', 'restricted'].map(key => meter(counts[key], summary.trials))]);
      }
    }

    function update() {
      const model = models[checkpoint.value], item = items[target.selectedIndex];
      const row = model.trials[target.selectedIndex * 2 + Number(wording.value)];
      const donor = model.trials[row.swapped_from];
      const replies = { ...row.responses[site.value], ...row.text, blank: model.blank,
        swapped: donor.responses[site.value].real };
      $('original-clue').replaceChildren(el('strong', { text: 'Original sender clue: ' }), row.clue);
      $('listener-input').textContent = gates ? gates[checkpoint.value].prompt : provenance.receiver;
      $('sent').textContent = gates ? firstLine(replies.label) : row.prior_word ?? 'No word';
      $('channel-info').textContent = `${gates ? 'Original packet' : 'Same packet'} / Layer ${model.layer} of ${model.engine.layers}`;
      $('received').textContent = gates ? replies.real.first ?? 'No word' : firstLine(replies.real);
      if (gates) {
        const { distinct_names: names, conditional } = model.written;
        const primary = model.summary.answer.absent;
        const accepted = conditional.accepted;
        const fraction = accepted.trials ? `${accepted.hits}/${accepted.trials}` : 'n/a';
        $('name-comparison').textContent = `Written study names: ${names.accepted}/${names.trials} accepted. ` +
          `On primary trials where the written name worked, packets scored ${fraction} by the same rule. ` +
          `Exact primary hits: ${model.previous.real.strict}/${primary.trials} before calibration, ${primary.channels.real.strict}/${primary.trials} after.`;
      }
      const exposure = row.literal ? 'Clue contains the use word.' : 'Clue omits the use word.';
      const primary = !row.literal && site.value === 'answer';
      $('outcome').textContent = `Target use: ${item.use}. First word: ${replies.real.first === item.use ? 'match' : 'miss'}. ` +
        `${exposure} ${primary ? 'Primary trial' : 'Diagnostic only'}. Swapped source: ${items[Math.floor(row.swapped_from / 2)].object}.`;
      $('responses').replaceChildren();
      const continuations = [];
      for (const [channel, label] of Object.entries(labels)) {
        const reply = replies[channel], use = reply.uses[item.use];
        const ranked = Object.keys(reply.uses).sort((left, right) => reply.uses[right].logp - reply.uses[left].logp);
        const best = reply.uses[ranked[0]].logp === reply.uses[ranked[1]].logp ? 'Tie' : ranked[0];
        const name = channel === 'word' && row.word_fallback ? 'Word-only (blank)' : label;
        appendRow('responses', channel === 'real' ? 'residual' : '', [cell(name), cell(firstLine(reply)),
          cell(reply.first ?? 'No word'), cell(use.rank), cell(probability(Math.exp(use.logp))), cell(best)]);
        continuations.push(continuation(name, reply));
      }
      $('continuations').textContent = continuations.join('\n\n');
      $('identity').textContent = `${model.engine.model} / ${model.engine.revision} / weights SHA-256: ${model.engine.fingerprint}`;
      packet.onchange = () => {
        const source = packet.value === 'swapped' ? donor : row;
        const channel = packet.value === 'random' ? 'random' : 'real';
        $('sender-input').textContent = provenance.source_sender.replace('{clue}', source.clue);
        $('packet-source').textContent = `EXP-010 row ${source.source_row} / ${channel} / wire SHA-256: ${source.sha256[channel]}`;
        download({ sender: 'EXP-010 sender', receiver: gates ? 'EXP-012 listener' : 'EXP-011 listener',
          payload_type: 'neuralese_packet', payload: source.packets[channel] }, gates ? 'exp012-packet.json' : 'exp011-packet.json');
      };
      packet.onchange();
      scores();
    }
    for (const field of [checkpoint, target, wording, site]) field.onchange = update;
    scope.onchange = scores;
    update();
  }

  function renderInjection({ provenance, summary, trials, blank, self }) {
    const { protocol, items, engine, receiver, template } = provenance;
    const target = $('target'), capture = $('capture'), site = $('position'), packet = $('packet-channel');
    const sources = { word: 'Object word', colon: 'Use colon' };
    const sites = { answer: 'Answer colon', description: 'Item slot' };
    const channels = { real: 'Real packet', blank: 'Blank', self: 'Self', random: 'Random vector', swapped: 'Swapped packet' };
    const { cells, decisions, written } = summary;
    const count = written.trials;
    const decision = name => `${decisions[name].passed ? 'passed' : 'failed'} (${cells[name].answer.real.accepted}/${count} accepted)`;
    $('decision').textContent = `Word to answer: ${decision('word')}. Colon to answer: ${decision('colon')}.`;
    $('checkpoint').disabled = true;
    $('target-label').textContent = 'Written object';
    for (const item of items) target.append(option(item.object, item.object));
    target.value = protocol.primary.object;
    site.options[1].text = sites.description;
    for (const name of ['real', 'self', 'random', 'swapped']) packet.append(option(name, channels[name]));
    $('listener-input').textContent = receiver;
    $('identity').textContent = `${engine.model} / ${engine.revision} / weights SHA-256: ${engine.fingerprint}`;
    $('all-words').textContent = 'Capture and replacement positions';
    $('selection').textContent = `Written baseline: ${written.accepted}/${count} accepted, ${written.strict}/${count} exact. ` +
      'The last column counts accepted hits only where the written input worked.';
    setHeaders('responses', 'Control responses and scores for the selected intervention',
      ['Input', 'First word', 'Use rank', 'Use probability', 'Accepted', 'Exact']);
    setHeaders('totals', 'Real packet outcomes for all four interventions',
      ['Capture / replacement', 'Accepted', 'Exact', 'Agreement', 'Written hits']);

    function markLine(id, prompt, span, colon) {
      const line = prompt.split('\n').at(-1);
      const start = colon ? line.length - 1 : line.indexOf(span);
      const end = start + (colon ? 1 : span.length);
      $(id).replaceChildren(line.slice(0, start), el('mark', { text: line.slice(start, end) }), line.slice(end));
    }

    function update() {
      const index = target.selectedIndex, item = items[index], row = trials[index], donor = trials[row.swapped_from];
      const source = capture.value, position = site.value;
      const outputs = row.responses[source][position], totals = cells[source][position];
      const replies = { ...outputs, blank, self: self[position].reply, swapped: donor.responses[source][position].real };
      const sourcePrompt = template.replace('{input}', item.object);
      const pieces = row.source_positions.word - protocol.positions.description + 1;
      const split = source === 'word' && pieces > 1 ? ` (last of ${pieces} name tokens)` : '';
      markLine('capture-line', sourcePrompt, item.object, source === 'colon');
      markLine('patch-line', receiver, 'unknown', position === 'answer');
      for (const [name, id] of [['word', 'sent'], ['colon', 'received']]) {
        $(`${id}-label`).textContent = `From ${sources[name].toLowerCase()}`;
        const first = row.responses[name][position].real.first;
        $(id).textContent = first === null ? 'No word' : core.show(first);
        $(id).parentElement.classList.toggle('active-source', name === source);
      }
      $('channel-info').textContent = `${sites[position]} / Layer ${protocol.layer} of ${engine.layers}`;
      $('outcome').textContent = `Target use: ${item.use}. Written reply: ${row.written.first ?? 'No word'}. ` +
        `Capture: ${sources[source].toLowerCase()} at ${row.source_positions[source]}${split}. Replacement: ${protocol.positions[position]}.`;
      $('responses').replaceChildren();
      const continuations = [continuation('Written baseline', row.written)];
      for (const [name, label] of Object.entries(channels)) {
        const reply = replies[name], use = reply.uses[item.use], score = totals[name];
        appendRow('responses', name === 'real' ? 'residual' : '', [cell(label), cell(reply.first ?? 'No word'),
          cell(use.rank), cell(probability(Math.exp(use.logp))), meter(score.accepted, count), meter(score.strict, count)]);
        continuations.push(continuation(label, reply));
      }
      if (outputs.unrounded) continuations.push(continuation('Unrounded', outputs.unrounded));
      $('continuations').textContent = continuations.join('\n\n');
      $('control-note').textContent = `First word, use rank and probability refer to ${item.object}. Scores cover all objects. ` +
        `Self replaces the receiver's state with its own rounded state. Swapped source: ${items[row.swapped_from].object}.` +
        (outputs.unrounded ? ` Unrounded first word: ${core.show(outputs.unrounded.first)}.` : '');
      $('totals').replaceChildren();
      for (const [name, sourceLabel] of Object.entries(sources)) {
        for (const [dest, destLabel] of Object.entries(sites)) {
          const result = cells[name][dest].real;
          appendRow('totals', name === source && dest === position ? 'residual' : '',
            [cell(`${sourceLabel} / ${destLabel}`), meter(result.accepted, count), meter(result.strict, count),
              meter(result.agreement, count), written.accepted ? meter(result.among_written, written.accepted) : cell('n/a')]);
        }
      }
      packet.onchange = () => {
        const owner = packet.value === 'swapped' ? row.swapped_from : index;
        const own = packet.value === 'self';
        const payload = own ? self[position].packet : trials[owner].packets[source][packet.value === 'random' ? 'random' : 'real'];
        $('sender-input').textContent = own ? receiver : template.replace('{input}', items[owner].object);
        const token = own ? protocol.positions[position] : trials[owner].source_positions[source];
        const origin = packet.value === 'random' ? 'Random direction matched to the source norm' : channels[packet.value];
        $('packet-source').textContent = `${origin} / source index ${token} / ${engine.d_model} ${protocol.dtype} values`;
        download({ sender: 'EXP-013 sender', receiver: 'EXP-013 listener',
          payload_type: 'neuralese_packet', payload }, 'exp013-packet.json');
      };
      packet.onchange();
    }
    for (const field of [target, capture, site]) field.onchange = update;
    update();
  }

  async function main() {
    const requested = new URLSearchParams(location.search).get('study');
    const studies = {
      written: { data: 'open_reconstruction', finding: 'F-018', render: renderWritten },
      clues: { data: 'derived_concepts', finding: 'F-019', render: renderClues },
      reuse: { data: 'packet_reuse', finding: 'F-020', render: renderReuse },
      calibrated: { data: 'use_calibration', finding: 'F-021', render: renderReuse },
      injection: { data: 'injection_control', finding: 'F-022', render: renderInjection }
    };
    const mode = Object.hasOwn(studies, requested) ? requested : 'written';
    const study = studies[mode];
    $(`${mode}-link`).setAttribute('aria-current', 'page');
    for (const part of document.querySelectorAll('[data-study]')) {
      const modes = part.dataset.study.split(' ');
      part.hidden = !modes.includes(mode) && !(mode === 'calibrated' && modes.includes('reuse'));
    }
    if (mode === 'injection') {
      document.title = 'Written-state injection controls | Neuralese';
      $('content').classList.add('clues', 'reuse', 'injection');
      $('question').textContent = 'Does the capture point change the answer?';
      $('setup').textContent = 'Recorded first words from the same receiver. One state came from the written name, the other from the later colon after the use cue.';
    } else if (mode === 'calibrated') {
      document.title = 'Calibrated use questions | Neuralese';
      $('content').classList.add('clues', 'reuse', 'calibrated');
      $('question').textContent = 'Can the calibrated receiver tell us the use?';
      $('setup').textContent = 'Recorded trials. Only receivers that passed on unrelated written names got the original packets.';
    } else if (mode === 'reuse') {
      document.title = 'Same packet, different question | Neuralese';
      $('content').classList.add('clues', 'reuse');
      $('question').textContent = 'What is this object used for?';
      $('setup').textContent = 'Recorded trials. The vector was captured before the naming answer. A fresh receiver got those same bytes and a use question, without the name or the clue.';
    } else if (mode === 'clues') {
      document.title = 'Word recovery from a clue | Neuralese';
      $('content').classList.add('clues');
      $('question').textContent = 'Can a vector carry a word the sender never saw?';
      $('setup').textContent = 'Recorded trials. The sender saw a clue, not the answer. The receiver shared its weights and got one pre-answer vector. Its prompt used "Description: unknown".';
    }
    const manifest = await load('data/site.json');
    const path = manifest.data[study.data][0];
    const data = await load(path);
    const checkpoints = data.models ?? { [data.provenance.protocol.checkpoint]: data.provenance };
    for (const [slug, model] of Object.entries(checkpoints)) {
      $('checkpoint').append(option(slug, model.engine.model.split('/').pop().replace(/-Instruct$/, '')));
    }
    const base = `https://github.com/${manifest.build.repository}/blob/${manifest.build.commit || 'main'}/`;
    const finding = manifest.findings.find(item => item.id === study.finding);
    const protocol = base + finding.experiments[0].path;
    const link = (text, href) => el('a', { text, attrs: { href } });
    $('sources').append('Measured, one run. ', link(finding.id, base + finding.path),
      ' / ', link('Protocol', protocol), ' / ', link('Full report', protocol.replace(/README\.md$/, 'results.md')),
      ' / ', link('Raw trials (JSON)', path));
    if (study.render === renderReuse) $('sources').append(' / ', link('Original packets (JSON)', manifest.data.derived_concepts[0]));
    if (mode === 'injection') $('sources').append(' / ', link('Frozen receiver', 'reconstruction.html?study=calibrated'));
    study.render(data);
    if (mode === 'calibrated') {
      const freeze = manifest.data.written_calibration[0];
      $('sources').append(' / ', link('Written freeze (JSON)', freeze), ' / ', link('EXP-011', 'reconstruction.html?study=reuse'));
      renderCalibration(data, await load(freeze));
    }
    $('study').hidden = false;
    $('load-state').hidden = true;
  }

  main().catch(error => { $('load-state').textContent = `Unable to load the recorded trials: ${error.message}`; });
})();