/*
 * Rendering for the Neuralese website: probability transcripts, layer transcripts, layer
 * profiles and small SVG charts. No dependencies. Untrusted text is only ever written with
 * textContent, never as HTML, and styles are set through CSSOM so the strict
 * Content-Security-Policy (no inline styles or scripts) holds.
 */
(function (root) {
  'use strict';

  const core = root.NeuraleseCore;
  const SVG_NS = 'http://www.w3.org/2000/svg';
  const PALETTE = ['#79e1c4', '#ffcd8b', '#9db7ff', '#ff9fb2', '#c9a7ff', '#a3e37a'];

  function el(tag, options = {}, children = []) {
    const node = document.createElement(tag);
    if (options.className) node.className = options.className;
    if (options.text !== undefined && options.text !== null) node.textContent = String(options.text);
    for (const [name, value] of Object.entries(options.attrs || {})) {
      if (value !== null && value !== undefined && value !== false) node.setAttribute(name, value === true ? '' : String(value));
    }
    for (const child of [].concat(children)) {
      if (child !== null && child !== undefined && child !== false) node.append(child);
    }
    return node;
  }

  function svgEl(tag, attrs = {}, children = []) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [name, value] of Object.entries(attrs)) {
      if (value !== null && value !== undefined) node.setAttribute(name, String(value));
    }
    for (const child of [].concat(children)) {
      if (child !== null && child !== undefined) node.append(child);
    }
    return node;
  }

  const pct = (value, digits = 0) => (value === null || value === undefined ? '–' : `${(100 * value).toFixed(digits)}%`);
  const fixed = (value, digits = 2) => (value === null || value === undefined ? '–' : Number(value).toFixed(digits));
  const showToken = token => core.show(token).slice(1, -1);
  const cellText = token => (token.trim() ? showToken(token) : showToken(token).replace(/ /g, '·'));
  const confidence = p => `hsl(${Math.round(120 * p)} 55% ${22 + Math.round(10 * p)}%)`;
  const streamText = token => (token === '' ? '∅' : token.replace(/\r/g, '␍').replace(/\n/g, '↵\n').replace(/\t/g, '⇥\t'));

  function statList(pairs) {
    const list = el('dl', { className: 'stats' });
    for (const [label, value] of pairs) {
      list.append(el('div', {}, [el('dt', { text: label }), el('dd', { text: value })]));
    }
    return list;
  }

  function collapsible(summary, content, open = false) {
    return el('details', { attrs: { open } }, [el('summary', { text: summary }), content]);
  }

  function bars(options) {
    const list = el('ul', { className: 'bars' });
    for (const option of options) {
      const bar = el('span', { className: 'bar' });
      bar.style.width = `${Math.max(0.5, 100 * Math.min(1, option.p))}%`;
      list.append(el('li', { className: option.chosen ? 'chosen' : '' }, [
        el('code', { text: option.token === '' ? '∅' : showToken(option.token) }),
        el('span', { className: 'track' }, [bar]),
        el('span', { className: 'value', text: fixed(option.p, 3) }),
      ]));
    }
    return list;
  }

  // ------------------------------------------------------ probability transcript

  function stepTooltip(step) {
    return `p = ${fixed(step.p, 3)} · entropy ≥ ${fixed(step.entropy_bits_lower_bound)} bits\n` +
      step.alternatives.slice(0, 5).map(alt => `${showToken(alt.token)}  ${fixed(alt.p, 3)}`).join('\n');
  }

  function stepDetails(step, index) {
    const box = el('div', { className: 'step' });
    box.append(el('h4', { text: `Token ${index + 1}: “${showToken(step.token)}”${step.branch ? ' · branch point' : ''}` }));
    box.append(statList([
      ['probability', fixed(step.p, 3)],
      ['surprisal', step.surprisal_bits === null || step.surprisal_bits === undefined ? 'outside the reported top' : `${fixed(step.surprisal_bits)} bits`],
      ['entropy ≥', `${fixed(step.entropy_bits_lower_bound)} bits`],
      ['rank', step.rank === null || step.rank === undefined ? 'not in the reported top' : String(step.rank)],
      ['margin, 1st vs 2nd', step.margin_bits === null || step.margin_bits === undefined ? '–' : `${fixed(step.margin_bits)} bits`],
    ]));
    box.append(bars([{ token: step.token, p: step.p, chosen: true }, ...step.alternatives]));
    box.append(el('p', {
      className: 'note',
      text: `${pct(Math.max(0, 1 - step.visible_mass))} of the probability lies outside the alternatives that were reported.`,
    }));
    return box;
  }

  function modelName(model) {
    if (typeof model === 'string') return model;
    if (model && typeof model === 'object' && typeof model.model === 'string') {
      return model.revision ? `${model.model} @ ${String(model.revision).slice(0, 8)}` : model.model;
    }
    return 'unknown model';
  }

  function probabilityView(result) {
    const s = result.summary;
    const wrap = el('div', { className: 'transcript' });
    const source = result.source_format || 'local engine';
    wrap.append(el('p', { className: 'meta', text: `${modelName(result.model)} · ${source} · ${s.tokens} tokens` }));
    wrap.append(statList([
      ['perplexity', s.perplexity === null ? 'n/a' : fixed(s.perplexity)],
      ['mean entropy ≥', `${fixed(s.mean_entropy_bits_lower_bound)} bits`],
      ['visible mass', pct(s.mean_visible_mass)],
      ['branch points', `${s.branch_points.length} of ${s.tokens}`],
    ]));
    if (s.tokens_outside_reported_top) {
      wrap.append(el('p', {
        className: 'note',
        text: `${s.tokens_outside_reported_top} chosen tokens were outside the reported alternatives (sentinel logprob); they are excluded from perplexity.`,
      }));
    }
    wrap.append(el('p', {
      className: 'legend',
      text: 'Colour shows how probable each chosen token was, from red (unlikely) to green (near certain). ' +
        'A dashed outline marks a branch point, where the model was torn. Select a token to see what competed with it.',
    }));
    const stream = el('div', { className: 'stream', attrs: { role: 'group', 'aria-label': 'Generated tokens' } });
    const details = el('div', { className: 'details', attrs: { 'aria-live': 'polite' } });
    const spans = result.steps.map((step, index) => {
      const span = el('span', {
        className: `tok${step.branch ? ' branch' : ''}`,
        text: streamText(step.token),
        attrs: {
          tabindex: 0, role: 'button', title: stepTooltip(step),
          'aria-label': `Token ${index + 1}, “${showToken(step.token)}”, probability ${fixed(step.p)}${step.branch ? ', branch point' : ''}`,
        },
      });
      span.style.backgroundColor = confidence(Math.min(1, step.p));
      return span;
    });
    const select = index => {
      spans.forEach(span => span.classList.remove('selected'));
      spans[index].classList.add('selected');
      details.replaceChildren(stepDetails(result.steps[index], index));
    };
    spans.forEach((span, index) => {
      span.addEventListener('click', () => select(index));
      span.addEventListener('keydown', event => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          select(index);
        }
      });
    });
    stream.append(...spans);
    wrap.append(stream, details);
    select(s.branch_points.length ? s.branch_points[0] : 0);
    wrap.append(collapsible('Superposition text: every branch point as {chosen|alternatives}',
      el('pre', { className: 'superposition', text: core.superposition(result.steps) })));
    wrap.append(collapsible('What this shows, and what it does not',
      el('ul', {}, (result.limitations || core.LIMITATIONS).map(text => el('li', { text })))));
    return wrap;
  }

  // ------------------------------------------------------------ layer transcript

  function layerView(transcript, title = 'Layer transcript') {
    const wrap = el('div', { className: 'layers' });
    const count = transcript.tokens.length;
    wrap.append(el('p', {
      className: 'meta',
      text: `${title} · ${modelName(transcript.model)} · ${transcript.layers.length} residual states × ${count} positions`,
    }));
    wrap.append(el('p', {
      className: 'legend',
      text: 'Each cell is the logit lens: what the model would predict next if it stopped at that layer (top row: ' +
        'the final layer; bottom: the embeddings). Brighter means more confident. The last row is the layer from ' +
        'which the prediction stops changing. Select a cell for the alternatives.',
    }));
    const choices = [12, 24, 48].filter(n => n < count).concat([count]);
    const picker = el('select', { attrs: { 'aria-label': 'Positions to show' } },
      choices.map(n => el('option', { text: n === count ? `all ${count} positions` : `last ${n} positions`, attrs: { value: n } })));
    picker.value = String(choices.find(n => n >= Math.min(count, 24)));
    const grid = el('div', { className: 'grid' });
    const details = el('div', { className: 'details', attrs: { 'aria-live': 'polite' } });
    const layers = [...transcript.layers].reverse();
    const draw = () => {
      const shown = Number(picker.value);
      const start = count - shown;
      const table = el('table', { attrs: { 'aria-label': 'Layer transcript. Use the arrow keys to move between cells.' } });
      const head = el('tr', {}, [el('th', { text: 'layer', attrs: { scope: 'col' } })]);
      transcript.tokens.slice(start).forEach(t => head.append(el('th', { text: cellText(t.token), attrs: { scope: 'col', title: showToken(t.token) } })));
      table.append(el('thead', {}, [head]));
      const body = el('tbody');
      for (const row of layers) {
        const tr = el('tr', {}, [el('th', { text: String(row.layer), className: 'layer', attrs: { scope: 'row' } })]);
        row.positions.slice(start).forEach((entry, k) => {
          const best = entry.top[0];
          const td = el('td', { text: cellText(best.token), attrs: { tabindex: -1, 'data-layer': row.layer, 'data-position': start + k } });
          td.style.backgroundColor = `rgba(121, 225, 196, ${Math.min(1, best.p).toFixed(3)})`;
          if (best.p > 0.55) td.classList.add('light');
          td.title = entry.top.map(t => `${showToken(t.token)}  ${fixed(t.p, 3)}`).join('\n') +
            `\nentropy ${fixed(entry.entropy_bits)} bits · KL to final ${fixed(entry.kl_to_final_bits)} bits`;
          tr.append(td);
        });
        body.append(tr);
      }
      const converge = el('tr', { className: 'converge' }, [el('th', { text: 'settles', className: 'layer', attrs: { scope: 'row' } })]);
      transcript.convergence_layer.slice(start).forEach(c => converge.append(el('td', { text: String(c) })));
      body.append(converge);
      table.append(body);
      grid.replaceChildren(table);
      const first = grid.querySelector('td[data-layer]');
      if (first) first.setAttribute('tabindex', '0');
    };
    const select = cell => {
      grid.querySelectorAll('td[data-layer]').forEach(td => {
        td.classList.remove('selected');
        td.setAttribute('tabindex', '-1');
      });
      cell.classList.add('selected');
      cell.setAttribute('tabindex', '0');
      const layer = Number(cell.dataset.layer);
      const position = Number(cell.dataset.position);
      const entry = transcript.layers.find(row => row.layer === layer).positions[position];
      const box = el('div', { className: 'step' });
      box.append(el('h4', { text: `Layer ${layer}, after “${showToken(transcript.tokens[position].token)}” (position ${position})` }));
      box.append(statList([
        ['entropy', `${fixed(entry.entropy_bits)} bits`],
        ['KL to the final layer', `${fixed(entry.kl_to_final_bits)} bits`],
      ]));
      box.append(bars(entry.top.map((t, k) => ({ token: t.token, p: t.p, chosen: k === 0 }))));
      details.replaceChildren(box);
    };
    const moves = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] };
    grid.addEventListener('click', event => {
      const cell = event.target.closest('td[data-layer]');
      if (cell) select(cell);
    });
    grid.addEventListener('keydown', event => {
      const cell = event.target.closest('td[data-layer]');
      if (!cell) return;
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        select(cell);
        return;
      }
      const move = moves[event.key];
      if (!move) return;
      event.preventDefault();
      const rows = [...grid.querySelectorAll('tbody tr')].filter(tr => tr.querySelector('td[data-layer]'));
      const row = rows.indexOf(cell.parentElement) + move[0];
      const column = [...cell.parentElement.querySelectorAll('td[data-layer]')].indexOf(cell) + move[1];
      const target = rows[row] && rows[row].querySelectorAll('td[data-layer]')[column];
      if (target) {
        cell.setAttribute('tabindex', '-1');
        target.setAttribute('tabindex', '0');
        target.focus();
        select(target);
      }
    });
    picker.addEventListener('change', draw);
    draw();
    wrap.append(el('label', { className: 'inline', text: 'Show ' }, [picker]), grid, details);
    return wrap;
  }

  // ----------------------------------------------------------------- layer profile

  function profileView(profile) {
    const wrap = el('div', { className: 'profile' });
    const rows = profile.layers;
    const last = rows[rows.length - 1].layer;
    wrap.append(el('p', { className: 'meta', text: `Layer profile · ${modelName(profile.model)} · ${profile.tokens.length} tokens · layers 0–${last}` }));
    const summary = profile.summary || {};
    if (Number.isInteger(summary.prediction_from_layer)) {
      wrap.append(el('p', {
        text: `The logit lens agrees with the final layer on at least half of the positions from layer ${summary.prediction_from_layer}` +
          (Number.isInteger(summary.identity_until_layer) ? `; the current token stays the nearest input embedding through layer ${summary.identity_until_layer}.` : '.'),
      }));
    }
    const xTicks = ticks(0, last, 6);
    const grid = el('div', { className: 'chart-grid' });
    grid.append(lineChart({
      title: 'Logit lens agrees with the final layer',
      series: [{ name: 'agreement', points: rows.map(r => [r.layer, r.agrees_with_final]) }],
      xLabel: 'layer', yLabel: 'positions', xDomain: [0, last], yDomain: [0, 1], xTicks, yTicks: [0, 0.25, 0.5, 0.75, 1], yFormat: pct,
    }));
    grid.append(lineChart({
      title: 'Distance from the final prediction',
      series: [{ name: 'KL to final', color: PALETTE[1], points: rows.map(r => [r.layer, r.kl_to_final_bits]) }],
      xLabel: 'layer', yLabel: 'KL (bits)', xDomain: [0, last], yDomain: [0, niceMax(Math.max(...rows.map(r => r.kl_to_final_bits)))],
      xTicks, yTicks: ticks(0, niceMax(Math.max(...rows.map(r => r.kl_to_final_bits))), 5), yFormat: v => fixed(v, 0),
    }));
    const norms = rows.flatMap(r => [r.norm_position_0, r.norm_other_positions]);
    grid.append(lineChart({
      title: 'Residual norm: first position vs the rest',
      series: [
        { name: 'position 0', color: PALETTE[3], points: rows.map(r => [r.layer, r.norm_position_0]) },
        { name: 'other positions (mean)', color: PALETTE[2], points: rows.map(r => [r.layer, r.norm_other_positions]) },
      ],
      xLabel: 'layer', yLabel: 'norm (log scale)', xDomain: [0, last], yLog: true, yDomain: logDomain(norms),
      xTicks, yFormat: v => (v >= 1000 ? `${v / 1000}k` : String(v)),
    }));
    wrap.append(grid);
    return wrap;
  }

  // ------------------------------------------------------------------------ charts

  function niceMax(value) {
    if (!(value > 0) || !Number.isFinite(value)) return 1;
    const step = 10 ** Math.floor(Math.log10(value));
    const nice = Math.ceil(value / step) * step;
    return Number.isFinite(nice) && nice > 0 ? nice : value;
  }

  /** Round, evenly spaced ticks from `from` to `to`: at most count + 1 of them, whatever the data. */
  function ticks(from, to, count) {
    const raw = (to - from) / Math.max(1, count);
    if (!(raw > 0) || !Number.isFinite(raw)) return Number.isFinite(from) ? [from] : [];
    const unit = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map(m => m * unit).find(s => s >= raw && Number.isFinite(s)) || raw;
    const result = [];
    for (let k = Math.ceil(from / step); result.length <= count + 1; k += 1) {
      const v = k * step;
      if (v > to + step * 1e-9) break;
      result.push(Number(v.toPrecision(12)));
    }
    return result;
  }

  /** A log-scale domain from the power of ten below the smallest value to the one above the largest. */
  function logDomain(values) {
    const positive = values.filter(v => v > 0 && Number.isFinite(v));
    if (!positive.length) return [1, 10];
    const smallest = Math.min(...positive);
    const largest = Math.max(...positive);
    let low = 10 ** Math.floor(Math.log10(smallest));
    let high = 10 ** Math.ceil(Math.log10(largest));
    if (!(low > 0)) low = smallest;
    if (!Number.isFinite(high)) high = largest;
    return high > low ? [low, high] : [low, low * 10];
  }

  function legend(series) {
    const list = el('ul', { className: 'legend-list' });
    series.forEach((s, k) => {
      const swatch = svgEl('svg', { width: 26, height: 10, 'aria-hidden': 'true' }, [
        svgEl('line', { x1: 1, x2: 25, y1: 5, y2: 5, stroke: s.color || PALETTE[k % PALETTE.length], 'stroke-width': 3, 'stroke-dasharray': s.dash || null }),
      ]);
      list.append(el('li', {}, [swatch, el('span', { text: s.name })]));
    });
    return list;
  }

  function dataTable(series, xFormat, yFormat, xLabel, yLabel) {
    const table = el('table', { className: 'data' });
    table.append(el('thead', {}, [el('tr', {}, [
      el('th', { text: 'series', attrs: { scope: 'col' } }), el('th', { text: xLabel, attrs: { scope: 'col' } }),
      el('th', { text: yLabel, attrs: { scope: 'col' } }),
    ])]));
    const body = el('tbody');
    for (const s of series) {
      for (const [x, y, label] of s.points) {
        if (y === null || y === undefined) continue;
        body.append(el('tr', {}, [el('td', { text: s.name }), el('td', { text: label || xFormat(x) }), el('td', { text: yFormat(y) })]));
      }
    }
    table.append(body);
    return collapsible('Show the numbers', table);
  }

  /** A small responsive line chart. series: [{name, color?, dash?, points: [[x, y, label?]]}] */
  function lineChart(spec) {
    const {
      title, note, series, xLabel, yLabel, xDomain, yDomain, yLog = false, bands = [],
      xFormat = v => String(v), yFormat = v => String(v), width = 560, height = 300,
    } = spec;
    const xTicks = spec.xTicks || ticks(xDomain[0], xDomain[1], 5);
    const yTicks = spec.yTicks || (yLog ? logTicks(yDomain) : ticks(yDomain[0], yDomain[1], 4));
    const m = { top: 16, right: 16, bottom: 46, left: 58 };
    const innerW = width - m.left - m.right;
    const innerH = height - m.top - m.bottom;
    const [x0, x1] = xDomain;
    const [y0, y1] = yDomain;
    const sx = v => m.left + ((v - x0) / (x1 - x0 || 1)) * innerW;
    const sy = v => {
      const t = yLog ? (Math.log10(v) - Math.log10(y0)) / (Math.log10(y1) - Math.log10(y0)) : (v - y0) / (y1 - y0 || 1);
      return m.top + innerH - Math.max(0, Math.min(1, t)) * innerH;
    };
    const svg = svgEl('svg', { viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': `${title}. ${note || ''}`.trim(), class: 'chart-svg' });
    for (const band of bands) {
      svg.append(svgEl('rect', { x: sx(band.from), y: m.top, width: Math.max(2, sx(band.to) - sx(band.from)), height: innerH, class: 'band' }));
      if (band.label) svg.append(svgEl('text', { x: (sx(band.from) + sx(band.to)) / 2, y: m.top + 13, class: 'band-label', 'text-anchor': 'middle' }, [band.label]));
    }
    for (const t of yTicks) {
      const y = sy(t);
      svg.append(svgEl('line', { x1: m.left, x2: width - m.right, y1: y, y2: y, class: 'grid-line' }));
      svg.append(svgEl('text', { x: m.left - 8, y: y + 4, class: 'tick', 'text-anchor': 'end' }, [yFormat(t)]));
    }
    for (const t of xTicks) {
      const x = sx(t);
      svg.append(svgEl('line', { x1: x, x2: x, y1: m.top + innerH, y2: m.top + innerH + 5, class: 'axis' }));
      svg.append(svgEl('text', { x, y: m.top + innerH + 19, class: 'tick', 'text-anchor': 'middle' }, [xFormat(t)]));
    }
    svg.append(svgEl('line', { x1: m.left, x2: width - m.right, y1: m.top + innerH, y2: m.top + innerH, class: 'axis' }));
    svg.append(svgEl('text', { x: m.left + innerW / 2, y: height - 8, class: 'axis-label', 'text-anchor': 'middle' }, [xLabel]));
    svg.append(svgEl('text', { x: -(m.top + innerH / 2), y: 16, transform: 'rotate(-90)', class: 'axis-label', 'text-anchor': 'middle' }, [yLabel]));
    series.forEach((s, k) => {
      const color = s.color || PALETTE[k % PALETTE.length];
      const points = s.points.filter(([, y]) => y !== null && y !== undefined && (!yLog || y > 0));
      svg.append(svgEl('polyline', {
        points: points.map(([x, y]) => `${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join(' '),
        fill: 'none', stroke: color, 'stroke-width': 2.2, 'stroke-linejoin': 'round', 'stroke-dasharray': s.dash || null,
      }));
      for (const [x, y, label] of points) {
        svg.append(svgEl('circle', { cx: sx(x).toFixed(1), cy: sy(y).toFixed(1), r: 2.8, fill: color }, [
          svgEl('title', {}, [`${s.name} · ${label || xFormat(x)}: ${yFormat(y)}`]),
        ]));
      }
    });
    const figure = el('figure', { className: 'chart' }, [el('figcaption', { text: title }), svg, legend(series)]);
    if (note) figure.append(el('p', { className: 'chart-note', text: note }));
    figure.append(dataTable(series, xFormat, yFormat, xLabel, yLabel));
    return figure;
  }

  function logTicks([low, high]) {
    if (!(low > 0) || !(high >= low) || !Number.isFinite(high)) return [];
    const first = Math.ceil(Math.log10(low));
    const last = Math.floor(Math.log10(high));
    const stride = Math.max(1, Math.ceil((last - first + 1) / 8));
    const result = [];
    for (let e = first; e <= last; e += stride) result.push(10 ** e);
    return result;
  }

  /** One row per model: a bar for a depth range and a marker for a single depth. */
  function rangeStrip(spec) {
    const { title, note, rows, rangeLabel, markerLabel, width = 560 } = spec;
    const m = { top: 8, right: 16, bottom: 40, left: 150 };
    const rowHeight = 30;
    const height = m.top + m.bottom + rows.length * rowHeight;
    const innerW = width - m.left - m.right;
    const sx = v => m.left + v * innerW;
    const svg = svgEl('svg', { viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': `${title}. ${note || ''}`.trim(), class: 'chart-svg' });
    for (const t of [0, 0.2, 0.4, 0.6, 0.8, 1]) {
      svg.append(svgEl('line', { x1: sx(t), x2: sx(t), y1: m.top, y2: height - m.bottom, class: 'grid-line' }));
      svg.append(svgEl('text', { x: sx(t), y: height - m.bottom + 18, class: 'tick', 'text-anchor': 'middle' }, [t.toFixed(1)]));
    }
    svg.append(svgEl('text', { x: m.left + innerW / 2, y: height - 6, class: 'axis-label', 'text-anchor': 'middle' }, ['relative depth (layer ÷ number of layers)']));
    rows.forEach((row, k) => {
      const y = m.top + k * rowHeight + rowHeight / 2;
      const color = row.color || PALETTE[k % PALETTE.length];
      svg.append(svgEl('text', { x: m.left - 10, y: y + 4, class: 'row-label', 'text-anchor': 'end' }, [row.name]));
      if (row.range) {
        svg.append(svgEl('rect', { x: sx(row.range[0]), y: y - 7, width: Math.max(3, sx(row.range[1]) - sx(row.range[0])), height: 14, rx: 3, fill: color, 'fill-opacity': 0.35, stroke: color }, [
          svgEl('title', {}, [`${row.name} · ${rangeLabel}: ${row.range[0].toFixed(2)}–${row.range[1].toFixed(2)}`]),
        ]));
      }
      if (row.marker !== null && row.marker !== undefined) {
        const x = sx(row.marker);
        svg.append(svgEl('polygon', { points: `${x},${y - 8} ${x + 7},${y} ${x},${y + 8} ${x - 7},${y}`, fill: color, class: 'marker' }, [
          svgEl('title', {}, [`${row.name} · ${markerLabel}: ${row.marker.toFixed(2)}`]),
        ]));
      }
    });
    const key = el('ul', { className: 'legend-list' }, [
      el('li', {}, [el('span', { className: 'key-range' }), el('span', { text: rangeLabel })]),
      el('li', {}, [el('span', { className: 'key-marker' }), el('span', { text: markerLabel })]),
    ]);
    const table = el('table', { className: 'data' }, [
      el('thead', {}, [el('tr', {}, [el('th', { text: 'model' }), el('th', { text: rangeLabel }), el('th', { text: markerLabel })])]),
      el('tbody', {}, rows.map(row => el('tr', {}, [
        el('td', { text: row.name }),
        el('td', { text: row.range ? `${row.range[0].toFixed(2)}–${row.range[1].toFixed(2)}` : 'none' }),
        el('td', { text: row.marker === null || row.marker === undefined ? '–' : row.marker.toFixed(2) }),
      ]))),
    ]);
    const figure = el('figure', { className: 'chart' }, [el('figcaption', { text: title }), svg, key]);
    if (note) figure.append(el('p', { className: 'chart-note', text: note }));
    figure.append(collapsible('Show the numbers', table));
    return figure;
  }

  root.NeuraleseViews = Object.freeze({
    PALETTE, el, svgEl, pct, fixed, showToken, collapsible, statList,
    probabilityView, layerView, profileView, lineChart, rangeStrip, ticks, niceMax,
  });
})(globalThis);
