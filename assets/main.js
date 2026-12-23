// main.js — Datos, mapa y gráficos de Poniendo Ojos al Mar.
// Todo sale de data/web/pom.json (lo genera src/build_web_data.py).
(function () {
  'use strict';

  // ---------------- utilidades ----------------
  const $ = (q) => document.querySelector(q);
  const h = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  };
  const num = (v, d = 1) => (v == null || Number.isNaN(v) ? '—'
    : v.toLocaleString('es-ES', { minimumFractionDigits: d, maximumFractionDigits: d }));
  const signed = (v, d = 1) => (v == null ? '—' : (v > 0 ? '+' : v < 0 ? '−' : '') + num(Math.abs(v), d));
  // las horas del CSV se muestran tal cual: se leen y se formatean en UTC
  const parseT = (str) => Date.parse(str.length === 10 ? str : str + 'Z');
  const fDate = new Intl.DateTimeFormat('es-ES', { timeZone: 'UTC', day: 'numeric', month: 'short', year: 'numeric' });
  const fLong = new Intl.DateTimeFormat('es-ES', { timeZone: 'UTC', day: 'numeric', month: 'long' });
  const fMonthYear = new Intl.DateTimeFormat('es-ES', { timeZone: 'UTC', month: 'short', year: 'numeric' });
  const fDateTime = new Intl.DateTimeFormat('es-ES', { timeZone: 'UTC', day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' });
  const MONTHS_LONG = ['enero', 'febrero', 'marzo', 'abril', 'mayo', 'junio', 'julio', 'agosto', 'septiembre', 'octubre', 'noviembre', 'diciembre'];
  const DAY = 864e5;
  const interp = (x, xs, ys) => {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
    let i = 1; while (xs[i] < x) i++;
    const f = (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
    return ys[i - 1] + f * (ys[i] - ys[i - 1]);
  };
  // eje de meses del CSV (fractional_time): 0 = 1 ene … 12 = 31 dic
  const monthAxis = (ms) => {
    const d = new Date(ms), y = d.getUTCFullYear(), mo = d.getUTCMonth();
    const dim = new Date(Date.UTC(y, mo + 1, 0)).getUTCDate();
    return mo + (d.getUTCDate() - 1) / dim;
  };

  // Anomalía: azul → gris claro → rojo (RdBu), −3 a +3 °C
  const ANOM_STOPS = [[-3, [33, 102, 172]], [-1.5, [103, 169, 207]], [0, [247, 247, 247]], [1.5, [239, 138, 98]], [3, [178, 24, 43]]];
  function anomColor(a) {
    if (a == null || !isFinite(a)) a = 0;
    a = Math.max(-3, Math.min(3, a));
    let i = 1; while (ANOM_STOPS[i][0] < a) i++;
    const [a0, c0] = ANOM_STOPS[i - 1], [a1, c1] = ANOM_STOPS[i];
    const f = (a - a0) / (a1 - a0);
    return `rgb(${c0.map((c, k) => Math.round(c + f * (c1[k] - c))).join(',')})`;
  }
  const YEAR_COLORS = ['#1f77b4', '#d62728', '#ff7f0e', '#9467bd', '#2ca02c', '#8c564b'];
  const OLD_COLOR = '#9aa5b1';
  const SLATE = '#2c3e50';

  const tipHead = (text) => h('div', 't', text);
  const tipRow = (color, strong, label) => {
    const r = h('div', 'row');
    if (color) { const k = h('i', 'key'); k.style.background = color; r.appendChild(k); }
    r.appendChild(h('strong', null, strong));
    if (label) r.appendChild(h('span', null, label));
    return r;
  };

  // ---------------- hero y bloque "ahora" ----------------
  function renderNow(S) {
    const t = parseT(S.last_date);
    const words = $('#heroWords');
    words.replaceChildren(
      document.createTextNode(`El ${fLong.format(t)} el agua estaba a `), h('b', null, `${num(S.last_temp)} °C`),
      document.createTextNode(', '), h('b', null, `${num(Math.abs(S.last_anom))} °C ${S.last_anom >= 0 ? 'más' : 'menos'}`),
      document.createTextNode(' que en los años 70 por esas fechas.'));

    const blk = (title, big, unit, sec, extra) => {
      const b = h('div', 'blk');
      b.appendChild(h('h3', null, title));
      const g = h('div', 'big', big);
      if (unit) g.appendChild(h('small', null, unit));
      b.appendChild(g);
      if (sec) b.appendChild(sec);
      if (extra) b.appendChild(extra);
      return b;
    };
    const sec = (strong, rest) => { const p = h('div', 'sub', strong); if (rest) p.appendChild(h('span', null, ' ' + rest)); return p; };

    // indicador: valor actual frente al rango P10–P90 de 1970–78
    const lo = Math.min(S.clim_p10, S.last_temp) - 2, hi = Math.max(S.clim_p90, S.last_temp) + 2;
    const pos = (v) => `${(100 * (v - lo)) / (hi - lo)}%`;
    const gauge = h('div');
    const bar = h('div', 'gauge'), band = h('div', 'band'), dot = h('div', 'dot');
    band.style.left = pos(S.clim_p10); band.style.width = `calc(${pos(S.clim_p90)} - ${pos(S.clim_p10)})`;
    dot.style.left = pos(S.last_temp); dot.style.background = anomColor(S.last_anom);
    bar.append(band, dot);
    const cap = h('div', 'gauge-cap');
    cap.append(h('span', null, `1970–78: ${num(S.clim_p10)}–${num(S.clim_p90)} °C`),
      h('b', null, S.last_temp > S.clim_p90 ? '> P90' : S.last_temp < S.clim_p10 ? '< P10' : ''));
    gauge.append(bar, cap);

    const anomBlk = blk('Anomalía', signed(S.last_anom), '°C', sec('respecto a 1970–78', 'para esa fecha'));
    anomBlk.querySelector('.big').style.color = S.last_anom >= 0.5 ? 'var(--warm)' : S.last_anom <= -0.5 ? 'var(--cold)' : '';

    $('#now').replaceChildren(
      blk('Última medición', num(S.last_temp), '°C', sec(fDate.format(t)), gauge),
      anomBlk,
      blk('Referencia histórica', num(S.last_clim), '°C', sec(`mediana de ${MONTHS_LONG[new Date(t).getUTCMonth()]}`, '1970–78')),
      blk('Observaciones', S.n_obs.toLocaleString('es-ES'), null, sec(`desde ${fMonthYear.format(parseT(S.first_date))}`)),
    );
  }

  // ---------------- mapa ----------------
  function initMap(D) {
    const mobile = innerWidth < 768;
    const map = L.map('map', { scrollWheelZoom: false, zoomSnap: 0.25 });
    L.tileLayer('https://basemaps.cartocdn.com/rastertiles/light_all/{z}/{x}/{y}{r}.png?key=cb1_48r0_1_cbfcd356ce66b93885df6f4f', {
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> &copy; <a href="https://carto.com/attributions">CARTO</a>',
    }).addTo(map);
    map.on('focus', () => map.scrollWheelZoom.enable());
    map.on('blur', () => map.scrollWheelZoom.disable());

    // En pantallas táctiles el mapa no se arrastra hasta tocarlo: así deslizar
    // el dedo por la página no se queda atrapado en el mapa.
    if (L.Browser.mobile || matchMedia('(pointer: coarse)').matches) {
      map.dragging.disable();
      const hint = h('div', 'map-hint', 'Toca el mapa para moverlo');
      $('#mapa').appendChild(hint);
      const unlock = () => { map.dragging.enable(); hint.classList.add('off'); };
      map.on('click popupopen zoomstart', unlock);
      new IntersectionObserver(([en]) => {
        if (!en.isIntersecting) { map.dragging.disable(); hint.classList.remove('off'); }
      }).observe($('#mapa'));
    }

    // observaciones, coloreadas por anomalía
    const O = D.obs, layer = L.layerGroup().addTo(map), markers = [];
    O.t.forEach((ts, i) => {
      if (O.lat[i] == null || O.lon[i] == null) return;
      const t = parseT(ts);
      const mk = L.circleMarker([O.lat[i], O.lon[i]], {
        radius: 6, color: '#fff', weight: 1, fillColor: anomColor(O.anom[i]), fillOpacity: 0.9,
      });
      const pop = h('div', 'pop');
      pop.append(tipHead(fDateTime.format(t) + ' h'), h('div', 'v', `${num(O.temp[i])} °C`));
      const a = h('div', 'a', `${signed(O.anom[i])} °C respecto a 1970–78`);
      a.style.color = O.anom[i] >= 0.5 ? 'var(--warm)' : O.anom[i] <= -0.5 ? 'var(--cold)' : '';
      pop.appendChild(a);
      mk.bindPopup(pop);
      markers.push({ mk, month: new Date(t).getUTCMonth() });
      layer.addLayer(mk);
    });

    // encuadre: todas las observaciones de la costa (deja sitio a la leyenda abajo)
    const inBox = O.t.map((_, i) => i).filter((i) => O.in_box[i] && O.lat[i] != null);
    const fit = () => map.fitBounds(L.latLngBounds(inBox.map((i) => [O.lat[i], O.lon[i]])), {
      paddingTopLeft: [24, 24], paddingBottomRight: [24, innerWidth < 768 ? 110 : 60], maxZoom: 12,
    });
    fit();

    // estaciones fijas: serie en el popup
    const icon = L.divIcon({ className: 'station', html: '<i class="st-icon"></i>', iconSize: [20, 20] });
    for (const st of D.stations) {
      const box = h('div');
      box.appendChild(h('h4', null, st.name));
      const t0 = parseT(st.t[0]), t1 = parseT(st.t[st.t.length - 1]);
      box.appendChild(h('div', 'note', `${st.note} · ${fMonthYear.format(t0)} – ${fMonthYear.format(t1)} · ${st.t.length} medidas`));
      const host = h('div', 'chart');
      box.appendChild(host);
      const mk = L.marker([st.lat, st.lon], { icon, zIndexOffset: 1000 })
        .bindTooltip(st.name, { className: 'lbl', direction: 'top', offset: [0, -8] })
        .bindPopup(box, { className: 'station-pop', maxWidth: 420, minWidth: 260 })
        .addTo(map);
      mk.on('popupopen', () => {
        if (host.firstChild) return;
        const xs = st.t.map(parseT);
        const pts = xs.map((x, i) => ({ x, y: st.v[i] }));
        const gap = st.id === 'sardinero' || st.id === 'magdalena' ? 60 * DAY : 45 * DAY;
        // corta la línea en huecos largos sin datos
        const lx = [], ly = [];
        xs.forEach((x, i) => { if (i && x - xs[i - 1] > gap) { lx.push(x); ly.push(null); } lx.push(x); ly.push(st.v[i]); });
        PomChart(host, () => ({
          height: 170,
          x: { domain: [xs[0], xs[xs.length - 1]] },
          lines: [{ x: lx, y: ly, color: '#1f77b4', width: 1.5 }],
          points: pts.map((p) => ({ ...p, color: '#1f77b4', r: 2.2, opacity: 0.8, stroke: 'none' })),
          tip: (p) => [tipHead(fDate.format(p.x)), tipRow('#1f77b4', `${num(p.y, 2)} °C`)],
        }));
        mk.getPopup().update();
      });
    }

    // leyenda y filtro por mes
    const ctl = L.control({ position: 'bottomleft' });
    ctl.onAdd = () => {
      const div = h('div', 'map-box');
      div.appendChild(h('div', 't', 'Anomalía respecto a 1970–78'));
      const sc = h('div', 'scale');
      sc.style.background = `linear-gradient(90deg, ${[-3, -1.5, 0, 1.5, 3].map(anomColor).join(',')})`;
      const cap = h('div', 'cap');
      cap.append(h('span', null, '−3 °C'), h('span', null, '0'), h('span', null, '+3 °C'));
      const row = h('div', 'st');
      const sel = h('select');
      sel.setAttribute('aria-label', 'Filtrar por mes');
      sel.appendChild(new Option('todos los meses', 'all'));
      MONTHS_LONG.forEach((name, i) => sel.appendChild(new Option(name, i)));
      sel.addEventListener('change', () => {
        layer.clearLayers();
        for (const o of markers) if (sel.value === 'all' || o.month === +sel.value) layer.addLayer(o.mk);
      });
      row.append(document.createTextNode('Mes:'), sel);
      const key = h('div', 'st key');
      key.append(h('i', 'st-icon'), document.createTextNode('estaciones fijas: pulsa para ver su serie'));
      div.append(sc, cap, row, key);
      L.DomEvent.disableClickPropagation(div);
      L.DomEvent.disableScrollPropagation(div);
      return div;
    };
    ctl.addTo(map);
  }

  // ---------------- serie temporal ----------------
  function initTimeseries(D) {
    const O = D.obs, C = D.clim;
    const pts = [];
    O.t.forEach((ts, i) => {
      if (!O.in_box[i] || O.temp[i] == null) return;
      pts.push({ x: parseT(ts), y: O.temp[i], a: O.anom[i] });
    });
    pts.sort((a, b) => a.x - b.x);
    const trend = { x: D.trend.t.map(parseT), y: D.trend.v };
    const tEnd = pts[pts.length - 1].x, tStart = pts[0].x;
    let months = 0;

    const chart = PomChart($('#chartTs'), (W) => {
      const x0 = months ? Math.max(tStart, tEnd - months * 30.44 * DAY) : tStart - 5 * DAY;
      const x1 = tEnd + 5 * DAY;
      const bx = [], blo = [], bhi = [];
      for (let t = x0 - DAY; t <= x1 + DAY; t += DAY) {
        const f = monthAxis(t);
        bx.push(t); blo.push(interp(f, C.x, C.p10)); bhi.push(interp(f, C.x, C.p90));
      }
      return {
        height: W < 600 ? 260 : 340,
        label: 'Serie temporal de la temperatura del agua',
        x: { domain: [x0, x1] },
        bands: [{ x: bx, lo: blo, hi: bhi, fill: 'rgba(44,62,80,0.10)' }],
        lines: [{ ...trend, color: '#0077b6', width: 2.5 }],
        points: pts.map((p) => ({ ...p, color: anomColor(p.a), r: W < 600 ? 3 : 3.6 })),
        tip: (p) => [
          tipHead(fDateTime.format(p.x) + ' h'),
          tipRow(anomColor(p.a), `${num(p.y, 1)} °C`),
          tipRow(null, `${signed(p.a)} °C`, 'respecto a 1970–78'),
        ],
      };
    });

    $('#tsTabs').addEventListener('click', (e) => {
      const b = e.target.closest('button');
      if (!b) return;
      months = +b.dataset.months;
      for (const x of $('#tsTabs').children) x.classList.toggle('on', x === b);
      chart.redraw();
    });
  }

  // ---------------- climatología ----------------
  function initClimatology(D) {
    const O = D.obs, C = D.clim;
    const yearsAll = [...new Set(O.t.filter((_, i) => O.in_box[i]).map((t) => +t.slice(0, 4)))].sort();
    const recent = yearsAll.filter((y) => y >= 2025);
    const colorOf = (y) => (y >= 2025 ? YEAR_COLORS[recent.indexOf(y) % YEAR_COLORS.length] : OLD_COLOR);
    const hidden = new Set();

    const pts = [];
    O.t.forEach((ts, i) => {
      if (!O.in_box[i] || O.temp[i] == null) return;
      const y = +ts.slice(0, 4);
      pts.push({ x: O.ft[i], y: O.temp[i], a: O.anom[i], t: parseT(ts), year: y });
    });

    // leyenda: un botón por año
    const lg = $('#climLegend');
    for (const y of yearsAll) {
      const b = h('button');
      const k = h('i', 'dot'); k.style.background = colorOf(y);
      b.append(k, document.createTextNode(String(y)));
      b.addEventListener('click', () => {
        hidden.has(y) ? hidden.delete(y) : hidden.add(y);
        b.classList.toggle('off', hidden.has(y));
        chart.redraw();
      });
      lg.appendChild(b);
    }
    const med = h('span'); const mk = h('i', 'dash'); mk.style.borderColor = SLATE;
    med.append(mk, document.createTextNode('mediana 1970–78'));
    const band = h('span'); band.append(h('i', 'band'), document.createTextNode('P10–P90 y P25–P75'));
    lg.append(med, band);

    const months = PomChart.MONTHS;
    const chart = PomChart($('#chartClim'), (W) => ({
      height: W < 600 ? 280 : 380,
      label: 'Temperatura por época del año comparada con 1970–78',
      x: {
        domain: [0, 12],
        grid: Array.from({ length: 13 }, (_, i) => i),
        ticks: () => months.map((mth, i) => ({ v: i + 0.5, label: W < 480 ? mth[0].toUpperCase() : mth })),
      },
      bands: [
        { x: C.x, lo: C.p10, hi: C.p90, fill: 'rgba(44,62,80,0.08)' },
        { x: C.x, lo: C.p25, hi: C.p75, fill: 'rgba(44,62,80,0.10)' },
      ],
      lines: [
        { x: C.x, y: C.p50, color: SLATE, width: 1.4, dash: true, opacity: 0.8 },
        ...Object.entries(D.years)
          .filter(([y]) => !hidden.has(+y))
          .map(([y, c]) => ({ x: c.x, y: c.v, color: colorOf(+y), width: 2.5 })),
      ],
      points: pts.filter((p) => !hidden.has(p.year))
        .map((p) => ({ ...p, color: colorOf(p.year), r: W < 600 ? 2.6 : 3.2, opacity: 0.5, stroke: 'none' })),
      tip: (p) => [
        tipHead(fDateTime.format(p.t) + ' h'),
        tipRow(colorOf(p.year), `${num(p.y, 1)} °C`, String(p.year)),
        tipRow(null, `${signed(p.a)} °C`, 'respecto a 1970–78'),
      ],
    }));
  }

  // ---------------- arranque ----------------
  async function init() {
    let D;
    try {
      const r = await fetch(`data/web/pom.json?v=${Math.floor(Date.now() / 3600e3)}`);
      if (!r.ok) throw new Error(r.status);
      D = await r.json();
    } catch (err) {
      console.error('No se pudieron cargar los datos', err);
      $('#now').appendChild(h('p', 'lead', 'No se pudieron cargar los datos.'));
      return;
    }
    renderNow(D.summary);
    initMap(D);
    initTimeseries(D);
    initClimatology(D);
    $('#updated').textContent = `Última medición: ${fDate.format(parseT(D.summary.last_date))} · ${D.summary.n_obs} observaciones`;
    // el contenido ya tiene su altura final: si se entró con #ancla, volver a ella
    if (location.hash.length > 1) {
      const target = document.getElementById(decodeURIComponent(location.hash.slice(1)));
      if (target) requestAnimationFrame(() => target.scrollIntoView());
    }
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
