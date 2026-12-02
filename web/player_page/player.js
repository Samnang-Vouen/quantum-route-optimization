const D = __DATA__, S = __STYLES__, $ = id => document.getElementById(id);
$('title').textContent = D.title;
$('how').textContent = D.how;
const el = (tag, text, cls) => {
  const e = document.createElement(tag);
  e.textContent = text;
  if (cls) e.className = cls;
  return e;
};

// ---- map. Without Leaflet the side panel still works.
let map = null, layer = null, treeLayers = [], treeShown = 0;
let fit = () => {}, cardWidth = 320;  // room kept free on the left for the info card
const markers = {};
if (window.L) {
  const BLANK = 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7';
  map = L.map('map', {zoomSnap: 0.25, preferCanvas: true, zoomControl: false});
  L.control.zoom({position: 'bottomleft'}).addTo(map);  // top left holds the info card
  L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 18,
    opacity: 0.6,
    errorTileUrl: BLANK,
    referrerPolicy: 'strict-origin-when-cross-origin',
    attribution: '&copy; OpenStreetMap contributors'
  }).addTo(map);
  // the provinces and every road between them, so no road runs off the map
  const points = Object.values(D.places).concat(...Object.values(D.legs || {}));
  // padding: keep the provinces clear of the info card (left), the search bar (top)
  // and the play controls (bottom)
  fit = () => map.fitBounds(L.latLngBounds(points), {
    animate: false, paddingTopLeft: [cardWidth, 90], paddingBottomRight: [110, 90]  // 110: room for labels
  });
  fit();
  // The map's size is known only once the page is laid out (and it follows the
  // window height), so fit again whenever it changes.
  let size = `${$('map').clientWidth}x${$('map').clientHeight}`;
  new ResizeObserver(() => {
    const now = `${$('map').clientWidth}x${$('map').clientHeight}`;
    if ($('map').clientWidth && now !== size) {
      size = now;
      map.invalidateSize({animate: false});
      fit();
    }
  }).observe($('map'));
  layer = L.layerGroup().addTo(map);
  map.createPane('dots').style.zIndex = 620;
  const dots = L.svg({pane: 'dots'});
  for (const [name, at] of Object.entries(D.places)) {
    const shown = D.labels.includes(name);
    markers[name] = L.circleMarker(at, {
      renderer: dots, pane: 'dots', radius: 6, color: '#fff', weight: 2, fillOpacity: 1
    })
      .bindTooltip(name, shown ? {
        permanent: true, direction: 'right', offset: [8, 0], className: 'lbl'
      } : {})
      .addTo(map);
  }
} else {
  const p = el('div', 'The map library could not be loaded. The steps in the card still work.');
  p.id = 'problem';
  $('map').append(p);
}

// Move one leg sideways. The side must not depend on the travel direction, or
// two routes using the leg in opposite directions would land on each other.
function leg(a, b, shift) {
  const flip = a[1] > b[1] || (a[1] === b[1] && a[0] > b[0]);
  const [p, q] = flip ? [b, a] : [a, b];
  const dx = q[1] - p[1], dy = q[0] - p[0], len = Math.hypot(dx, dy) || 1;
  const ox = -dy / len * shift, oy = dx / len * shift;
  return [[a[0] + oy, a[1] + ox], [b[0] + oy, b[1] + ox]];
}

// The first `goal` (degrees) of a road.
function cut(road, goal) {
  const out = [road[0]];
  for (let i = 1; i < road.length && goal > 0; i++) {
    const a = road[i - 1], b = road[i], d = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const s = d ? Math.min(1, goal / d) : 1;
    out.push([a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s]);
    goal -= d;
  }
  return out;
}

function grown(road, share) {
  if (share >= 1) return road;
  let total = 0;
  for (let i = 1; i < road.length; i++)
    total += Math.hypot(road[i][0] - road[i - 1][0], road[i][1] - road[i - 1][1]);
  return [cut(road, total * share / 2), cut([...road].reverse(), total * share / 2)];
}

// The road through some provinces, with the distance of each stop along it.
const roadCache = {};
function roadOf(route) {
  const key = route.join('|');
  if (!roadCache[key]) {
    let points = [D.places[route[0]]];
    const stopAt = [0], along = [0];
    for (let i = 1; i < route.length; i++) {
      const leg = D.legs[route[i - 1] + '|' + route[i]]
        || [...D.legs[route[i] + '|' + route[i - 1]]].reverse();
      points = points.concat(leg.slice(1));
      stopAt.push(points.length - 1);
    }
    for (let i = 1; i < points.length; i++)
      along.push(along[i - 1] + Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]));
    roadCache[key] = {points, total: along[along.length - 1], stops: stopAt.map(i => along[i])};
  }
  return roadCache[key];
}

function parts(line) {
  if (line.route && D.legs) return roadOf(line.route).points;
  if (line.road !== undefined) return grown(D.roads[line.road], line.share === undefined ? 1 : line.share);
  if (line.coords) return line.coords;
  const at = line.route.map(n => D.places[n]);
  return at.slice(1).map((b, i) => leg(at[i], b, line.offset || 0));
}

function showTree(n) {  // add or remove only what changed, the tree can be large
  while (treeShown > n) {
    const t = treeLayers.pop();
    map.removeLayer(t.layer);
    treeShown = t.from;
  }
  if (treeShown < n) {
    const piece = D.tree.slice(treeShown, n).map(s => [[s[0], s[1]], [s[2], s[3]]]);
    treeLayers.push({
      from: treeShown,
      layer: L.polyline(piece, {...S.explored, weight: 3, opacity: 0.9, interactive: false}).addTo(map)
    });
    treeShown = n;
  }
}

const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
let growth = 0, finish = 0;
function paintNodes(f, hidden) {
  for (const [name, m] of Object.entries(markers)) {
    const on = f.nodes.includes(name) && !hidden.has(name), start = name === D.start;
    m.setRadius(start ? 9 : on ? 8 : 5);
    m.setStyle({fillColor: start ? '#111' : on ? S.best.color : '#5b6470'});
  }
}

// Draw the growing lines from their first stop to the end in `ms` milliseconds.
function grow(f, growing, ms) {
  const began = performance.now();
  let painted = null;
  for (const g of growing)
    g.tip = L.circleMarker(g.road.points[0], {
      radius: 6, color: '#fff', weight: 2, fillColor: g.color, fillOpacity: 1
    }).addTo(layer);
  const tick = now => {
    const done = Math.max(0, Math.min(1, (now - began) / ms)), hidden = new Set(), reached = new Set();
    for (const g of growing) {
      const goal = g.from + (g.road.total - g.from) * done,
        line = done < 1 ? cut(g.road.points, goal) : g.road.points;
      g.line.setLatLngs(line);
      g.tip.setLatLng(line[line.length - 1]);
      g.route.forEach((name, i) => (g.road.stops[i] <= goal + 1e-9 ? reached : hidden).add(name));
    }
    reached.forEach(name => hidden.delete(name));
    const nowHidden = [...hidden].join();  // repaint only when a province is reached
    if (nowHidden !== painted) {
      painted = nowHidden;
      paintNodes(f, hidden);
    }
    if (done < 1) growth = requestAnimationFrame(tick);
    else {
      clearTimeout(finish);
      growing.forEach(g => layer.removeLayer(g.tip));
    }
  };
  tick(began);
  // A browser may stop drawing a page that is not in view: finish in any case.
  finish = setTimeout(() => {
    cancelAnimationFrame(growth);
    tick(began + ms);
  }, ms + 150);
}

function drawMap(f, ms) {
  cancelAnimationFrame(growth);
  clearTimeout(finish);
  layer.clearLayers();
  const growing = [];
  const tree = f.lines.find(l => l.tree !== undefined);
  showTree(tree ? tree.tree : 0);
  for (const l of f.lines) {
    if (l.tree !== undefined) continue;
    const look = {...S[l.style], lineCap: 'round'};
    if (l.weight !== undefined) look.weight = l.weight;
    if (l.opacity !== undefined) look.opacity = l.opacity;
    const drawn = L.polyline(parts(l), look).addTo(layer);
    if (l.tip) drawn.bindTooltip(el('span', l.tip), {sticky: true});
    if (l.grow !== undefined && D.legs) {
      const road = roadOf(l.route);
      growing.push({line: drawn, road, route: l.route, from: road.stops[l.grow], color: look.color});
    }
  }
  if (ms && growing.length && !still) grow(f, growing, ms);
  else paintNodes(f, new Set());
}

// ---- side panel
const used = [...new Set(D.frames.flatMap(f => f.lines.map(l => l.style)))];
for (const s of used) {
  const item = document.createElement('span');
  item.innerHTML = `<svg width="26" height="10"><line x1="1" y1="5" x2="25" y2="5" stroke="${S[s].color}" stroke-width="${Math.min(S[s].weight, 8)}" stroke-dasharray="${S[s].dashArray || ''}"/></svg>`;
  item.append((D.legend && D.legend[s]) || s);  // a readable label, not the style's code name
  $('legend').append(item);
}

const bars = [];
function drawBars(list) {
  while (bars.length < list.length) {
    const row = el('div', '', 'bar'), label = el('span', ''), track = el('div', '', 'track'),
      fill = el('div', '', 'fill'), num = el('span', '', 'num');
    track.append(fill);
    row.append(label, track, num);
    $('bars').append(row);
    bars.push({row, label, fill, num});
  }
  bars.forEach((b, i) => {
    b.row.hidden = i >= list.length;
    b.row.style.display = i >= list.length ? 'none' : '';
    if (i >= list.length) return;
    const [label, value, style] = list[i];
    b.label.textContent = label;
    b.fill.style.width = (100 * value) + '%';
    b.fill.style.background = S[style].color;
    b.num.textContent = (100 * value).toFixed(1) + '%';
  });
}

let at = 0, timer = null;
function show(i, ms) {  // ms: how long lines take to grow, 0 for at once
  at = Math.max(0, Math.min(D.frames.length - 1, i));
  const f = D.frames[at];
  $('cap').textContent = f.cap;
  $('stats').replaceChildren(...f.stats.flatMap(([k, v]) => [el('dt', k), el('dd', v)]));
  drawBars(f.bars || []);
  if (map) drawMap(f, ms);
  $('slider').value = at;
  $('count').textContent = `${at + 1}/${D.frames.length}`;
}

function pause() {
  clearTimeout(timer);
  timer = null;
  $('play').textContent = '▶ Play';
}

function step() {
  if (at >= D.frames.length - 1) return pause();
  show(at + 1, 0.85 * $('speed').value);
  timer = setTimeout(step, +$('speed').value);
}

$('play').onclick = () => {
  if (timer) return pause();
  show(at >= D.frames.length - 1 ? 0 : at, 0.85 * $('speed').value);
  $('play').textContent = '❚❚ Pause';
  timer = setTimeout(step, +$('speed').value);
};
$('prev').onclick = () => {
  pause();
  show(at - 1, 500);
};
$('next').onclick = () => {
  pause();
  show(at + 1, 500);
};
// ---- the info card can be hidden. The choice is kept for the next map when the
// browser allows it (the map is rebuilt every time the page changes).
function setInfo(open) {
  document.querySelector('.side').hidden = !open;
  $('info').textContent = open ? '✕ Hide info' : 'ⓘ Show info';
  $('info').setAttribute('aria-expanded', open);
  try { localStorage.setItem('route-info', open ? 'shown' : 'hidden'); } catch (e) {}
  cardWidth = open ? 320 : 40;
  fit();
}
$('info').onclick = () => setInfo(document.querySelector('.side').hidden);
let infoWas = null;
try { infoWas = localStorage.getItem('route-info'); } catch (e) {}
if (infoWas === 'hidden') setInfo(false);

$('slider').max = D.frames.length - 1;
$('slider').oninput = () => {
  pause();
  show(+$('slider').value);
};
if (D.frames.length < 2) $('ctrl').style.display = 'none';
show(0);
