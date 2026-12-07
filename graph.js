/**
 * 记忆网络的可视化页面。
 *
 * 设计原则（照 Samsu 的要求）：砍掉绝大部分没用的节点和边，只留关键结构。
 *
 * - 出现次数 >= 10 的实体不参与连边。Samsu、DSH、dsh-memory 这种每个条目都有的，
 *   连出来的线没有信息量，只会把图变成毛球。
 * - 每个节点最多保留最强的 3 条边。
 * - 连不上任何东西的孤立节点不显示。
 *
 * 2D 力导向，不用 3D：平面上的遮挡已经够让人看不清结构了。
 * 不依赖任何外部库，断网也能开。
 */

/** 出现这么多次的实体视为「通用词」，不用来连边。 */
const HUB_ENTITY_FREQ = 10;
/** 每个节点最多保留几条边。 */
const MAX_EDGES_PER_NODE = 3;
/** 只画有连接的节点。 */
const MIN_EDGE_WEIGHT = 0.15;

const KIND_COLORS = {
  fact: '#4A7FB5',
  preference: '#E97E9D',
  agreement: '#5FA87C',
  event: '#C9A227',
  skill: '#8B6FD1',
};

const KIND_LABELS = {
  fact: '事实',
  preference: '偏好',
  agreement: '约定',
  event: '事件',
  skill: '技能',
};

function entityWeight(freq) {
  return 1 / Math.log2(2 + Math.max(1, freq));
}

/**
 * 从条目里算出图的节点和边。
 * 返回 { nodes, edges, stats }，stats 用来说明砍掉了多少东西。
 */
function buildGraphPayload(notes) {
  const active = notes.filter((note) => note.status !== 'expired' && typeof note.text === 'string');

  // 实体出现次数
  const freq = new Map();
  for (const note of active) {
    for (const entity of note.entities || []) {
      const key = String(entity ?? '').trim();
      if (!key) continue;
      freq.set(key, (freq.get(key) || 0) + 1);
    }
  }

  // 实体 → 条目 id
  const byEntity = new Map();
  for (const note of active) {
    for (const entity of note.entities || []) {
      const key = String(entity ?? '').trim();
      if (!key) continue;
      if (!byEntity.has(key)) byEntity.set(key, []);
      byEntity.get(key).push(note.id);
    }
  }

  // 共享实体 → 边
  const edgeMap = new Map();
  let skippedHubEntities = 0;
  for (const [entity, ids] of byEntity) {
    if (ids.length < 2) continue;
    if ((freq.get(entity) || 0) >= HUB_ENTITY_FREQ) {
      skippedHubEntities += 1;
      continue;
    }
    const weight = entityWeight(freq.get(entity) || 1);
    for (let i = 0; i < ids.length; i += 1) {
      for (let j = i + 1; j < ids.length; j += 1) {
        const a = ids[i];
        const b = ids[j];
        if (!a || !b || a === b) continue;
        const key = a < b ? `${a}|${b}` : `${b}|${a}`;
        if (!edgeMap.has(key)) {
          edgeMap.set(key, { source: key.split('|')[0], target: key.split('|')[1], weight: 0, via: [] });
        }
        const edge = edgeMap.get(key);
        edge.weight += weight;
        if (!edge.via.includes(entity)) edge.via.push(entity);
      }
    }
  }

  // 每个节点只留最强的几条边
  const perNode = new Map();
  for (const edge of edgeMap.values()) {
    for (const id of [edge.source, edge.target]) {
      if (!perNode.has(id)) perNode.set(id, []);
      perNode.get(id).push(edge);
    }
  }
  const keptEdges = new Set();
  for (const [, list] of perNode) {
    list.sort((a, b) => b.weight - a.weight);
    for (const edge of list.slice(0, MAX_EDGES_PER_NODE)) keptEdges.add(edge);
  }

  const edges = [...keptEdges]
    .filter((edge) => edge.weight >= MIN_EDGE_WEIGHT)
    .map((edge) => ({
      s: edge.source,
      t: edge.target,
      w: Number(edge.weight.toFixed(3)),
      via: edge.via.slice(0, 3),
    }));

  const degree = new Map();
  for (const edge of edges) {
    degree.set(edge.s, (degree.get(edge.s) || 0) + 1);
    degree.set(edge.t, (degree.get(edge.t) || 0) + 1);
  }

  const nodes = active
    .filter((note) => degree.has(note.id))
    .map((note) => ({
      id: note.id,
      text: note.text,
      kind: note.kind,
      importance: Number(note.importance) || 0.5,
      degree: degree.get(note.id) || 0,
      entities: (note.entities || []).filter((entity) => (freq.get(entity) || 0) < HUB_ENTITY_FREQ),
      // 观察窗卡片要显示「什么时候记的」「事情发生在什么时候」。
      // 老数据里没有这两个字段，就给 null，前端显示「未记录」，不编时间。
      recordedAt: Number(note.recordedAt) || null,
      occurredAt: note.occurredAt || null,
    }));

  return {
    nodes,
    edges,
    stats: {
      totalNotes: active.length,
      drawnNodes: nodes.length,
      drawnEdges: edges.length,
      skippedHubEntities,
      isolated: active.length - nodes.length,
    },
  };
}

function escapeHtml(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

/** 内嵌进 <script> 的 JSON，防止内容里的 </script> 提前闭合标签。 */
function safeJson(value) {
  return JSON.stringify(value).replace(/</g, '\\u003c').replace(/>/g, '\\u003e');
}

function renderGraphPage(payload) {
  const { nodes, edges, stats } = payload;
  const legend = Object.keys(KIND_COLORS)
    .map(
      (kind) =>
        `<span class="legend"><i style="background:${KIND_COLORS[kind]}"></i>${KIND_LABELS[kind]}</span>`,
    )
    .join('');

  return `<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>记忆网络 · dsh-memory</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body {
    margin: 0; height: 100vh; overflow: hidden;
    background: #14161a; color: #e6e6e6;
    font: 14px/1.6 -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif;
  }
  #canvas { display: block; width: 100vw; height: 100vh; cursor: grab; }
  #canvas.dragging { cursor: grabbing; }
  header {
    position: fixed; top: 0; left: 0; right: 0; padding: 14px 20px;
    display: flex; gap: 18px; align-items: center; flex-wrap: wrap;
    background: linear-gradient(#14161aee, #14161a00);
    pointer-events: none;
  }
  header h1 { font-size: 15px; margin: 0; font-weight: 600; letter-spacing: .5px; }
  header .meta { color: #8b93a1; font-size: 12px; }
  .legend { display: inline-flex; align-items: center; gap: 5px; font-size: 12px; color: #b9c0cc; }
  .legend i { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
  #panel {
    position: fixed; right: 20px; top: 64px; width: 340px; max-height: calc(100vh - 100px);
    overflow: auto; padding: 16px 18px; border-radius: 12px;
    background: #1c1f26; border: 1px solid #2b303a; box-shadow: 0 12px 40px #0008;
    display: none;
  }
  #panel.open { display: block; }
  #panel .kind { font-size: 12px; padding: 2px 8px; border-radius: 999px; display: inline-block; margin-bottom: 10px; }
  #panel .text { font-size: 14px; line-height: 1.7; color: #e9ebef; }
  #panel .entities { margin-top: 14px; display: flex; flex-wrap: wrap; gap: 6px; }
  #panel .entities span { font-size: 12px; padding: 2px 8px; border-radius: 999px; background: #262b34; color: #9fb0c9; }
  #panel .hint { margin-top: 16px; font-size: 12px; color: #6f7784; }
  #panel .close { position: absolute; right: 12px; top: 10px; cursor: pointer; color: #6f7784; }
  footer {
    position: fixed; left: 20px; bottom: 14px; font-size: 12px; color: #6f7784;
  }
</style>
</head>
<body>
<canvas id="canvas"></canvas>
<header>
  <h1>记忆网络</h1>
  <span class="meta">${stats.drawnNodes} 个节点 / ${stats.drawnEdges} 条连线</span>
  ${legend}
</header>
<div id="panel">
  <span class="close" id="close">×</span>
  <div class="kind" id="kind"></div>
  <div class="text" id="text"></div>
  <div class="entities" id="entities"></div>
  <div class="hint">点空白处关闭</div>
</div>
<footer>
  库里有 ${stats.totalNotes} 条结论，画出来 ${stats.drawnNodes} 条；
  ${stats.isolated} 条没有足够强的关联所以没画，${stats.skippedHubEntities} 个通用实体（出现 ≥${HUB_ENTITY_FREQ} 次）不参与连边。
</footer>
<script>
const DATA = ${safeJson({ nodes, edges })};
const KIND_COLORS = ${safeJson(KIND_COLORS)};
const KIND_LABELS = ${safeJson(KIND_LABELS)};

const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const panel = document.getElementById('panel');

let W = 0, H = 0, DPR = Math.min(window.devicePixelRatio || 1, 2);
function resize() {
  W = window.innerWidth; H = window.innerHeight;
  canvas.width = W * DPR; canvas.height = H * DPR;
  canvas.style.width = W + 'px'; canvas.style.height = H + 'px';
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
}
window.addEventListener('resize', resize);
resize();

const byId = new Map();
const nodes = DATA.nodes.map((n, i) => {
  const angle = (i / DATA.nodes.length) * Math.PI * 2;
  const radius = Math.min(W, H) * 0.28 + Math.random() * 40;
  const node = {
    ...n,
    x: W / 2 + Math.cos(angle) * radius,
    y: H / 2 + Math.sin(angle) * radius,
    vx: 0, vy: 0,
    r: 5 + (n.importance || 0.5) * 7 + Math.min(n.degree, 5) * 1.2,
  };
  byId.set(n.id, node);
  return node;
});

const links = DATA.edges
  .map((e) => ({ ...e, a: byId.get(e.s), b: byId.get(e.t) }))
  .filter((e) => e.a && e.b);

// ---- 力导向 ----------------------------------------------------------------
const REPULSION = 2600;
const SPRING = 0.012;
const DAMPING = 0.86;
const CENTER_PULL = 0.0016;

function tick() {
  for (let i = 0; i < nodes.length; i += 1) {
    const a = nodes[i];
    for (let j = i + 1; j < nodes.length; j += 1) {
      const b = nodes[j];
      let dx = b.x - a.x;
      let dy = b.y - a.y;
      let d2 = dx * dx + dy * dy;
      if (d2 < 1) { dx = Math.random() - 0.5; dy = Math.random() - 0.5; d2 = 1; }
      const d = Math.sqrt(d2);
      const force = REPULSION / d2;
      const fx = (dx / d) * force;
      const fy = (dy / d) * force;
      a.vx -= fx; a.vy -= fy;
      b.vx += fx; b.vy += fy;
    }
  }
  for (const link of links) {
    const dx = link.b.x - link.a.x;
    const dy = link.b.y - link.a.y;
    const d = Math.sqrt(dx * dx + dy * dy) || 1;
    const force = (d - 110) * SPRING * (0.5 + link.w);
    const fx = (dx / d) * force;
    const fy = (dy / d) * force;
    link.a.vx += fx; link.a.vy += fy;
    link.b.vx -= fx; link.b.vy -= fy;
  }
  for (const n of nodes) {
    n.vx += (W / 2 - n.x) * CENTER_PULL;
    n.vy += (H / 2 - n.y) * CENTER_PULL;
    n.vx *= DAMPING; n.vy *= DAMPING;
    n.x += n.vx; n.y += n.vy;
    const pad = n.r + 8;
    if (n.x < pad) { n.x = pad; n.vx = Math.abs(n.vx) * 0.5; }
    if (n.x > W - pad) { n.x = W - pad; n.vx = -Math.abs(n.vx) * 0.5; }
    if (n.y < pad + 56) { n.y = pad + 56; n.vy = Math.abs(n.vy) * 0.5; }
    if (n.y > H - pad - 30) { n.y = H - pad - 30; n.vy = -Math.abs(n.vy) * 0.5; }
  }
}

// ---- 绘制 ------------------------------------------------------------------
let hovered = null;
let selected = null;

function draw() {
  ctx.clearRect(0, 0, W, H);

  for (const link of links) {
    const active = selected && (link.a.id === selected || link.b.id === selected);
    ctx.strokeStyle = active ? '#8fa8cc' : '#2f3540';
    ctx.lineWidth = active ? 1.6 : Math.min(2, 0.7 + link.w * 1.6);
    ctx.beginPath();
    ctx.moveTo(link.a.x, link.a.y);
    ctx.lineTo(link.b.x, link.b.y);
    ctx.stroke();
  }

  for (const n of nodes) {
    const color = KIND_COLORS[n.kind] || '#8892a4';
    const isHot = n === hovered || n.id === selected;
    const dim = selected && !isHot && !links.some((l) => (l.a.id === selected || l.b.id === selected) && (l.a.id === n.id || l.b.id === n.id));

    ctx.globalAlpha = dim ? 0.25 : 1;
    ctx.beginPath();
    ctx.arc(n.x, n.y, n.r + (isHot ? 3 : 0), 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    if (isHot) {
      ctx.lineWidth = 2;
      ctx.strokeStyle = '#ffffffcc';
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }
}

function frame() {
  tick();
  draw();
  requestAnimationFrame(frame);
}
frame();

// ---- 交互 ------------------------------------------------------------------
function nodeAt(x, y) {
  for (let i = nodes.length - 1; i >= 0; i -= 1) {
    const n = nodes[i];
    const dx = n.x - x, dy = n.y - y;
    if (dx * dx + dy * dy <= (n.r + 6) * (n.r + 6)) return n;
  }
  return null;
}

canvas.addEventListener('mousemove', (event) => {
  const rect = canvas.getBoundingClientRect();
  hovered = nodeAt(event.clientX - rect.left, event.clientY - rect.top);
  canvas.style.cursor = hovered ? 'pointer' : 'grab';
});

canvas.addEventListener('click', (event) => {
  const rect = canvas.getBoundingClientRect();
  const node = nodeAt(event.clientX - rect.left, event.clientY - rect.top);
  if (!node) { closePanel(); return; }
  selected = node.id;
  document.getElementById('kind').textContent = KIND_LABELS[node.kind] || node.kind || '';
  document.getElementById('kind').style.background = (KIND_COLORS[node.kind] || '#8892a4') + '33';
  document.getElementById('kind').style.color = KIND_COLORS[node.kind] || '#8892a4';
  document.getElementById('text').textContent = node.text;
  const box = document.getElementById('entities');
  box.innerHTML = '';
  for (const entity of node.entities || []) {
    const span = document.createElement('span');
    span.textContent = entity;
    box.appendChild(span);
  }
  panel.classList.add('open');
});

function closePanel() {
  panel.classList.remove('open');
  selected = null;
}

document.getElementById('close').addEventListener('click', closePanel);
document.addEventListener('keydown', (event) => { if (event.key === 'Escape') closePanel(); });
</script>
</body>
</html>`;
}

export { buildGraphPayload, renderGraphPage };
