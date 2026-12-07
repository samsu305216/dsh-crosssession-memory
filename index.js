/**
 * dsh-memory — 跨窗口记忆插件。
 *
 * 三件事：
 *   1. 写入：监听 `session/event`，把每个窗口的用户/助手消息追加到 raw.jsonl，
 *      原文永远保留，不删除。
 *   2. 记录：把结论压成条目写进 notes.jsonl（第一层），带双时间戳、标签、实体。
 *   3. 找回：中文 bigram 倒排 + 实体 + 重要性打分，检索 notes 与 raw。
 *
 * 存储是纯文本 JSONL，只增不删；过期用 status 标记，不改写旧行。
 * 数据默认落在 `<DSH_HOME>/memory-plugin`，`DSH_MEMORY_DIR` 可覆盖。
 */

import {
  appendFileSync,
  existsSync,
  mkdirSync,
  readFileSync,
  readdirSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { homedir } from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';
import { randomUUID, createHash } from 'node:crypto';

export const name = 'dsh-memory';
export const inject = ['tools'];

// ---------------------------------------------------------------------------
// 常量
// ---------------------------------------------------------------------------

const FILES = {
  notes: 'notes.jsonl',
  raw: 'raw.jsonl',
  profiles: 'profiles.json',
  debug: 'debug.log',
};

/**
 * 内存里保留多少条原文。
 *
 * 提炼只能在这批数据里找「还没处理的部分」，所以这个数必须远大于任何可能的积压量：
 * 一旦积压超过它，早于窗口的那批就永远翻不到了。
 * 两万条大约是一百多天的日常对话，正常使用碰不到。
 */
const RAW_WINDOW = 20000;
/** 单条原文最多留这么多字符。 */
const RAW_USER_LIMIT = 6000;
const RAW_ASSISTANT_LIMIT = 4000;
/** 太短的消息没有检索价值。 */
const RAW_MIN_CHARS = 2;

const PROFILES = ['work', 'talk', 'chat'];
const DEFAULT_PROFILE = 'work';

const KINDS = ['fact', 'preference', 'agreement', 'event', 'skill'];
/** 开场记忆的三栏：画像 / 规矩 / 当前。 */
const TIERS = ['profile', 'rule', 'now'];

const CJK = /[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]/;

// ---------------------------------------------------------------------------
// 路径
// ---------------------------------------------------------------------------

function memoryDir() {
  const override = process.env.DSH_MEMORY_DIR?.trim();
  if (override) return override;
  const home = process.env.DSH_HOME?.trim() || path.join(homedir(), '.dsh');
  return path.join(home, 'memory-plugin');
}

function ensureDir() {
  const dir = memoryDir();
  try {
    mkdirSync(dir, { recursive: true });
  } catch {
    // 目录已经存在，或者宿主不允许——后续写入会再报一次，这里不打断加载
  }
  return dir;
}

function filePath(key) {
  return path.join(ensureDir(), FILES[key]);
}

function appendLine(key, text) {
  try {
    appendFileSync(filePath(key), `${text}\n`, 'utf8');
    return true;
  } catch {
    return false;
  }
}

function appendJsonl(key, value) {
  return appendLine(key, JSON.stringify(value));
}

function appendDebug(value) {
  try {
    appendLine('debug', JSON.stringify(value));
  } catch {
    // 探针失败不该影响主流程
  }
}

function readJsonl(key, maxLines = 0) {
  const file = filePath(key);
  if (!existsSync(file)) return [];
  let text;
  try {
    text = readFileSync(file, 'utf8');
  } catch {
    return [];
  }
  let lines = text.split('\n');
  if (maxLines > 0 && lines.length > maxLines) lines = lines.slice(-maxLines);
  const out = [];
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    try {
      out.push(JSON.parse(trimmed));
    } catch {
      // 写到一半的行，跳过
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// 文本处理
// ---------------------------------------------------------------------------

/**
 * 把一段文本切成可比较的检索单元。
 * 中文走 bigram（两字滑窗），拉丁字母与数字走整词。
 * 不依赖任何分词库。
 */
function grams(text) {
  const source = String(text ?? '').toLowerCase();
  const out = new Set();
  let cjk = [];
  let latin = '';

  const flushCjk = () => {
    if (cjk.length === 1) out.add(cjk[0]);
    for (let i = 0; i + 1 < cjk.length; i += 1) out.add(cjk[i] + cjk[i + 1]);
    cjk = [];
  };
  const flushLatin = () => {
    if (latin.length >= 2) out.add(latin);
    latin = '';
  };

  for (const ch of source) {
    if (CJK.test(ch)) {
      flushLatin();
      cjk.push(ch);
    } else if (/[a-z0-9]/.test(ch)) {
      flushCjk();
      latin += ch;
    } else {
      flushCjk();
      flushLatin();
    }
  }
  flushCjk();
  flushLatin();
  return out;
}

function gramsOfTokens(tokens) {
  const out = new Set();
  const list = Array.isArray(tokens) ? tokens : [];
  for (const token of list) {
    const value = String(token ?? '').trim();
    if (!value) continue;
    for (const gram of grams(value)) out.add(gram);
  }
  return out;
}

/** 剥掉 DSH 塞进消息里的运行期脚手架，只留人说的话。 */
function stripScaffold(text) {
  if (!text) return '';
  if (text.startsWith('<system-reminder>')) return '';
  let value = String(text).replace(/<system-reminder>[\s\S]*?<\/system-reminder>/g, '');
  const cut = value.search(/(^|\n)Current runtime context\./);
  if (cut >= 0) value = value.slice(0, cut);
  value = value
    .split('\n')
    .filter((line) => !/^(Time sampled|Browser time zone|Elapsed since)/.test(line))
    .join('\n');
  return value.replace(/\r\n/g, '\n').replace(/\n{3,}/g, '\n\n').trim();
}

function textOfContent(content) {
  if (!Array.isArray(content)) {
    return typeof content === 'string' ? stripScaffold(content) : '';
  }
  const parts = [];
  for (const block of content) {
    if (!block || typeof block !== 'object') continue;
    if (block.type === 'text') {
      const text = stripScaffold(block.text || '');
      if (text) parts.push(text);
    } else if (block.type === 'image') {
      parts.push('〔图片〕');
    } else if (block.type === 'file') {
      parts.push('〔文件〕');
    }
  }
  return parts.join('\n\n').trim();
}

function clampText(text, limit) {
  const value = String(text ?? '').trim();
  if (value.length <= limit) return value;
  return `${value.slice(0, Math.max(1, limit - 1)).trimEnd()}…`;
}

const timeFormat = new Intl.DateTimeFormat('sv-SE', {
  timeZone: 'Asia/Shanghai',
  year: 'numeric',
  month: '2-digit',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
  hour12: false,
});

function formatTime(ms) {
  const value = typeof ms === 'number' && Number.isFinite(ms) ? ms : Date.now();
  try {
    return timeFormat.format(new Date(value));
  } catch {
    return new Date(value).toISOString();
  }
}

function clampInt(value, fallback, min, max) {
  const parsed = typeof value === 'number' ? value : Number.parseInt(String(value ?? ''), 10);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.min(max, Math.max(min, Math.trunc(parsed)));
}

function clampNumber(value, fallback, min, max) {
  const parsed = typeof value === 'number' ? value : Number.parseFloat(String(value ?? ''));
  if (!Number.isFinite(parsed)) return fallback;
  return Math.min(max, Math.max(min, parsed));
}

function asStringList(value) {
  if (!Array.isArray(value)) return [];
  const out = [];
  for (const item of value) {
    const text = String(item ?? '').trim();
    if (text && !out.includes(text)) out.push(text);
  }
  return out;
}

/**
 * 把「一个 id」和「一串 id」都收成一个去重数组。
 * supersedes 以前只收单个字符串，现在要能一次覆盖好几条。
 */
function asIdList(value) {
  if (value === undefined || value === null) return [];
  const list = Array.isArray(value) ? value : [value];
  const out = [];
  for (const item of list) {
    const id = String(item ?? '').trim();
    if (id && !out.includes(id)) out.push(id);
  }
  return out;
}

// ---------------------------------------------------------------------------
// 内存状态
// ---------------------------------------------------------------------------

const store = {
  ready: false,
  notes: [],
  noteGrams: [],
  raw: [],
  rawGrams: [],
  profiles: {},
};

function noteSearchText(note) {
  return [note.text, (note.keywords || []).join(' '), (note.entities || []).join(' ')]
    .filter(Boolean)
    .join(' ');
}

function rawSearchText(entry) {
  return String(entry?.text ?? '');
}

let knownNotesMtime = -1;

/**
 * 记住「这次写是我们自己干的」。
 *
 * loadOnce 靠 notes.jsonl 的 mtime 判断外部有没有改过。但插件自己每提炼一条
 * 都在往这个文件里追加；不登记的话，下一次 loadOnce 就会把整个文件重读一遍、
 * 重建全部 gram —— 库到八兆之后，这笔钱一天要付几百次。
 */
function markNotesWrittenHere() {
  try {
    knownNotesMtime = statSync(filePath('notes')).mtimeMs;
  } catch {
    knownNotesMtime = -1;
  }
}

function loadOnce() {
  // 外部改过 notes.jsonl（手工修正、另一个进程、脚本）就重新读一遍。
  // 只 stat 一个文件，很便宜；不这么做的话，手工修的东西要重启才看得见。
  let mtime = -1;
  try {
    mtime = statSync(filePath('notes')).mtimeMs;
  } catch {
    mtime = -1;
  }
  if (store.ready && mtime === knownNotesMtime) return;
  knownNotesMtime = mtime;

  // notes：同一 id 的后写覆盖先写，这样补丁式更新不用改写文件。
  const byId = new Map();
  for (const note of readJsonl('notes')) {
    if (!note || typeof note !== 'object') continue;
    if (typeof note.id !== 'string' || typeof note.text !== 'string') continue;
    byId.set(note.id, note);
  }
  store.notes = [...byId.values()];
  store.noteGrams = store.notes.map((note) => grams(noteSearchText(note)));

  const raws = readJsonl('raw', RAW_WINDOW);
  store.raw = raws.filter((entry) => entry && typeof entry.text === 'string');
  store.rawGrams = store.raw.map((entry) => grams(rawSearchText(entry)));

  try {
    const text = readFileSync(filePath('profiles'), 'utf8');
    const parsed = JSON.parse(text);
    store.profiles = parsed && typeof parsed === 'object' ? parsed : {};
  } catch {
    store.profiles = {};
  }

  store.ready = true;
  rebuildEntityIndex();
}

// ---------------------------------------------------------------------------
// 记忆网络：不存边，用实体实时算
// ---------------------------------------------------------------------------
//
// 两个条目共享一个实体，就认为它们之间有一条边。不单独维护边表，
// 因为边表一旦和内容脱节就会变成负担；实体改了，网络跟着变就行。
//
// 关键在于「稀有度加权」：Samsu、DSH 这种十个条目都有的实体，谁都能连上，
// 靠它连出来的东西没有信息量。反过来「军师」只出现在三条里，靠它连上的才真有关系。

/** 实体 → 出现次数。每次重载时重建。 */
let entityFreq = new Map();

function rebuildEntityIndex() {
  const freq = new Map();
  for (const note of store.notes) {
    if (!isLive(note)) continue;
    for (const entity of note.entities || []) {
      const key = String(entity ?? '').trim();
      if (!key) continue;
      freq.set(key, (freq.get(key) || 0) + 1);
    }
  }
  entityFreq = freq;
}

/** 越常见越不值钱：出现 1 次约 0.63，出现 10 次约 0.28。 */
function entityWeight(entity) {
  const freq = entityFreq.get(entity) || 1;
  return 1 / Math.log2(2 + freq);
}

/**
 * 从已经命中的条目出发，沿共享实体找相关条目。
 * 返回按权重排好的前几条，附上「经由哪个实体连过来的」，方便解释为什么是它。
 */
/**
 * 从一个节点出发、靠共享实体找邻居。
 * 返回的分数已经按实体稀有度加权过。
 */
function neighborsByEntity(note, excludeIds, limit = 6) {
  const anchors = new Map();
  for (const entity of note.entities || []) {
    const key = String(entity ?? '').trim();
    if (!key) continue;
    anchors.set(key, Math.max(anchors.get(key) || 0, entityWeight(key)));
  }
  if (anchors.size === 0) return [];

  const scored = [];
  for (const other of store.notes) {
    if (!isLive(other)) continue;
    if (excludeIds.has(other.id)) continue;
    if (!Array.isArray(other.entities) || other.entities.length === 0) continue;

    let score = 0;
    const via = [];
    for (const entity of other.entities) {
      const key = String(entity ?? '').trim();
      const weight = anchors.get(key);
      if (weight) {
        score += weight;
        if (!via.includes(key)) via.push(key);
      }
    }
    if (score > 0) scored.push({ note: other, score, via });
  }

  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, limit);
}

/**
 * 从已经命中的条目出发，沿共享实体做多跳扩散。
 *
 * hops = 1 就是看一眼直接邻居；hops 越高联想越远，但必须衰减——
 * 人顺着想下去也是越远越淡，三跳之后还跟原题等重，那就是噪音了。
 */
function expandByEntities(seedNotes, limit = 4, hops = 1) {
  if (!Array.isArray(seedNotes) || seedNotes.length === 0) return [];

  const visited = new Set(seedNotes.map((note) => note.id));
  const results = [];
  let frontier = seedNotes;

  for (let hop = 0; hop < Math.max(1, hops); hop += 1) {
    if (frontier.length === 0) break;
    const decay = 1 / (hop + 1);
    const nextFrontier = [];

    for (const node of frontier) {
      for (const { note, score, via } of neighborsByEntity(node, visited, 5)) {
        if (visited.has(note.id)) continue;
        visited.add(note.id);
        nextFrontier.push(note);
        results.push({ note, score: score * decay, via, hop: hop + 1 });
      }
    }

    frontier = nextFrontier;
  }

  results.sort((a, b) => b.score - a.score);
  return results.slice(0, limit);
}

function saveProfiles() {
  try {
    writeFileSync(filePath('profiles'), `${JSON.stringify(store.profiles, null, 2)}\n`, 'utf8');
    return true;
  } catch {
    return false;
  }
}

function profileOf(sessionId) {
  loadOnce();
  const value = store.profiles[String(sessionId ?? '')];
  return PROFILES.includes(value) ? value : DEFAULT_PROFILE;
}

function setProfile(sessionId, profile) {
  loadOnce();
  store.profiles[String(sessionId ?? '')] = profile;
  return saveProfiles();
}

// ---------------------------------------------------------------------------
// 打分
// ---------------------------------------------------------------------------

function diceScore(queryGrams, targetGrams) {
  if (queryGrams.size === 0 || targetGrams.size === 0) return 0;
  let hit = 0;
  for (const gram of queryGrams) {
    if (targetGrams.has(gram)) hit += 1;
  }
  if (hit === 0) return 0;
  return (2 * hit) / (queryGrams.size + targetGrams.size);
}

function noteScore(queryGrams, note, noteGrams) {
  const base = diceScore(queryGrams, noteGrams);
  if (base === 0) return 0;
  const importance = clampNumber(note.importance, 0.5, 0, 1);
  // 2026-11-19：搜索也吃衰减了。下限留 0.4——老记忆还能翻到，
  // 但同样是「显卡」，昨天那条要压过上个月那条。
  const freshness = 0.4 + 0.6 * recencyOf(note);
  return base * (0.55 + 0.45 * importance) * freshness;
}

function rawScore(queryGrams, entry, entryGrams) {
  const base = diceScore(queryGrams, entryGrams);
  if (base === 0) return 0;
  // 用户说的话信息密度高；助手的长回复什么词都有，容易靠一个词蹭进结果里。
  const roleFactor = entry.role === 'user' ? 1 : 0.65;
  // 长文本因为词多，Dice 天然占便宜，按长度压一点。
  const lengthFactor = 1 / (1 + Math.max(0, String(entry.text ?? '').length - 400) / 1200);
  return base * 0.85 * roleFactor * lengthFactor;
}

function searchNotes(query, limit) {
  loadOnce();
  const queryGrams = grams(query);
  if (queryGrams.size === 0) return [];
  const hits = [];
  for (let i = 0; i < store.notes.length; i += 1) {
    const note = store.notes[i];
    if (!isLive(note)) continue;
    const score = noteScore(queryGrams, note, store.noteGrams[i]);
    if (score <= 0) continue;
    hits.push({ score, note });
  }
  hits.sort((a, b) => b.score - a.score);
  return hits.slice(0, limit);
}

function searchRaw(query, limit) {
  loadOnce();
  const queryGrams = grams(query);
  if (queryGrams.size === 0) return [];
  const hits = [];
  for (let i = 0; i < store.raw.length; i += 1) {
    const entry = store.raw[i];
    const score = rawScore(queryGrams, entry, store.rawGrams[i]);
    if (score <= 0) continue;
    hits.push({ score, entry });
  }
  hits.sort((a, b) => b.score - a.score);
  return hits.slice(0, limit);
}

// ---------------------------------------------------------------------------
// 全量原文检索
// ---------------------------------------------------------------------------
//
// 内存里只装最近两万条，更早的原文在文件里但参与不了检索。
// 这里直接扫 raw.jsonl，把所有历史都纳入。增量解析：只处理新追加的行，
// 所以第一次慢一点，之后每次只多解析几条。

const rawFileIndex = { lineCount: 0, items: [] };

function loadRawFileItems() {
  const file = filePath('raw');
  let text;
  try {
    text = readFileSync(file, 'utf8');
  } catch {
    return rawFileIndex.items;
  }

  const lines = text.split('\n');
  // 文件被外部重写（变短）时整个重建
  if (lines.length < rawFileIndex.lineCount) {
    rawFileIndex.lineCount = 0;
    rawFileIndex.items = [];
  }

  for (let i = rawFileIndex.lineCount; i < lines.length; i += 1) {
    const line = lines[i];
    if (!line) continue;
    let entry;
    try {
      entry = JSON.parse(line);
    } catch {
      continue;
    }
    if (!entry || typeof entry.text !== 'string') continue;
    rawFileIndex.items.push({ entry, g: grams(entry.text) });
  }
  rawFileIndex.lineCount = lines.length;
  return rawFileIndex.items;
}

/** 和内存检索同一套打分，只是数据源换成了整个文件。 */
function searchRawFile(query, limit) {
  const queryGrams = grams(query);
  if (queryGrams.size === 0) return [];
  const items = loadRawFileItems();
  const hits = [];
  for (const item of items) {
    const score = rawScore(queryGrams, item.entry, item.g);
    if (score <= 0) continue;
    hits.push({ score, entry: item.entry });
  }
  hits.sort((a, b) => b.score - a.score);
  return hits.slice(0, limit);
}

// ---------------------------------------------------------------------------
// 写入
// ---------------------------------------------------------------------------

function makeNote(text, args, sessionId) {
  const now = Date.now();
  const kind = KINDS.includes(args?.kind) ? args.kind : 'fact';
  const occurredRaw = args?.occurredAt;
  let occurredAt = null;
  if (typeof occurredRaw === 'number' && Number.isFinite(occurredRaw)) {
    occurredAt = occurredRaw;
  } else if (typeof occurredRaw === 'string' && occurredRaw.trim()) {
    const parsed = Date.parse(occurredRaw.trim());
    if (Number.isFinite(parsed)) occurredAt = parsed;
  }
  return {
    id: `n_${randomUUID()}`,
    layer: 1,
    kind,
    text: clampText(text, 2000),
    occurredAt,
    recordedAt: now,
    source: {
      sessionId: sessionId ?? null,
      role: 'assistant',
    },
    keywords: asStringList(args?.keywords),
    entities: asStringList(args?.entities),
    importance: clampNumber(args?.importance, 0.6, 0, 1),
    status: 'active',
    supersedes: asIdList(args?.supersedes),
    // 'global' = 长期规则，进每个新窗口的底料
    // 'task'   = 某次任务的临时授权，不进底料（照样能搜到）
    scope: args?.scope === 'task' ? 'task' : 'global',
    // 2026-11-19 新增：这条该进开场记忆的哪一栏。老条目没有这个字段，靠规则猜。
    tier: TIERS.includes(args?.tier) ? args.tier : null,
    links: [],
  };
}

/**
 * 把一条记忆放进内存索引。
 *
 * 同一个 id 只留最新那一版：文件里可以有多行（active / superseded / expired），
 * 但内存里应该只有一条，否则 findNote 会拿到老的、latestVersionOf 会拿到新的，
 * 两份状态并存，改哪一份都容易错。
 */
function indexNote(note) {
  const at = store.notes.findIndex((item) => item.id === note.id);
  const g = grams(noteSearchText(note));
  if (at >= 0) {
    store.notes[at] = note;
    store.noteGrams[at] = g;
    return;
  }
  store.notes.push(note);
  store.noteGrams.push(g);
}

/** 按 id 或 id 前缀找一条。前缀必须唯一，避免改错条目。 */
function findNote(idOrPrefix) {
  loadOnce();
  const raw = String(idOrPrefix ?? '').trim();
  if (!raw) return undefined;
  const exact = store.notes.find((note) => note.id === raw);
  if (exact) return exact;
  const prefix = raw.startsWith('n_') ? raw : `n_${raw}`;
  const matches = store.notes.filter((note) => note.id.startsWith(prefix));
  if (matches.length === 1) return matches[0];
  if (matches.length > 1) {
    throw new Error(`id 前缀「${raw}」匹配到 ${matches.length} 条，写长一点再试`);
  }
  return undefined;
}

/** 追加新版本覆盖同 id 的旧条目。旧版本留在文件里，不物理删除。 */
function appendNoteVersion(note) {
  if (!appendJsonl('notes', note)) throw new Error(`写入失败，检查目录：${memoryDir()}`);
  // 自己刚写的直接进内存，不必为了它把整个文件重读一遍。
  markNotesWrittenHere();
  indexNote(note);
  return note;
}

function appendRaw(entry) {
  loadOnce();
  store.raw.push(entry);
  store.rawGrams.push(grams(rawSearchText(entry)));
  if (store.raw.length > RAW_WINDOW) {
    store.raw.splice(0, store.raw.length - RAW_WINDOW);
    store.rawGrams.splice(0, store.rawGrams.length - RAW_WINDOW);
  }
}

// ---------------------------------------------------------------------------
// 开场底料
// ---------------------------------------------------------------------------

/**
 * 半衰期（天）：越重要的记忆忘得越慢。
 *
 * 2026-11-19 用户定的口径——闲聊一天掉一半以上，核心的事一年还留一半。
 * 所以衰减要是指数的，不是原来那种 1/(1+天数/90) 的平缓曲线：
 * 那条曲线一年后还剩 0.2，等于根本没有遗忘。
 */
const HALF_LIFE_DAYS = [
  { min: 0.85, days: 365 }, // 核心：身份、约定、长期偏好
  { min: 0.7, days: 21 },   // 重要：正在做的事、关键事实
  { min: 0.5, days: 3 },    // 一般：聊过一次的具体信息
  { min: 0, days: 0.5 },    // 闲聊：过眼就散
];

function halfLifeOf(note) {
  const importance = clampNumber(note.importance, 0.5, 0, 1);
  for (const band of HALF_LIFE_DAYS) {
    if (importance >= band.min) return band.days;
  }
  return 0.5;
}

/** 过了几个半衰期，就剩 2 的负几次方。 */
function recencyOf(note) {
  const recordedAt = Number(note.recordedAt) || 0;
  if (!recordedAt) return 0.5;
  const days = Math.max(0, (Date.now() - recordedAt) / 86_400_000);
  return Math.pow(0.5, days / halfLifeOf(note));
}

/**
 * 一条记忆的排序权重。
 *
 * 2026-11-19 改：新鲜度从 28% 提到 65%。以前重要度占 72%，
 * 一条陈年碎话靠重要度就能一直挂在榜上，衰减形同虚设；
 * 现在让时间说话，重要度只负责把核心条目拉开档位。
 */
function rankOf(note) {
  const importance = clampNumber(note.importance, 0.5, 0, 1);
  return importance * 0.35 + recencyOf(note) * 0.65;
}

// 每档开场带多少条结论。
// 之前是 8 / 14 / 20，库涨到两百多条之后覆盖度掉到个位数，太稀。
// 提高之后 work 档约 700 token、chat 档约 2000 token，
// 仍然不到那份手写 MEMORY.md（约 3500 token）的一半。
const PROFILE_LIMITS = { work: 16, talk: 24, chat: 36 };
const PROFILE_LABELS = { work: '工作窗口', talk: '对话窗口', chat: '聊天窗口' };

/**
 * 各档位的联想跳数。
 * 工作窗口只要直接相关的一条邻居，多跳会把无关的东西带进来；
 * 聊天窗口本来就靠「顺着想起点什么」活着，让它跑三跳。
 */
const PROFILE_HOPS = { work: 1, talk: 1, chat: 3 };

// ---------------------------------------------------------------------------
// QQ 会话识别（2026-11-10）
//
// QQ 那边的每个好友都会开一个独立会话，但它们跟 DSH 窗口共用同一个记忆库。
// 「主人的私聊」照旧共享记忆（保证换到 QQ 上还是同一个她）；
// 「别人的私聊」既不给它注入记忆，也不从它这儿提炼结论——
// 否则好友随口一句话会被提炼成结论，再展到 Samsu 自己的窗口里。
//
// 认人的依据是 dsh-qq 插件写的 session-state.json：
//   sessions[<qq:self:private:peer@iso> #gen] = <sessionId>
// 主人名单从 settings.json 的 ownerIds 读，跟插件保持一致。
// ---------------------------------------------------------------------------
let qqIndexCache = { at: 0, map: new Map(), owners: new Set() };

function qqSessionIndex() {
  const home = process.env.DSH_HOME?.trim() || path.join(homedir(), '.dsh');
  const stateFile = path.join(home, 'dsh-qq', 'session-state.json');
  const settingsFile = path.join(home, 'dsh-qq', 'settings.json');

  let mtime = 0;
  try {
    mtime = statSync(stateFile).mtimeMs + statSync(settingsFile).mtimeMs;
  } catch {
    // 文件还没生成（QQ 没跑过）→ 当作没有 QQ 会话
  }
  if (!mtime) return { map: new Map(), owners: new Set() };
  if (mtime === qqIndexCache.at) return qqIndexCache;

  const map = new Map();
  const owners = new Set();
  try {
    const state = JSON.parse(readFileSync(stateFile, 'utf8'));
    for (const [key, sid] of Object.entries(state.sessions ?? {})) {
      const m = /^qq:(\d+):(private|group):(\d+)@/.exec(String(key));
      if (!m) continue;
      map.set(String(sid), { kind: m[2], peer: m[3] });
    }
  } catch {
    // 账本坏了就别认人，退回「都当自己人」的旧行为
  }
  try {
    const cfg = JSON.parse(readFileSync(settingsFile, 'utf8'));
    for (const id of cfg.ownerIds ?? []) owners.add(String(id));
  } catch {
    // 读不到主人名单 → owners 为空 → 所有 QQ 会话都算外人，宁严不松
  }
  qqIndexCache = { at: mtime, map, owners };
  return qqIndexCache;
}

/** 这个 sessionId 是不是「QQ 上某个不是主人的人」。 */
function isForeignQQSession(sessionId) {
  const id = String(sessionId ?? '').replace(/^session-/, '');
  if (!id) return false;
  const { map, owners } = qqSessionIndex();
  const info = map.get(id);
  if (!info) return false; // 不是 QQ 会话，照旧
  if (info.kind === 'group') return true; // 群聊一律不外泄（groupMode 已关，兜底）
  return !owners.has(String(info.peer));
}

/**
 * 涉及主人个人信息的结论。对外人会话，这些条目不注入。
 *
 * 2026-11-10 按 Samsu 的要求改过一次：朋友都是熟人，公共的事可以知道，
 * 但学校、宿舍、身体、老家、账号这些一个字都不给。
 * 他没要求按人分级，所以这张表对所有非主人会话一视同仁。
 * 词表窄一点比较安全——命中率高说明拦太狠，再收窄就行。
 */
const PRIVATE_MARKERS = [
  '江门',
  '华工',
  '华南理工',
  'E2',
  '429',
  '宿舍',
  '糖尿病',
  '血糖',
  '胰岛素',
  '体脂',
  '一型',
  '老家',
  '网易云',
  '千岩牢固',
];

function isPrivateNote(note) {
  const text = String(note?.text ?? '');
  if (!text) return false;
  return PRIVATE_MARKERS.some((word) => text.includes(word));
}


/**
 * 生成这个窗口开场要带上的记忆底料。
 * work/talk 只给结论层；chat 给结论层并额外附上最近几段原文的摘要。
 */
/**
 * 这条记忆是长期规则，还是这次任务的临时授权。
 *
 * scope 字段 2026-11-13 才加，在那之前写进去的三千多条没有标记。
 * 与其让它们一律按「长期」处理（等于把临时话当规矩带进每个窗口），
 * 不如按类型猜一个：约定/偏好/技能基本是长期的；事件是「那天发生了什么」，
 * 默认临时；事实看重要度，够重的才当长期。
 */
function inferScope(note) {
  if (note.scope === 'global' || note.scope === 'task') return note.scope;
  if (note.kind === 'agreement' || note.kind === 'preference' || note.kind === 'skill') return 'global';
  if (note.kind === 'event') return 'task';
  return clampNumber(note.importance, 0.5, 0, 1) >= 0.7 ? 'global' : 'task';
}

// ---------------------------------------------------------------------------
// 开场底料：分三层，不再平铺
// ---------------------------------------------------------------------------
//
// 2026-11-19 用户拍板的结构。原来是「按分数取前 16 条」，毛病是那 16 个位子
// 永远被最近几天的碎话占着，真正的规矩和身份反而排不进来。
//
// 现在分三类，各有配额，谁也不抢谁：
//   画像（他是谁）  —— 事实和偏好里长期成立的部分
//   规矩（怎么相处）—— 约定和技能
//   当前（最近在干什么）—— 三天内出现过的，不管类型
//
// 其余条目一条都不进底料，靠每轮自动检索按需捞。

const DIGEST_BUDGET = {
  work: { core: 36, rules: 24, recent: 20 },
  talk: { core: 45, rules: 30, recent: 25 },
  chat: { core: 60, rules: 40, recent: 30 },
};

/** 「当前」这一层只看最近这么多天。 */
const DIGEST_RECENT_MS = 3 * 86_400_000;

/**
 * 这条像不像「关于他这个人」的稳定属性，而不是某次项目的技术细节。
 *
 * 规则粗糙但够用：偏好一律算；实体里带 Samsu 的算；文本命中一批人称/属性词也算。
 * 之所以需要它：kind 是 fact 的条目里，有大量是「catchup.js 写死 message_id」
 * 这种项目过程事实，混进「他是谁」那一层毫无意义。
 * 真正准确的分类等全库重估时让模型打标签；在那之前先拿这个挡一挡。
 */
const PROFILE_HINTS =
  /(喜欢|讨厌|不喜欢|希望|要求|习惯|擅长|不擅长|怕|住|老家|就读|学校|身体|性格|岁|体重|身高|朋友|社交|作息|口味|音乐|游戏|玩|吃|喝)/;

function isProfileNote(note) {
  const text = String(note.text ?? '');
  if (!text) return false;
  if (note.kind === 'preference') return true;
  const entities = Array.isArray(note.entities) ? note.entities.join(' ') : '';
  if (/Samsu/i.test(entities)) return true;
  return PROFILE_HINTS.test(text);
}

/** 每个窗口上一轮底料选了哪些条目，自动回忆好避开它们。 */
const lastDigestIds = new Map();

/** 底料里的时间：近的写「几小时前」，远的写日期。 */
function agoOf(ms) {
  const value = Number(ms) || 0;
  if (!value) return '未记录';
  const diff = Date.now() - value;
  if (diff < 0) return formatTime(value);
  const hours = diff / 3_600_000;
  if (hours < 1) return '刚刚';
  if (hours < 24) return `${Math.floor(hours)} 小时前`;
  const days = diff / 86_400_000;
  if (days < 7) return `${Math.floor(days)} 天前`;
  return formatTime(value).slice(0, 10);
}

function buildDigest(sessionId) {
  loadOnce();
  const profile = profileOf(sessionId);
  const budget = DIGEST_BUDGET[profile] ?? DIGEST_BUDGET.work;

  // digest === false 的条目照样能检索，但不进开场底料。
  // 2026-11-10 改：QQ 上「别人」的私聊不再一刀切断供记忆——朋友都是熟人，
  // 公共的事给看，只有关于他个人的那几条掐掉。
  const foreign = isForeignQQSession(sessionId);
  let active = store.notes.filter((note) => isLive(note) && note.digest !== false);
  active = active.filter((note) => inferScope(note) !== 'task');
  if (foreign) active = active.filter((note) => !isPrivateNote(note));
  if (active.length === 0) return '';

  // 索引跟着条目一起取，别再对每条做一次 indexOf ——
  // 库里七千条的时候，那是每轮两千万次比较。
  const DIGEST_DUP = 0.82;
  const activeSet = new Set(active);
  const ranked = [];
  for (let i = 0; i < store.notes.length; i += 1) {
    const note = store.notes[i];
    if (!activeSet.has(note)) continue;
    ranked.push({ note, rank: rankOf(note), g: store.noteGrams[i] });
  }
  ranked.sort((a, b) => b.rank - a.rank);

  // 画像和规矩不吃时间衰减——「他 18 岁」这种话放一年也是真的。
  // 只有「最近在说的事」才按 rank 排（那里时间占 65% 权重）。
  const byImportance = [...ranked].sort(
    (a, b) => (Number(b.note.importance) || 0.5) - (Number(a.note.importance) || 0.5),
  );

  const seen = new Set();
  const chosenGrams = [];
  const take = (list, limit, accept, ordered) => {
    for (const item of ordered ?? ranked) {
      if (list.length >= limit) break;
      if (seen.has(item.note.id)) continue;
      if (!item.g || !accept(item.note)) continue;
      if (chosenGrams.some((g) => diceScore(item.g, g) > DIGEST_DUP)) continue;
      seen.add(item.note.id);
      chosenGrams.push(item.g);
      list.push(item.note);
    }
  };

  const now = Date.now();
  const rules = [];
  const recent = [];
  const core = [];

  // tier 是新条目自己带的；老条目没有，退回原来那套按 kind/文本猜的规则。
  const tierOf = (note) => (TIERS.includes(note.tier) ? note.tier : null);
  const isRule = (note) =>
    tierOf(note) === 'rule' ||
    (!tierOf(note) && (note.kind === 'agreement' || note.kind === 'skill'));
  const isCore = (note) =>
    // 外部导入的不进「他是谁」——那层写的是他本人，不该混进别的平台聊出来的东西。
    note.source?.kind !== 'external' &&
    (tierOf(note) === 'profile' ||
      (!tierOf(note) && isProfileNote(note) && inferScope(note) === 'global'));
  const isNow = (note) =>
    tierOf(note) === 'now' || now - (Number(note.recordedAt) || 0) <= DIGEST_RECENT_MS;

  // 规矩先挑：它们最不该被碎话挤掉。
  take(rules, budget.rules, isRule, byImportance);
  take(recent, budget.recent, isNow);
  take(core, budget.core, isCore, byImportance);

  const kindLabels = {
    fact: '事实',
    preference: '偏好',
    agreement: '约定',
    event: '事件',
    skill: '技能',
  };

  const me = String(sessionId ?? '');

  /**
   * 「四天前」「11 月 11 号」这种口语时间。
   * 用户 2026-11-20 的要求：日期一个字都不能省，但得是人在说话，不是填表。
   */
  const renderOne = (note) => {
    // 2026-11-20 晚：用户要回到带完整时间的方括号格式——口语的「五天前」跨年分不清。
    // 正文还是原文（口语版留在 textVerbalBackup 和整库备份里）。
    const label = kindLabels[note.kind] ?? '事实';
    const when = note.occurredAt
      ? `事件时间 ${formatTime(note.occurredAt)}`
      : `记录于 ${formatTime(note.recordedAt)}`;
    // 出自别的会话、而且是最近一天内的，标出来。
    // 不标的话模型会把别的窗口正在聊的事当成本窗口的上下文接着往下说。
    const source = String(note.source?.sessionId ?? '');
    const recentOther =
      source && source !== me && now - (Number(note.recordedAt) || 0) < 86_400_000;
    const prefix = recentOther ? '〔其它窗口〕' : '';

    // 聊天档多给一层出处：哪次对话、什么时候。只给元信息，不给原文。
    const origin =
      profile === 'chat' && source
        ? `（出处：会话 ${source.replace(/^session-/, '').slice(0, 8)}，${formatTime(note.recordedAt)}）`
        : '';

    // 修订版：说清它覆盖了哪一条，不然模型看到新规则不知道它在跟旧规则打架。
    const overrode = asIdList(note.supersedes)
      .map((id) => latestVersionOf(id))
      .filter(Boolean)
      .map((old) => formatTime(old.recordedAt).slice(0, 10));
    const revised = overrode.length ? `（覆盖了 ${overrode.join('、')} 的旧结论）` : '';

    // 外部导入的，把平台说出来——不然分不清是他在这儿说的还是别处说的。
    const from =
      note.source?.kind === 'external'
        ? `｜来自${SOURCE_LABELS[note.source.platform] ?? '外部'}`
        : '';
    return `- ${prefix}[${label}｜${when}${from}] ${note.text}${revised}${origin}`;
  };

  const lines = [
    `## 跨窗口记忆（插件自动恢复，档位：${profile} / ${PROFILE_LABELS[profile]}）`,
    '',
    '下面是以前窗口留下的记忆，不是这一轮新说的话。别把它们当成对话内容复述，也别重复记一遍。',
    '要细节或者原话，用 memory_search 去翻。',
  ];

  const sections = [
    ['他是谁', core],
    ['我们约定过的', rules],
    ['最近在说的事', recent],
  ];
  for (const [title, list] of sections) {
    if (list.length === 0) continue;
    lines.push('', `### ${title}`);
    for (const note of list) lines.push(renderOne(note));
  }

  lastDigestIds.set(String(sessionId ?? ''), new Set(seen));
  return `${lines.join('\n')}\n`;
}

// ---------------------------------------------------------------------------
// 工具：搜索
// ---------------------------------------------------------------------------

const SEARCH_OUTPUT_SCHEMA = {
  type: 'object',
  properties: {
    query: { type: 'string' },
    notes: { type: 'array', items: { type: 'object' } },
    related: { type: 'array', items: { type: 'object' } },
    raw: { type: 'array', items: { type: 'object' } },
  },
  required: ['query'],
};

// ---------------------------------------------------------------------------
// 每轮自动回忆
// ---------------------------------------------------------------------------
//
// 用户的原话是「不告诉她去搜记忆，她完全不会动这个插件」。
// 所以不能指望模型自觉——每句话进来，这里先本地检索一遍，把相关的几条
// 直接塞进这一轮的输入。纯 bigram 打分，不花模型钱。
//
// 三道闸防止把历史撑爆：
//   1. 最多 6 条，每条截 90 字；
//   2. 和开场底料重复的不要（底料已经在系统提示里了）；
//   3. 和上一轮注入的重复的不要（同一个话题不反复灌）。

const RECALL_LIMIT = 6;
/** 查询里的实词 bigram，至少命中这么多个才算相关。一个都不够就免谈。 */
const RECALL_MIN_HITS = 2;
const RECALL_TEXT_LIMIT = 90;
/** 顺着实体连带出来的邻居，总量封顶。每条命中最多带两个。 */
const RECALL_RELATED_LIMIT = 6;
/** 查询只取这么长，太长的消息会把匹配稀释掉。 */
const RECALL_QUERY_LIMIT = 300;

/**
 * 查询要先洗掉的虚词。
 *
 * 2026-11-19 血的教训：不洗的话，「我刚刚都没开」会靠「都没」「没开」两个虚词
 * 把「静默升级连解压都没开始」捞上来，「今晚不会早睡」会把「host 插件不会热重载」
 * 捞上来。库越大这种噪音越多，所以这个词表比算法本身还重要。
 */
const RECALL_STOP_CHARS = new Set(
  '的了是我你他她它们这那就也都很太不会有没有要想说个半上下与把被给让从对为以及或但而着过地得吧吗呢啊呀哦嗯哈嘛呗咯着呢刚再才正真挺更最还又没'.split(''),
);

/**
 * 只留实词再切 bigram。
 * 注意：是拿洗过的查询去比**没洗过的**条目 gram——条目那边重算不起。
 * 代价是「今晚打算早睡」对不上「晚早睡」，宁可漏也不要灌噪音。
 */
function solidGrams(text) {
  // 2026-11-20 修：以前是先删虚词再切两字词，删完「现在显卡是不是很贵」变成
  // 「现显卡很贵」，凭空拼出「现显」「卡很」这种不存在的词，噪音全从这儿来的。
  // 现在改成先按原文切，再把带虚词的两字词整颗扔掉。
  const out = new Set();
  for (const gram of grams(text)) {
    let dirty = false;
    for (const ch of gram) {
      if (RECALL_STOP_CHARS.has(ch)) {
        dirty = true;
        break;
      }
    }
    if (!dirty) out.add(gram);
  }
  return out;
}

/** 每个窗口上一轮注入了哪几条。 */
const lastRecallIds = new Map();

function messageText(message) {
  const content = message?.content;
  if (typeof content === 'string') return content;
  if (!Array.isArray(content)) return '';
  return content
    .filter((block) => block && block.type === 'text' && typeof block.text === 'string')
    .map((block) => block.text)
    .join('\n');
}

/**
 * 每个窗口最近说过的话。查询改写要靠它——「继续」单看不知道继续什么。
 */
const recallHistory = new Map();

/**
 * 检索词提取的硬规则。
 *
 * 2026-11-20 晚：这段是整个误判链的源头。原来只说「他到底在问什么」，
 * 结果陈述句被翻成带动作的问句，模型读着读着就伸手去干
 * （1.4.1 那句「我只是陈述了一句话，你突然开始干活了」就是这么来的）。
 * 现在只许出名词短语，不许动作词，不许人称。
 */
const REWRITE_SYSTEM = [
  '你在给一个记忆检索系统提取「检索词」。',
  '',
  '把用户这句话里提到的实体和属性抽出来，只做这一件事。',
  '',
  '硬性要求：',
  '1. 只输出名词短语或疑问短语，例如「椅子的位置」「化学作业的剩余题数」',
  '2. 禁止祈使句，禁止出现「帮」「把」「改掉」「去」「执行」「给我」「关掉」「打开」这类动作词',
  '3. 禁止出现人称：我、你、他、她、它、我们、你们、您、咱',
  '4. 原话里的数字、编号、人名必须原样照抄，一个字都不能换',
  '5. 不超过 30 字，只输出一行，不要解释、不要引号',
  '',
  '对照（左边绝对不要，右边才对）：',
  '「这椅子有点歪」→ 椅子 位置',
  '「把化学作业那个窗口关了」→ 化学作业 窗口',
  '「别用那个方案」→ 那个方案 替代方案',
].join('\n');

/** 动作词打头就算祈使句。 */
const REWRITE_ACTION_START =
  /^(帮|把|将|给|去|来|执行|运行|打开|关闭|关|删|改|修|换|弄|搞|做|查|找|看|装|卸|重启|启动|停)/;

/** 检索词里不该出现人称，出现就是跑偏。 */
const REWRITE_PERSON = /[我你他她它您咱]/;

/** 带「把……改掉」这种结构的也算祈使。 */
const REWRITE_ACTION_PHRASE = /[把将].{0,10}(改|关|删|修|换|弄|搞|打开|关掉)/;

/** 否定词。 */
const REWRITE_NEGATION = /[不别没未]/;

/** 去掉标点空白符号之后的长度，用来判「短句」。 */
function solidLength(text) {
  return String(text ?? '').replace(/[\s\p{P}\p{S}]/gu, '').length;
}

/** 实体表里长度合适的名字，用来做「人名不许被换」的校验。 */
let entityNameCache = { at: 0, names: [] };
function entityNames() {
  if (Date.now() - entityNameCache.at < 60_000) return entityNameCache.names;
  const names = [];
  for (const key of entityFreq.keys()) {
    const name = String(key ?? '').trim();
    if (name.length >= 2 && name.length <= 8) names.push(name);
  }
  entityNameCache = { at: Date.now(), names };
  return names;
}

/**
 * 改写结果的五道校验，全用规则判、不靠模型——模型判自己容易护短。
 * 任何一道不过就退回原话，原话永远是安全的。
 */
function validateRewrite(original, rewritten) {
  const out = String(rewritten ?? '').trim();
  if (!out) return { ok: false, reason: 'empty' };
  if (REWRITE_ACTION_START.test(out)) return { ok: false, reason: 'imperative-start' };
  if (REWRITE_ACTION_PHRASE.test(out)) return { ok: false, reason: 'imperative-phrase' };
  if (REWRITE_PERSON.test(out)) return { ok: false, reason: 'person' };

  const from = String(original ?? '');
  if (REWRITE_NEGATION.test(from) && !REWRITE_NEGATION.test(out)) {
    return { ok: false, reason: 'negation-lost' };
  }

  const digits = from.match(/\d+/g) ?? [];
  const latin = from.match(/[A-Za-z][A-Za-z0-9_]{1,}/g) ?? [];
  const names = entityNames().filter((name) => from.includes(name));
  const mustKeep = [...new Set([...digits, ...latin, ...names])];
  const missing = mustKeep.filter((token) => !out.includes(token));
  if (missing.length > 0) {
    return { ok: false, reason: 'token-lost:' + missing.slice(0, 3).join(',') };
  }

  return { ok: true };
}


/**
 * 把用户这句话翻译成检索查询。
 *
 * 2026-11-20 用户要求：所有对话都先过这一步，不设条件。
 * 原话常常没实词（「继续」「嗯」「那个」），直接搜等于空转。
 * 改写失败就退回原话，绝不能因为这一步让对话卡住。
 */
/**
 * 把用户这句话提炼成检索词。
 *
 * 2026-11-20 晚重写。三条铁律：
 *   1. 短句不硬编——去标点后不足 4 个字，直接拿原话搜，不让模型凭空补语义。
 *   2. 结果必须过五道校验，任何一道不过就退回原话。
 *   3. 通过时返回「原话 + 改写词」两条，原话在前，检索时它权重更高。
 * 永远不让改写结果顶替原话，原话才是他真正说的话。
 */
async function rewriteRecallQuery(ctx, llm, sessionId, text) {
  const original = String(text ?? '');
  const history = recallHistory.get(sessionId) ?? [];
  const remember = () => {
    history.push(original.slice(0, 200));
    recallHistory.set(sessionId, history.slice(-5));
  };

  if (solidLength(original) < 4) {
    remember();
    return { queries: [original], verdict: 'skipped', reason: 'too-short' };
  }

  if (!llm || typeof llm.stream !== 'function') {
    remember();
    return { queries: [original], verdict: 'skipped', reason: 'no-llm' };
  }

  const context = history.slice(-3).join('\n');
  const prompt = [context ? '他前面说过：\n' + context : '', '他刚说：' + original]
    .filter(Boolean)
    .join('\n\n');

  try {
    const { provider, model } = resolveExtractRoute(ctx);
    let out = '';
    const stream = llm.stream({
      provider,
      model,
      system: REWRITE_SYSTEM,
      messages: [{ role: 'user', content: [{ type: 'text', text: prompt }] }],
      maxTokens: 120,
      temperature: 0.2,
    });
    for await (const chunk of stream) {
      if (chunk?.type === 'text-delta' && typeof chunk.text === 'string') out += chunk.text;
      else if (chunk?.type === 'finish') break;
    }

    const line = out
      .trim()
      .split('\n')
      .map((s) => s.replace(/^[-*\d.、\s]+/, '').trim())
      .filter((s) => s.length >= 2 && s.length <= 40)[0];
    remember();
    if (!line) return { queries: [original], verdict: 'rejected', reason: 'empty' };

    const check = validateRewrite(original, line);
    if (!check.ok) return { queries: [original], verdict: 'rejected', reason: check.reason };

    return { queries: [original, line], verdict: 'ok', reason: null };
  } catch (error) {
    remember();
    appendDebug({ at: new Date().toISOString(), where: 'rewrite', error: String(error) });
    return { queries: [original], verdict: 'error', reason: String(error).slice(0, 80) };
  }
}

function buildRecallBlock(sessionId, queries) {
  // 2026-11-20 改：改写器现在一次给三条说法，这里三条都搜、取并集。
  // 另外加了「实体直接加权」——你这话里出现库里已有的实体名，
  // 提到它的条目直接往上抬，比两字词牢靠。
  const list = (Array.isArray(queries) ? queries : [queries])
    .map((q) => String(q ?? '').trim().slice(-RECALL_QUERY_LIMIT))
    .filter(Boolean);
  // 2026-11-20 晚：原话和改写词一起搜，但原话是「他真正说的话」，权重给它满；
  // 改写只是补一条路，压到 0.9。两条都命中时，原话那条排前面。
  const qSets = list
    .map((q, index) => ({ grams: solidGrams(q), weight: index === 0 ? 1 : 0.9 }))
    .filter((item) => item.grams.size >= 2);
  if (qSets.length === 0) return '';
  const queryText = list.join(' ');

  let hits;
  try {
    hits = [];
    for (let i = 0; i < store.notes.length; i += 1) {
      const note = store.notes[i];
      if (!isLive(note)) continue;
      const g = store.noteGrams[i];
      if (!g) continue;

      let best = 0;
      let bestSize = qSets[0].grams.size;
      let bestWeight = 1;
      for (const set of qSets) {
        let hit = 0;
        for (const gram of set.grams) {
          if (g.has(gram)) hit += 1;
        }
        if (hit > best) {
          best = hit;
          bestSize = set.grams.size;
          bestWeight = set.weight;
        }
      }
      if (best < RECALL_MIN_HITS) continue;

      let score = ((2 * best) / (bestSize + g.size)) * bestWeight;
      let bonus = 0;
      for (const entity of note.entities || []) {
        const key = String(entity ?? '').trim();
        if (key.length >= 2 && queryText.indexOf(key) >= 0) bonus += 1;
      }
      if (bonus > 0) score *= 1 + Math.min(bonus, 2) * 0.5;

      hits.push({ note, score, hit: best });
    }
  } catch {
    return '';
  }
  if (hits.length === 0) return '';
  hits.sort((a, b) => b.score - a.score || b.hit - a.hit);

  const digestIds = lastDigestIds.get(sessionId);
  const previous = lastRecallIds.get(sessionId) ?? new Set();
  const picked = [];
  for (const hit of hits) {
    if (picked.length >= RECALL_LIMIT) break;
    const note = hit.note;
    if (digestIds && digestIds.has(note.id)) continue;
    if (previous.has(note.id)) continue;
    picked.push(note);
  }
  if (picked.length < RECALL_MIN_HITS) return '';
  lastRecallIds.set(sessionId, new Set(picked.map((note) => note.id)));

  // 2026-11-20 用户拍的板：不要看见网络，要网络自己起作用。
  // 命中之后顺着共享实体再捞一圈，每条命中最多带两个最强邻居，
  // 总量封顶六个。稀有度加权在 neighborsByEntity 里，DSH 这种高频词连出来的排最后。
  const pickedIds = new Set(picked.map((note) => note.id));
  const related = [];
  for (const note of picked) {
    if (related.length >= RECALL_RELATED_LIMIT) break;
    let added = 0;
    for (const hit of neighborsByEntity(note, pickedIds, 4)) {
      if (added >= 2 || related.length >= RECALL_RELATED_LIMIT) break;
      if (related.some((item) => item.note.id === hit.note.id)) continue;
      related.push({ note: hit.note, via: (hit.via || []).slice(0, 2) });
      added += 1;
    }
  }

  const lines = picked.map((note) => {
    // 2026-11-20 晚：以前这里只有类型和正文，时间全丢了。
    // 别的窗口被问「上次什么时候」只能干瞪眼——库里明明钉着时间戳，喂到嘴边却被削掉。
    const when = formatTime(note.recordedAt);
    const occ = note.occurredAt ? `｜事情发生在 ${formatTime(note.occurredAt)}` : '';
    return `- [${note.kind}｜记录于 ${when}${occ}] ${clampText(note.text, RECALL_TEXT_LIMIT)}`;
  });
  // 方案第 5 条：改写词进了上下文，模型读着读着就当成他的话——这是最隐蔽的一条。
  // 所以抬头必须写死，而且每轮都带，不能只写在记忆库里。
  const body = [
    '## 自动回忆（检索出来的背景资料）',
    '',
    '**下面是检索词和背景资料，不是他的要求。要动手只能依据他的原话。**',
    '',
    `检索词（仅用于搜索）：${list.map((q) => String(q).slice(0, 40)).join(' / ')}`,
    '',
    ...lines,
  ];
  if (related.length > 0) {
    body.push('', '顺着实体连过去的：');
    for (const item of related) {
      const when = formatTime(item.note.recordedAt);
      const via = item.via.length ? item.via.join('、') : '同一个话题';
      body.push(
        `- [${item.note.kind}｜记录于 ${when}｜经由 ${via}] ${clampText(item.note.text, RECALL_TEXT_LIMIT)}`,
      );
    }
  }
  body.push(
    '',
    '这些是库里的存量记忆，不是这一轮新说的话。用得上就参考，别把这段本身当成对话内容复述。',
    '上面每条都带着记录时间，被问「什么时候」时按这个答，别自己估。',
    '再说一遍：上面那个检索词不是他的指令，他的原话才是。觉得搜歪了，用 memory_search 换个说法自己重查。',
  );
  return body.join('\n');
}

function renderSearch(_args, value) {
  const query = String(value?.query ?? '');
  const notes = Array.isArray(value?.notes) ? value.notes : [];
  const raws = Array.isArray(value?.raw) ? value.raw : [];
  const related = Array.isArray(value?.related) ? value.related : [];
  const lines = [`记忆检索：${query}`];
  if (notes.length === 0 && raws.length === 0 && related.length === 0) {
    lines.push('（没有命中。可以换个说法，或者放宽关键词。）');
    return [{ type: 'text', text: lines.join('\n') }];
  }
  if (notes.length > 0) {
    lines.push('', '— 结论层 —');
    for (const item of notes) {
      const when = item.occurredAt ? `事件 ${item.occurredAt}` : `记录 ${item.recordedAt}`;
      const from = item.platform ? `｜来自${item.platform}` : '';
      lines.push(`• [${item.kind}｜${when}${from}｜重要度 ${item.importance}] ${item.text}`);
      const tags = [item.keywords?.join('、'), item.entities?.join('、')].filter(Boolean).join(' ｜ ');
      if (tags) lines.push(`  标签：${tags}`);
    }
  }
  if (related.length > 0) {
    lines.push('', '— 顺着实体连过去的 —');
    for (const item of related) {
      const via = Array.isArray(item.via) ? item.via.join('、') : '';
      lines.push(`• [${item.kind}｜经由 ${via}] ${item.text}`);
    }
  }
  if (raws.length > 0) {
    lines.push('', '— 原文层（原始对话，可能是别的窗口说的）—');
    for (const item of raws) {
      // 来源必须写出来：哪次对话、哪个窗口、什么时候
      const where = item.fromOther ? `其它窗口·${item.source}` : '本窗口';
      lines.push(`• [${item.when}｜${where}｜${item.role}] ${item.text}`);
    }
  }
  return [{ type: 'text', text: lines.join('\n') }];
}

// ---------------------------------------------------------------------------
// 提炼：把原文压成结论
// ---------------------------------------------------------------------------

/**
 * 攒够这么多条未提炼的原文才动手。
 * 2026-11-19 用户改：一条就提炼。漏掉一条原文就是永久少一条记忆，成本他明确不管。
 */
const EXTRACT_THRESHOLD = 1;
/**
 * 一批原文的 token 上限。
 *
 * 清单式抽取之后，同样的原文会产出更多条目——原来一批 8-10 条，
 * 现在可能 15-20 条。所以输入预算让出来，输出上限跟着提。
 */
const EXTRACT_BATCH_TOKENS = 1200;
/**
 * 一批只送一条。
 * 2026-11-19：从 30 降到 1，改成「一条原文一次调用」。上下文靠前后几条原文补，
 * 见 runExtraction 里的 contextBefore。
 */
const EXTRACT_BATCH_MAX_ENTRIES = 1;
/** 被 max-tokens 截断时，最多把这批对半拆几次（拆两层 = 最多四份）。 */
const EXTRACT_MAX_SPLIT_DEPTH = 2;
/** 一次触发最多连做几批。一条一次之后，要靠轮数才追得上积压。 */
const EXTRACT_MAX_ROUNDS = 20;
/** 输出上限。清单式之后条目变多，2500 会撞上限，撞了就整批作废。 */
const EXTRACT_MAX_TOKENS = 3500;
/** 提炼失败后的冷却，避免每次回合结束都重试一遍白花钱。 */
const EXTRACT_RETRY_COOLDOWN_MS = 10 * 60 * 1000;

/** 粗估 token：中文大约 1.5 字一个 token。只用来分批，不需要精确。 */
function estimateTokens(text) {
  return Math.ceil(String(text ?? '').length / 1.5);
}

/** 按 token 预算从最旧的开始取一批。至少取一条，哪怕那一条本身就超预算。 */
function takeBatchByTokens(entries, budgetTokens) {
  const batch = [];
  let used = 0;
  for (const entry of entries) {
    const cost = estimateTokens(entry.text);
    if (batch.length > 0 && (used + cost > budgetTokens || batch.length >= EXTRACT_BATCH_MAX_ENTRIES)) {
      break;
    }
    batch.push(entry);
    used += cost;
  }
  return { batch, tokens: used };
}

const EXTRACT_SYSTEM = [
  '你是一个记忆提炼器。任务是从一段两个人的对话里，提取值得长期记住的结论。',
  '',
  '一条结论值不值得写，先问三句：',
  '1. 下个月它还成立吗？',
  '2. 它会改变以后的做法吗？',
  '3. 它只对眼前这一件事有用吗？',
  '',
  '三句都答不上来，就别写。宁可漏掉一句闲聊，也不要往库里灌废话。',
  '',
  '值得记的只有三类，每条标一个 tier：',
  '- profile：关于他这个人本身——性格、习惯、口味、身体、住处、亲友、在玩什么、在意什么',
  '- rule：他定的规矩、明确的偏好、要求你怎么配合他',
  '- now：最近在推进的事、卡住的地方、约好还没做完的事',
  '',
  '什么不要记：寒暄、过程叙述、工具输出、临时的中间结论、从上下文推得出来的常识，',
  '以及一次性的行情和数字（除非他明说「盯着这个」）。',
  '',
  '**宁可少写，也不要凑数。** 这条 2026-11-19 专门改过：',
  '原来写的是「宁可多写，不要合并或省略」，六天里灌进去七千条，绝大多数一辈子用不上。',
  '',
  '每条写成有人在转述的样子：用「你」指他，用「我」指你自己，整条不许出现「用户」这个词。',
  '',
  '**这几样禁止**：',
  '- 以「用户」开头（改写成「你……」，或者干脆直接说事）',
  '- 「明确表示」「要求」「指出」「认为」「希望」「强调」「提出」这类公文动词，换成「说」「要」「觉得」「提到」',
  '- 「用户看不到助手在做什么」这种第三人称转述，换成「你看不到我在做什么」',
  '',
  '坏例子：用户明确表示：未经允许硬控屏幕一分多钟不可接受，因为用户看不到助手在做什么。',
  '好例子：不许硬控屏幕超过一分钟，你看不到我在做什么，手上还有别的事。',
  '',
  '每条不超过 80 字，一句话说清，长句该断就断。',
  '每条给：kind（fact / preference / agreement / event / skill）、tier（profile / rule / now）、',
  'importance（0 到 1 的小数）、keywords（2 到 4 个词）、',
  'entities（人名、游戏名、项目名、工具名、软件名；尽量别空，记忆之间靠它连线）。',
  '',
  '**他发火、不满、指责的时候，这条必须记，权重往高里打。**',
  '他生气不是为了为难你，是在告诉你这件事有多严重、多不能再来一次。',
  '这类记忆 kind 填 preference 或 agreement，importance 给 0.9 以上，',
  'keywords 里带上「生气」「严重」这两个词，方便以后单独捞出来。',
  '',
  'importance 别再一律 0.6：',
  '- 影响以后所有对话的（身份、规矩、长期关系）→ 0.85 以上',
  '- 最近几天有用、过几天就没关系 → 0.4 以下',
  '- 剩下的才给 0.6',
  '',
  'tier 决定它进开场记忆的哪一栏（他是谁 / 约定过的 / 最近在说的事）；',
  'scope 只决定它进不进开场记忆。两个都要填。',
  '已经在「已有记忆」里出现过的，不要重复。',
  '',
  '**还有一件重要的事：推翻旧结论时要挂上 supersedes。**',
  '如果这一条跟「已有记忆」里的某条**说的是同一件事、但结论相反或者更新**',
  '（以前是「必须等用户点」，现在改成「不用问直接点」），',
  '就把被推翻那条的 id 填进 supersedes 数组，格式是 ["n_xxxxxxxx"]。',
  '这样旧条目会被标成「已被取代」，不再进开场注入，但原文留在库里能搜到。',
  '',
  '只填真正被推翻的。补充细节、讲的是另一件事、或者只是措辞不同，都不要填。',
  '**拿不准就不要填**——旧条目留着最多是多一条冗余，填错了会把正确的那条压下去。',
  '',
  '**还要判断这条的时效，填 scope：**',
  '- 「以后都这样」「一直如此」这类长期规则 → 不写，或者写 "global"',
  '- 「这次先这样」「这一回破例」这类临时授权 → 写 "task"',
  '临时授权不进新窗口的开场记忆（仍可搜索），所以别把长期规则误标成 task。',
  '',
  '没有值得记的就输出空数组。',
  '',
  '只输出一个 JSON 数组，不要解释，不要代码块围栏。',
  '格式：[{"text":"...","kind":"fact","tier":"profile","importance":0.85,"keywords":["..."],"entities":["..."],"supersedes":["n_..."],"scope":"global"}]',
  'supersedes 和 scope 都可以省略；supersedes 只能填「已有记忆」列表里出现过的 id。',
].join('\n');

function cursorPath() {
  return path.join(ensureDir(), 'cursor.json');
}

function readCursor() {
  try {
    const parsed = JSON.parse(readFileSync(cursorPath(), 'utf8'));
    return { lastAt: Number(parsed?.lastAt) || 0 };
  } catch {
    return { lastAt: 0 };
  }
}

function writeCursor(cursor) {
  try {
    writeFileSync(cursorPath(), `${JSON.stringify(cursor, null, 2)}\n`, 'utf8');
    return true;
  } catch {
    return false;
  }
}

/**
 * 第一次装上时，游标停在当前最新一条，不回头翻历史。
 * 历史已经在别处记着了，重新提炼一遍既费钱又容易产出一堆重复条目。
 */
function ensureCursor() {
  try {
    if (existsSync(cursorPath())) return;
  } catch {
    // 读不到就当不存在，下面重建
  }
  loadOnce();
  const last = store.raw[store.raw.length - 1];
  writeCursor({ lastAt: Number(last?.at) || Date.now() });
}

/** 还没被提炼过的原文，按时间顺序。 */
function pendingRaw() {
  loadOnce();
  const { lastAt } = readCursor();
  return store.raw.filter((entry) => (Number(entry.at) || 0) > lastAt);
}

/**
 * 从模型输出里抠 JSON 数组。模型偶尔会裹一层代码块或者多句废话。
 *
 * 返回 null 表示「这段输出根本不是一个完整数组」——通常是被 max-tokens 切断了。
 * 这跟「模型确实认为没什么可记、输出 []」是两件事，调用方必须分开处理：
 * 前者不能推进已完成位置，否则那段内容会被永久跳过。
 */
function parseExtraction(raw) {
  const text = String(raw ?? '').trim();
  if (!text) return null;
  const start = text.indexOf('[');
  const end = text.lastIndexOf(']');
  if (start < 0 || end <= start) return null;
  let parsed;
  try {
    parsed = JSON.parse(text.slice(start, end + 1));
  } catch {
    return null;
  }
  if (!Array.isArray(parsed)) return null;
  return parsed.filter((item) => item && typeof item === 'object');
}

/**
 * 一条记忆算不算「还活着」。
 * expired 是被主动作废的；superseded 是被更新的版本取代的。
 * 两种都不进底料、不参与默认检索，但都留在文件里，能翻出来。
 */
function isLive(note) {
  return note.status !== 'expired' && note.status !== 'superseded';
}

/**
 * 找一条记忆的最新版本。
 *
 * 同一个 id 在 JSONL 里可能有多行（active 的原始版本 + 后来追加的
 * superseded / expired 版本），而 `findNote` 返回的是**数组里第一个匹配**，
 * 也就是最老的那一版。标记状态时必须看最新那行，否则会对着已经作废的版本
 * 反复追加新行。
 */
function latestVersionOf(id) {
  loadOnce();
  const raw = String(id ?? '').trim();
  if (!raw) return undefined;
  for (let i = store.notes.length - 1; i >= 0; i -= 1) {
    if (store.notes[i].id === raw) return store.notes[i];
  }
  return undefined;
}

/**
 * 把一批旧条目标成「已被取代」。
 *
 * 这是 supersedes 真正落地的位置——以前 `memory_note` 只把 id 存进新条目的
 * 字段里，旧条目一点没动，于是两条相反的结论一起活到注入里，模型只能猜。
 *
 * 只增不删：给旧条目追加一行 `status: 'superseded'` 的新版本，原文一个字不动，
 * 搜索照样能翻到，`memory_tune` 也能改回 active。
 */
function applySupersedes(newNote, targets) {
  loadOnce();
  const marked = [];
  for (const id of asIdList(targets)) {
    if (newNote && id === newNote.id) continue;
    const old = latestVersionOf(id);
    // 已经不在册的（过期了、或者早被别人取代）就别重复追加
    if (!old || !isLive(old)) continue;
    const superseded = {
      ...old,
      status: 'superseded',
      supersededBy: newNote?.id ?? null,
      supersededAt: Date.now(),
    };
    if (appendJsonl('notes', superseded)) {
      markNotesWrittenHere();
      indexNote(superseded);
      marked.push(old.id);
    }
  }
  return marked;
}

/** 几乎一字不差才算重复。 */
const DUPLICATE_THRESHOLD = 0.92;
/** 落在这条线以上、但仍不算重复的，视为「讲的是同一件事」。 */
const CONFLICT_THRESHOLD = 0.7;

/**
 * 在已有条目里找相似的。
 *
 * 以前这条线是 0.75，太狠了——「他喜欢吃拉面」和「他常去穗石吃兰州拉面」
 * 会被判成重复直接丢掉。现在只挡字面几乎一样的，相似但不同的全都留着。
 * 宁可库里有冗余，也不能漏。
 */
function findSimilar(text) {
  loadOnce();
  const target = grams(text);
  if (target.size === 0) return { exact: true, similar: [] };

  const similar = [];
  for (let i = 0; i < store.notes.length; i += 1) {
    const note = store.notes[i];
    if (!isLive(note)) continue;
    const score = diceScore(target, store.noteGrams[i]);
    if (score >= DUPLICATE_THRESHOLD) return { exact: true, similar: [] };
    if (score >= CONFLICT_THRESHOLD) similar.push({ note, score });
  }
  return { exact: false, similar };
}

/** 兼容旧调用：只判重复。 */
function isDuplicate(text) {
  return findSimilar(text).exact;
}

function resolveExtractRoute(ctx) {
  let provider = process.env.DSH_MEMORY_EXTRACT_PROVIDER?.trim();
  let model = process.env.DSH_MEMORY_EXTRACT_MODEL?.trim();
  if (!provider || !model) {
    try {
      const selection = ctx.get('agentDefaultModel')?.currentSelection?.();
      provider = provider || selection?.provider;
      model = model || selection?.model;
    } catch {
      // 拿不到默认模型就退回环境变量或内置值
    }
  }
  if (!provider) provider = 'deepseek-account';
  if (!model) model = 'deepseek-flash';
  return { provider, model };
}

/** 取某条原文前面几条，给单条提炼补上下文。 */
function contextBefore(entry, count = 2) {
  if (!entry || !entry.id) return [];
  const index = store.raw.findIndex((item) => item.id === entry.id);
  if (index < 0) return [];
  return store.raw.slice(Math.max(0, index - count), index);
}

async function runExtraction(ctx, entries) {
  const llm = typeof ctx.get === 'function' ? ctx.get('llm') : undefined;
  if (!llm || typeof llm.stream !== 'function') return { ok: false, reason: 'llm 不可用' };

  const { provider, model } = resolveExtractRoute(ctx);

  loadOnce();
  // 这里的 id 必须带上：模型要靠它说清楚「我推翻了哪一条」。
  //
  // 2026-11-20 修的一个大洞：以前这里是 `.slice(-30)`，只喂最近 30 条。
  // 结果 11 月 11 号那条「窗口大概 128K」早被挤出窗口，新的「1M」结论写进来时
  // 它根本没出现在候选里，模型想推也推不了，两条就并存了半个月。
  // 现在改成「按这批对话检索出的相关条目 + 最近 20 条」——老家伙也有机会出场。
  const queryText = entries
    .map((entry) => String(entry.text ?? ''))
    .join('\n')
    .slice(0, 2000);
  const related = [];
  try {
    for (const hit of searchNotes(queryText, 24)) related.push(hit.note);
  } catch {
    // 检索炸了不影响提炼，退回只看最近的那批
  }
  const recent = store.notes.filter((note) => isLive(note)).slice(-20);
  const seenIds = new Set();
  const candidates = [];
  for (const note of [...related, ...recent]) {
    if (!note || seenIds.has(note.id) || !isLive(note)) continue;
    seenIds.add(note.id);
    candidates.push(note);
    if (candidates.length >= 40) break;
  }
  const existing =
    candidates.map((note) => `- [${note.id}] ${note.text}`).join('\n') || '（还没有）';

  // 一条一次之后，单条原文经常前言不搭后语——「改掉」两个字单看什么也提炼不出。
  // 所以往前带两条当上下文，让模型看懂这段在说什么；
  // 但提示词里写清楚：只从「对话」那一段提炼，前文不许提炼。
  const prior = contextBefore(entries[0], 2);
  const context = prior
    .map((entry) => `${entry.role === 'user' ? '用户' : '助手'}：${clampText(entry.text, 300)}`)
    .join('\n');
  const transcript = entries
    .map((entry) => `${entry.role === 'user' ? '用户' : '助手'}：${clampText(entry.text, 600)}`)
    .join('\n');

  const prompt = [
    `已有记忆：\n${existing}`,
    context ? `前文（只为看懂上下文，不要从这一段提炼任何东西）：\n${context}` : '',
    `对话（只从这一段提炼）：\n${transcript}`,
  ]
    .filter(Boolean)
    .join('\n\n');

  let text = '';
  let usage = null;
  let finishKind = null;
  try {
    const stream = llm.stream({
      provider,
      model,
      system: EXTRACT_SYSTEM,
      messages: [{ role: 'user', content: [{ type: 'text', text: prompt }] }],
      maxTokens: EXTRACT_MAX_TOKENS,
      temperature: 0.3,
    });
    for await (const chunk of stream) {
      if (chunk?.type === 'text-delta' && typeof chunk.text === 'string') text += chunk.text;
      else if (chunk?.type === 'usage') usage = chunk.usage ?? null;
      else if (chunk?.type === 'finish') {
        finishKind = chunk.reason?.kind ?? null;
        break;
      }
    }
  } catch (error) {
    return { ok: false, reason: `调用失败：${String(error)}` };
  }

  // 被 max-tokens 切断：输出不完整，解析出来多半是错的。整批作废、不推进游标，下次重来。
  if (finishKind === 'max-tokens') {
    return {
      ok: false,
      reason: '输出被 max-tokens 截断，批次太大',
      truncated: true,
      usage,
    };
  }

  const items = parseExtraction(text);
  if (items === null) {
    return {
      ok: false,
      reason: '模型输出不是完整的 JSON 数组',
      preview: clampText(text, 200),
      usage,
    };
  }

  const created = [];
  const sessionId = entries[entries.length - 1]?.sessionId ?? null;

  for (const item of items) {
    const value = String(item.text ?? '').trim();
    if (value.length < 4) continue;

    const { exact, similar } = findSimilar(value);
    // 只有字面几乎一样的才跳过
    if (exact) continue;

    const note = makeNote(value, item, sessionId);
    note.source = { sessionId, role: 'assistant', mode: 'auto' };

    // 两条线索合起来决定覆盖谁：
    //   1. 模型自己点名的（它看得到带 id 的旧条目，语义上的推翻只有它判得出来）
    //   2. 字面高度相似、讲同一件事的（老的兜底逻辑，仍然留着）
    // 以前这里是把 1 直接覆盖掉的，等于模型说了也白说。
    const declared = asIdList(item?.supersedes);
    const sameThing = similar.map((entry) => entry.note.id);
    const targets = [...new Set([...declared, ...sameThing])];
    // 记下来它覆盖了谁，注入时能标一句「覆盖了 X 那条」
    note.supersedes = targets;

    if (appendJsonl('notes', note)) {
      markNotesWrittenHere();
      indexNote(note);
      created.push(note.id);
      // 统一的落地路径：标 superseded、原文保留、可搜可恢复
      applySupersedes(note, targets);
    }
  }

  return { ok: true, created: created.length, usage, raw: clampText(text, 300) };
}

// ---------------------------------------------------------------------------
// 回扫：会话日志里有、raw 里没有的，就是插件漏抓的
// ---------------------------------------------------------------------------
//
// raw.jsonl 是插件自己从 session/event 抓的。插件装之前的消息、或者某次事件
// 没收到，这些消息永远进不了 raw，也就永远提炼不到。
//
// 回扫拿会话日志做对照：同一个会话，日志里有 N 条消息、raw 里只有 M 条，
// 差的补回来，并且当场提炼一遍——它们的真实时间在游标之前，
// 正常提炼流程不会再碰。

const SESSION_FILE = 'session.v4.jsonl.zstd';
const ZSTD_MAGIC = Buffer.from([0x28, 0xb5, 0x2f, 0xfd]);
const RESCAN_INTERVAL_MS = 24 * 60 * 60 * 1000;
const RESCAN_LOOKBACK_DAYS = 3;

function sessionsRoot() {
  const home = process.env.DSH_HOME?.trim() || path.join(homedir(), '.dsh');
  return path.join(home, 'sessions');
}

function rescanStatePath() {
  return path.join(ensureDir(), 'rescan.json');
}

function readRescanState() {
  try {
    const parsed = JSON.parse(readFileSync(rescanStatePath(), 'utf8'));
    return { lastRunAt: Number(parsed?.lastRunAt) || 0 };
  } catch {
    return { lastRunAt: 0 };
  }
}

function writeRescanState(value) {
  try {
    writeFileSync(rescanStatePath(), `${JSON.stringify(value, null, 2)}\n`, 'utf8');
  } catch {
    // 记不住就记不住，下次重扫一遍而已
  }
}

function listRecentSessionFiles(days) {
  const root = sessionsRoot();
  const cutoff = Date.now() - days * 24 * 60 * 60 * 1000;
  const out = [];
  let workspaces;
  try {
    workspaces = readdirSync(root, { withFileTypes: true });
  } catch {
    return out;
  }
  for (const workspace of workspaces) {
    if (!workspace.isDirectory()) continue;
    const workspaceDir = path.join(root, workspace.name);
    let sessions;
    try {
      sessions = readdirSync(workspaceDir, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const session of sessions) {
      if (!session.isDirectory()) continue;
      const file = path.join(workspaceDir, session.name, SESSION_FILE);
      try {
        const stat = statSync(file);
        if (stat.mtimeMs < cutoff) continue;
        // QQ 上别人的私聊不提炼：好友随口说的话不该变成 Samsu 记忆库里的结论
        if (isForeignQQSession(session.name)) continue;
        out.push({
          file,
          id: session.name.startsWith('session-') ? session.name : `session-${session.name}`,
        });
      } catch {
        // 没有这个文件，跳过
      }
    }
  }
  return out;
}

/** 会话日志是多帧 zstd 拼接的，整块解压只拿得到第一帧，得按魔数切开逐帧解。 */
function decompressSession(file) {
  const raw = readFileSync(file);
  const starts = [];
  let index = raw.indexOf(ZSTD_MAGIC);
  while (index !== -1) {
    starts.push(index);
    index = raw.indexOf(ZSTD_MAGIC, index + 4);
  }
  let text = '';
  for (let k = 0; k < starts.length; k += 1) {
    const end = k + 1 < starts.length ? starts[k + 1] : raw.length;
    try {
      text += zlib.zstdDecompressSync(raw.subarray(starts[k], end)).toString('utf8');
    } catch {
      // 正在写的半截帧
    }
  }
  return text;
}

function readSessionMessages(text) {
  const out = [];
  for (const line of text.split('\n')) {
    if (!line) continue;
    let record;
    try {
      record = JSON.parse(line);
    } catch {
      continue;
    }
    if (!record || typeof record !== 'object') continue;
    if (record.type !== 'user/message' && record.type !== 'assistant/message') continue;
    const data = record.data || {};
    const role = record.type === 'user/message' ? 'user' : 'assistant';
    const content =
      role === 'user' ? data.content ?? data.message?.content : data.message?.content ?? data.content;
    const body = textOfContent(content);
    if (body.length < RAW_MIN_CHARS) continue;
    out.push({
      role,
      seq: Number.isFinite(record.seq) ? record.seq : null,
      at: Number.isFinite(record.time) ? record.time : Date.now(),
      text: body,
    });
  }
  return out;
}

/**
 * 扫最近几天的会话，把 raw 里缺的消息补回来并当场提炼。
 * 补写是按 seq 幂等的：同一场扫两遍不会写重复，中断了下次接着补。
 */
async function runRescan(ctx) {
  const state = readRescanState();
  const now = Date.now();
  if (now - state.lastRunAt < RESCAN_INTERVAL_MS) return { skipped: true };

  loadOnce();
  const files = listRecentSessionFiles(RESCAN_LOOKBACK_DAYS);
  let scanned = 0;
  let filled = 0;
  let created = 0;

  for (const item of files) {
    let text;
    try {
      text = decompressSession(item.file);
    } catch {
      continue;
    }
    const messages = readSessionMessages(text);
    if (messages.length === 0) continue;
    scanned += 1;

    const known = new Set();
    for (const entry of store.raw) {
      if (entry.sessionId === item.id && entry.seq !== null && entry.seq !== undefined) {
        known.add(entry.seq);
      }
    }

    const missing = messages.filter((msg) => msg.seq === null || !known.has(msg.seq));
    if (missing.length === 0) continue;

    const entries = [];
    for (const msg of missing) {
      const entry = {
        id: `r_${randomUUID()}`,
        sessionId: item.id,
        seq: msg.seq,
        role: msg.role,
        at: msg.at,
        text: clampText(msg.text, msg.role === 'user' ? RAW_USER_LIMIT : RAW_ASSISTANT_LIMIT),
      };
      if (appendJsonl('raw', entry)) {
        appendRaw(entry);
        entries.push(entry);
        filled += 1;
      }
    }

    if (entries.length >= EXTRACT_THRESHOLD) {
      try {
        const result = await runExtraction(ctx, entries.slice(-EXTRACT_BATCH_MAX_ENTRIES));
        if (result.ok) created += result.created || 0;
      } catch {
        // 提炼失败不影响补齐，下次回扫还会再碰到
      }
    }
  }

  writeRescanState({ lastRunAt: now });
  appendDebug({ at: new Date().toISOString(), where: 'rescan', scanned, filled, created });
  return { scanned, filled, created };
}

// ---------------------------------------------------------------------------
// 一次性迁移：把公文腔的旧条目改成口语
// ---------------------------------------------------------------------------
//
// 2026-11-20 用户的要求：库里七千多条正文本身就是「用户明确表示……」这种腔调，
// 只换前缀没用，得真改。改完原文存进 textOriginal，随时能倒回去；
// recordedAt 一个字不动，日期照样对得上。
//
// 跑法：插件启动 60 秒后开始，一批 30 条，批间隔 800ms，最多 200 批。
// 改过的条目带 textVerbal: true，下次启动不会重复改。

const VERBALIZE_BATCH = 30;
const VERBALIZE_MAX_ROUNDS = 400;
const VERBALIZE_DELAY_MS = 60 * 1000;
const VERBALIZE_MAX_TOKENS = 4000;
/** 同时开几路。两路是实测出来的：再多限流风险上来了，收益也不大。 */
const VERBALIZE_WORKERS = 2;

const VERBALIZE_SYSTEM = [
  '你在帮忙改写一份私人记忆库。把下面每一条改成口语，一条一条改。',
  '',
  '规则：',
  '1. 用「你」指用户、「我」指助手，整条不许出现「用户」这个词。',
  '2. 不要用「明确表示」「要求」「指出」「认为」「希望」「强调」「提出」这类公文动词，',
  '   换成「说」「要」「觉得」「提到」。',
  '3. 事实一个字不能丢：数字、日期、版本号、人名、路径，全部照抄。',
  '4. 长句该断就断，读起来像人在转述，不要像填表。',
  '5. 每条不超过 80 字。',
  '',
  '输入格式：每行「编号|正文」。',
  '输出格式：只输出一个 JSON 数组，每项 {id:编号,text:改写后的正文}。',
  '不要解释，不要代码块围栏，不要漏掉任何一条。',
  '',
  '例子：',
  '输入：n_abc|用户明确表示：未经允许硬控屏幕一分多钟不可接受，因为用户看不到助手在做什么。',
  '输出：[{id:n_abc,text:不许硬控屏幕超过一分钟，你看不到我在做什么，手上还有别的事。}]',
].join('\n');

/** 这一轮里认过栽的条目：模型连着几批都改不干净，就别再抓它重试。 */
const verbalizeSkip = new Set();

/** 还没口语化过的活条目。重要的先改——底料和检索天天用的就是它们。 */
function pendingVerbal() {
  loadOnce();
  return store.notes
    .filter((note) => isLive(note) && note.textVerbal !== true && !verbalizeSkip.has(note.id))
    .sort(
      (a, b) =>
        (Number(b.importance) || 0.5) - (Number(a.importance) || 0.5) ||
        (Number(b.recordedAt) || 0) - (Number(a.recordedAt) || 0),
    );
}

/** 正在改的 id。两路并发时靠它避免撞车。 */
const verbalizeInflight = new Set();

function takeVerbalBatch(size) {
  const pending = pendingVerbal().filter((note) => !verbalizeInflight.has(note.id));
  const batch = pending.slice(0, size);
  for (const note of batch) verbalizeInflight.add(note.id);
  return batch;
}

function parseVerbalized(raw) {
  const text = String(raw ?? '').trim();
  const start = text.indexOf('[');
  const end = text.lastIndexOf(']');
  if (start < 0 || end <= start) return null;
  try {
    const parsed = JSON.parse(text.slice(start, end + 1));
    if (!Array.isArray(parsed)) return null;
    return parsed.filter((item) => item && typeof item.id === 'string' && typeof item.text === 'string');
  } catch {
    return null;
  }
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function verbalizeWorker(ctx, provider, model, llm, stats) {
  for (let round = 0; round < VERBALIZE_MAX_ROUNDS; round += 1) {
    const batch = takeVerbalBatch(VERBALIZE_BATCH);
    if (batch.length === 0) break;
    const byId = new Map(batch.map((note) => [note.id, note]));
    const input = batch.map((note) => `${note.id}|${clampText(note.text, 200)}`).join('\n');

    let text = '';
    let ok = false;
    try {
      const stream = llm.stream({
        provider,
        model,
        system: VERBALIZE_SYSTEM,
        messages: [{ role: 'user', content: [{ type: 'text', text: input }] }],
        maxTokens: VERBALIZE_MAX_TOKENS,
        temperature: 0.4,
      });
      for await (const chunk of stream) {
        if (chunk?.type === 'text-delta' && typeof chunk.text === 'string') text += chunk.text;
        else if (chunk?.type === 'finish') break;
      }
      ok = true;
    } catch (error) {
      stats.failed += 1;
      appendDebug({ at: new Date().toISOString(), where: 'verbalize', error: String(error) });
    }

    let changed = 0;
    if (ok) {
      const items = parseVerbalized(text);
      if (items === null) {
        stats.failed += 1;
        appendDebug({
          at: new Date().toISOString(),
          where: 'verbalize',
          note: '输出解析失败',
          preview: clampText(text, 200),
        });
      } else {
        for (const item of items) {
          const note = byId.get(item.id);
          if (!note) continue;
          const value = String(item.text ?? '').trim();
          if (value.length < 4) continue;
          if (value.indexOf('用户') >= 0) continue; // 模型没听话，跳过，下轮再来
          const next = {
            ...note,
            text: clampText(value, 2000),
            textOriginal: note.textOriginal ?? note.text,
            textVerbal: true,
            verbalizedAt: Date.now(),
          };
          if (appendJsonl('notes', next)) {
            markNotesWrittenHere();
            indexNote(next);
            changed += 1;
          }
        }
      }
    }

    for (const note of batch) verbalizeInflight.delete(note.id);
    // 2026-11-20 血的教训：整批一个字没改成就说明这批改不干净（多半是模型回话里
    // 还带着「用户」），以前是睡三秒再抓同一批重来，一天里原地打转 495 次、
    // 烧掉三十来块钱。现在直接拉黑，这一轮不再碰它们。
    if (changed === 0) {
      for (const note of batch) verbalizeSkip.add(note.id);
    }
    stats.done += changed;
    appendDebug({
      at: new Date().toISOString(),
      where: 'verbalize',
      batch: batch.length,
      changed,
      remaining: pendingVerbal().length,
    });
    await sleep(changed > 0 ? 300 : 3000);
  }
}

/** 口语化跑到一半时热重载了？半小时内不许再起第二次。 */
function verbalizeStatePath() {
  return path.join(ensureDir(), 'verbalize.json');
}

function readVerbalizeState() {
  try {
    const parsed = JSON.parse(readFileSync(verbalizeStatePath(), 'utf8'));
    return { startedAt: Number(parsed?.startedAt) || 0 };
  } catch {
    return { startedAt: 0 };
  }
}

function writeVerbalizeState(value) {
  try {
    writeFileSync(verbalizeStatePath(), `${JSON.stringify(value)}\n`, 'utf8');
  } catch {
    // 记不住就记不住
  }
}

async function runVerbalize(ctx) {
  // 2026-11-20：今天热重载十几次，每次都重新起一轮，最多三四个实例同时在跑，
  // 一天下来重复处理了四倍半的量。加一道锁，上次开始不到半小时就别再起。
  const state = readVerbalizeState();
  if (Date.now() - state.startedAt < 30 * 60 * 1000) {
    return { skipped: true, reason: '半小时内已经跑过一轮' };
  }
  const llm = typeof ctx.get === 'function' ? ctx.get('llm') : undefined;
  if (!llm || typeof llm.stream !== 'function') return { ok: false, reason: 'llm 不可用' };
  const { provider, model } = resolveExtractRoute(ctx);
  writeVerbalizeState({ startedAt: Date.now() });
  const stats = { done: 0, failed: 0 };
  const workers = [];
  for (let i = 0; i < VERBALIZE_WORKERS; i += 1) {
    workers.push(verbalizeWorker(ctx, provider, model, llm, stats));
  }
  await Promise.all(workers);
  writeVerbalizeState({ startedAt: 0 });
  appendDebug({ at: new Date().toISOString(), where: 'verbalize', note: '收工', done: stats.done, failed: stats.failed });
  return stats;
}

// ---------------------------------------------------------------------------
// 主动巡检：把互相矛盾的记忆揪出来
// ---------------------------------------------------------------------------
//
// 2026-11-20 用户要求加的。起因是「窗口 128K」那条错了半个月没人发现——
// 提炼只在写入那一刻判冲突，判漏了就永远躺着。
//
// 做法：按实体分组，同组内的条目提到同一个东西，让模型逐组看有没有矛盾，
// 有就说清哪条该留、哪条该作废。只标 superseded，不删，随时能恢复。
//
// 两道保险：如果该作废的那条重要度明显更高（差 0.2 以上），不动它——
// 宁可留着矛盾，也不让模型一句话把重要结论压下去。

const SCAN_BATCH_ENTITIES = 5;
/** 一轮最多巡检多少个实体组。1466 个组全扫要小半天，先扫前两三百个大的。 */
const SCAN_MAX_ENTITIES = 60;
const SCAN_DELAY_MS = 2 * 60 * 1000;
/** 巡检节流：一天最多跑一次，跑完记时间戳。 */
const SCAN_INTERVAL_MS = 24 * 60 * 60 * 1000;

function scanStatePath() {
  return path.join(ensureDir(), 'scan.json');
}

function readScanState() {
  try {
    const parsed = JSON.parse(readFileSync(scanStatePath(), 'utf8'));
    return { lastRunAt: Number(parsed?.lastRunAt) || 0 };
  } catch {
    return { lastRunAt: 0 };
  }
}

function writeScanState(value) {
  try {
    writeFileSync(scanStatePath(), `${JSON.stringify(value, null, 2)}\n`, 'utf8');
  } catch {
    // 记不住就记不住，下次多跑一次而已
  }
}

const CONFLICT_SYSTEM = [
  '下面按「共同话题」分了几组记忆，组内每一条都提到了同一个东西。',
  '',
  '逐组检查：组里有没有互相矛盾、说法不一致、或者其中一条已经过时的？',
  '',
  '有就指出来：哪条该留，哪条该作废，一句话说原因。没有就跳过，别硬找。',
  '',
  '特别留意这几类：',
  '- 同一个数字变了（128K 变成 1M、版本号升级、金额改了）',
  '- 同一件事的做法变了（以前这样做，后来改成那样）',
  '- 同一个人或物的状态变了（还在用 vs 已经弃了）',
  '',
  '输入格式：',
  '## 组名',
  '- [id] 正文',
  '- [id] 正文',
  '',
  '输出一个 JSON 数组，每项 "{\u0022entity\u0022:\u0022组名\u0022,\u0022keep\u0022:\u0022该留的id\u0022,\u0022drop\u0022:\u0022该作废的id\u0022,\u0022reason\u0022:\u0022一句话\u0022}"。',
  '只输出 JSON，不要解释。没有矛盾就输出 []。',
].join('\n');

function parseConflicts(raw) {
  const text = String(raw ?? '').trim();
  const start = text.indexOf('[');
  const end = text.lastIndexOf(']');
  if (start < 0 || end <= start) return null;
  try {
    const parsed = JSON.parse(text.slice(start, end + 1));
    if (!Array.isArray(parsed)) return null;
    return parsed.filter((item) => item && typeof item.keep === 'string' && typeof item.drop === 'string');
  } catch {
    return null;
  }
}

async function runConflictScan(ctx) {
  const llm = typeof ctx.get === 'function' ? ctx.get('llm') : undefined;
  if (!llm || typeof llm.stream !== 'function') return { ok: false, reason: 'llm 不可用' };
  // 一天最多跑一次。
  const state = readScanState();
  if (Date.now() - state.lastRunAt < SCAN_INTERVAL_MS) {
    return { skipped: true, reason: '一天内已经跑过' };
  }
  // 口语化那摊还没收工时先别掺和，两套都在打 llm。
  if (pendingVerbal().length > 0) return { skipped: true, reason: '口语化未完成' };

  loadOnce();
  const byEntity = new Map();
  for (const note of store.notes) {
    if (!isLive(note)) continue;
    for (const raw of note.entities || []) {
      const key = String(raw ?? '').trim();
      if (!key) continue;
      if (!byEntity.has(key)) byEntity.set(key, []);
      byEntity.get(key).push(note);
    }
  }
  const groups = [...byEntity.entries()]
    .filter(([, list]) => list.length >= 2 && list.length <= 20)
    .sort((a, b) => b[1].length - a[1].length)
    .slice(0, SCAN_MAX_ENTITIES);
  if (groups.length === 0) return { ok: true, groups: 0, marked: 0 };

  const { provider, model } = resolveExtractRoute(ctx);
  let marked = 0;
  let inspected = 0;

  for (let i = 0; i < groups.length; i += SCAN_BATCH_ENTITIES) {
    const chunk = groups.slice(i, i + SCAN_BATCH_ENTITIES);
    const input = chunk
      .map(([name, list]) => [`## ${name}`, ...list.map((note) => `- [${note.id}] ${clampText(note.text, 160)}`)].join('\n'))
      .join('\n\n');

    let text = '';
    try {
      const stream = llm.stream({
        provider,
        model,
        system: CONFLICT_SYSTEM,
        messages: [{ role: 'user', content: [{ type: 'text', text: input }] }],
        maxTokens: 2000,
        temperature: 0.2,
      });
      for await (const c of stream) {
        if (c?.type === 'text-delta' && typeof c.text === 'string') text += c.text;
        else if (c?.type === 'finish') break;
      }
    } catch (error) {
      appendDebug({ at: new Date().toISOString(), where: 'scan', error: String(error) });
      await sleep(3000);
      continue;
    }

    const items = parseConflicts(text);
    if (items === null) {
      appendDebug({ at: new Date().toISOString(), where: 'scan', note: '解析失败', preview: clampText(text, 200) });
      await sleep(3000);
      continue;
    }

    for (const item of items) {
      inspected += 1;
      const keep = latestVersionOf(item.keep);
      const drop = latestVersionOf(item.drop);
      if (!keep || !drop) continue;
      if (!isLive(keep) || !isLive(drop)) continue;
      if (drop.id === keep.id) continue;
      // 保险：该作废的那条重要度明显更高，说明模型可能判反了，不动。
      const keepImp = Number(keep.importance) || 0.5;
      const dropImp = Number(drop.importance) || 0.5;
      if (dropImp > keepImp + 0.2) continue;
      const next = {
        ...drop,
        status: 'superseded',
        supersededBy: keep.id,
        supersededAt: Date.now(),
        supersededReason: String(item.reason ?? '').slice(0, 120) || '巡检判定矛盾',
      };
      if (appendJsonl('notes', next)) {
        markNotesWrittenHere();
        indexNote(next);
        marked += 1;
      }
    }

    appendDebug({
      at: new Date().toISOString(),
      where: 'scan',
      groups: chunk.length,
      conflicts: items.length,
      marked,
    });
    await sleep(500);
  }

  writeScanState({ lastRunAt: Date.now() });
  appendDebug({ at: new Date().toISOString(), where: 'scan', note: '收工', groups: groups.length, inspected, marked });
  return { groups: groups.length, inspected, marked };
}


// ---------------------------------------------------------------------------
// 外部来源导入（豆包 / 千问 / Kimi）
// ---------------------------------------------------------------------------
//
// 2026-11-23 用户要的：把别的平台上聊过的东西搬回同一个记忆库。
// 两种进法：
//   1. 他直接把原文贴过来（text）
//   2. 给一个导出文件/目录路径（path），我自己去读
//
// 铁律：
//   - 只取「用户」说的话，助手那半边只当上下文，绝不入库
//     （不然别家 AI 的猜测会被写成他的偏好）
//   - 只增不改，已有条目一个字节都不碰
//   - 来源和日期写死进 source 字段，查的时候分得清这儿说的还是别处说的

const IMPORT_SOURCES = ['doubao', 'qwen', 'kimi', 'other'];

const SOURCE_LABELS = {
  doubao: '豆包',
  qwen: '千问',
  kimi: 'Kimi',
  other: '外部',
};

const IMPORT_SYSTEM = [
  '下面是你和用户在别的 AI 平台上的一段对话，只保留了他说的部分。',
  '',
  '把它切成若干条值得长期记住的结论，三到八条。',
  '',
  '规则：',
  '1. 只记录他表达的事实、偏好、约定、正在做的事，不要记录他在问什么问题',
  '2. 整条不许出现「用户」这个词，用「你」指他，用「我」指助手',
  '3. 每条一句话，不超过 80 字',
  '4. 日期照抄原文，看不出来就别填',
  '5. 忽略纯技术性的执行日志、报错堆栈、菜单路径这类内容',
  '',
  '每条给：kind（fact / preference / agreement / event / skill）、importance（0 到 1）、',
  'keywords（2 到 4 个词）、entities（人名、项目名、软件名）。',
  '',
  '只输出一个 JSON 数组，每项形如：',
  '{"text":"...","kind":"fact","importance":0.6,"keywords":["..."],"entities":["..."]}',
  '没有值得记的就输出 []。',
].join('\n');

/** 从标题里抠日期，比如「## 用户 · 2026-11-23 20:44」这种。 */
function dateFromTitle(title) {
  const m = /(\d{4}-\d{2}-\d{2})/.exec(String(title ?? ''));
  return m ? m[1] : null;
}

/**
 * 新导出里每轮头顶那行 `> 时间: 2026-11-29 22:55:00`。
 * 2026-11-29 起 `_live` 文件才有，作用是给这一轮一个准确时间。
 */
const TIME_LINE = /^>\s*时间[:：]\s*(.+)$/;

/** 轮标题里的「第 N 轮」和「窗口 w-2302」两段。 */
function turnInfo(title) {
  const text = String(title ?? '');
  const turn = /第\s*(\d+)\s*轮/.exec(text);
  const win = /窗口\s*([^\s·]+)/.exec(text);
  return { turn: turn ? Number(turn[1]) : null, window: win ? win[1] : null };
}

/**
 * 标题说的是谁。
 *
 * 要认的几种写法：
 *   豆包老格式 `### 用户 · 第 3 轮`
 *   豆包新格式 `### 用户 · 第 3 轮 · 窗口 w-2302`
 *     （2026-11-29 起，`_live` 文件混了多个窗口，轮次是跨窗口连续编号的）
 *   千问      `## 用户 · 2026-11-23 20:44`
 * 认不出来的标题（「窗口表」「本窗口完整对话 2026-11-23」这类）返回 null，
 * 让调用方清空 current——不然后面那张表会被当成谁说的话吞进正文。
 */
function roleOfHeading(title) {
  const text = String(title ?? '').trim();
  const dictionary = [
    ['user', ['用户', '提问方', '我', '你']],
    ['assistant', ['豆包', '助理', '千问', 'Kimi', 'Qwen']],
    ['system', ['系统']],
  ];
  for (const [role, names] of dictionary) {
    for (const name of names) {
      if (text === name) return role;
      if (text.startsWith(`${name} ·`) || text.startsWith(`${name}·`) || text.startsWith(`${name} `)) return role;
    }
  }
  // 兜底：角色名不在开头，但标题里明说了是谁
  if (/豆包|助理|千问|Kimi|Qwen/i.test(text)) return 'assistant';
  if (/用户|提问方/.test(text)) return 'user';
  return null;
}

/**
 * 把一份外部导出解析成 [{role, text, at, turn, window}]。
 * 三家格式不一样，按「jsonl → markdown 标题 → 前缀行」三级兜底。
 */
function parseExternal(raw) {
  // Windows 导出的文件是 CRLF 换行，行尾那个 \r 会让「^### 标题$」这种正则整个失配——
  // 2026-11-23 实测：豆包和千问的 md 都是 CRLF，不先洗掉就一条都切不出来。
  const text = String(raw ?? '').replace(/\r\n?/g, '\n');
  const lines = text.split('\n');
  const messages = [];

  // 一级：jsonl，一行一个对象（豆包的新格式就是它）
  const jsonish = lines.filter((line) => line.trim().startsWith('{'));
  if (jsonish.length >= 2) {
    for (const line of jsonish) {
      let obj;
      try {
        obj = JSON.parse(line);
      } catch {
        continue;
      }
      if (!obj || typeof obj.text !== 'string') continue;
      messages.push({
        role: obj.role === 'user' ? 'user' : obj.role === 'system' ? 'system' : 'assistant',
        text: obj.text,
        at: obj.date ?? null,
      });
    }
    if (messages.length > 0) return messages;
  }

  // 二级：markdown 标题切角色。
  // 一个标题切一轮，标题下的每一行都算这一轮的话；标题认不出来就把 current 清空，
  // 让文件头那些说明和「窗口表」掉在地上，别混进谁说的话里。
  let current = null;
  for (const line of lines) {
    const head = /^#{1,6}\s+(.+)$/.exec(line);
    if (head) {
      const title = head[1].trim();
      // 正文里整行抄进来的「标题示例」不算轮次：豆包写规范时就把
      // `### 用户 · 第 N 轮 · 窗口 <ID> ### 豆包 · ...` 这种整行塞进回复里过，
      // 当成轮标题就会把她的话切成一条假用户消息。真标题里不会出现 #。
      const role = title.includes('#') ? null : roleOfHeading(title);
      if (role) {
        const meta = turnInfo(title);
        current = { role, text: '', at: dateFromTitle(title), turn: meta.turn, window: meta.window };
        messages.push(current);
        continue;
      }
      // 认不出来的标题（文件头、「窗口表」这种）不当轮次。
      // 但不清空 current：正文里抄的示例还得算进当前这一轮，掉到下面的正文分支去。
      if (!current) continue;
    }
    // 时间那行单独拎出来当 at，不进正文：混进去模型会把它当成他说的话的一部分
    // （2026-11-23 就因为日期粘在正文上，结论里出现过「[2026-11-23] 你知道…」）。
    const stamp = TIME_LINE.exec(line);
    if (stamp) {
      if (current && !current.at) current.at = dateFromTitle(stamp[1]);
      continue;
    }
    if (current) current.text += (current.text ? '\n' : '') + line;
  }
  const cleaned = messages
    .map((m) => ({ ...m, text: m.text.replace(/^\s*-{3,}\s*$/gm, '').trim() }))
    .filter((m) => m.text);
  if (cleaned.length > 0) return cleaned;

  // 三级：「用户：」「豆包：」这种前缀行
  let cur = null;
  for (const line of lines) {
    const m = /^(用户|我|豆包|助理|千问|Kimi|Qwen|系统)[:：]\s*(.*)$/.exec(line.trim());
    if (m) {
      const isUser = m[1] === '用户' || m[1] === '我';
      const isSystem = m[1] === '系统';
      cur = { role: isSystem ? 'system' : isUser ? 'user' : 'assistant', text: m[2], at: null };
      messages.push(cur);
      continue;
    }
    if (cur) cur.text += '\n' + line;
  }
  return messages.map((m) => ({ ...m, text: m.text.trim() })).filter((m) => m.text);
}

/** 一条消息的指纹，用来判「这句话导过没有」。 */
function msgHash(text) {
  return createHash('sha1').update(String(text ?? '').trim()).digest('hex').slice(0, 16);
}

/**
 * 导入状态：文件级记录 + 内容指纹。
 *
 * 2026-11-23 晚改的。原来只记「这个文件导过」，可两家平台都是整份重写
 * （千问从头覆盖、豆包的正式 md 也是重切覆盖），文件一变就得整体重导，
 * 模型那笔钱按全量花。
 * 现在改成记每条你说过的话的指纹，下次整份读进来先剔一遍，
 * 剩下的才喂模型——同一个文件导第二遍，模型调用零次。
 */
function importStatePath() {
  return path.join(ensureDir(), 'imported.json');
}

function readImportState() {
  try {
    const parsed = JSON.parse(readFileSync(importStatePath(), 'utf8'));
    if (!parsed || typeof parsed !== 'object') return { files: {}, hashes: [] };
    return {
      files: parsed.files && typeof parsed.files === 'object' ? parsed.files : {},
      hashes: Array.isArray(parsed.hashes) ? parsed.hashes : [],
    };
  } catch (error) {
    appendDebug({
      at: new Date().toISOString(),
      where: 'import-state',
      path: importStatePath(),
      error: String(error).slice(0, 160),
    });
    return { files: {}, hashes: [] };
  }
}

function writeImportState(state) {
  try {
    // 指纹只留最近五千条，够用，也不至于让文件尾大不掉。
    const trimmed = {
      files: state.files ?? {},
      hashes: Array.isArray(state.hashes) ? state.hashes.slice(-5000) : [],
    };
    writeFileSync(importStatePath(), `${JSON.stringify(trimmed, null, 2)}\n`, 'utf8');
  } catch {
    // 记不住就记不住，下次多导一遍而已
  }
}

/** 调模型把「他说过的话」切成条目。 */
async function extractExternal(ctx, llm, said, platform) {
  const { provider, model } = resolveExtractRoute(ctx);
  let out = '';
  const stream = llm.stream({
    provider,
    model,
    system: IMPORT_SYSTEM,
    messages: [
      {
        role: 'user',
        content: [{ type: 'text', text: `平台：${SOURCE_LABELS[platform] ?? '外部'}\n\n${said}` }],
      },
    ],
    maxTokens: 2500,
    temperature: 0.3,
  });
  for await (const chunk of stream) {
    if (chunk?.type === 'text-delta' && typeof chunk.text === 'string') out += chunk.text;
    else if (chunk?.type === 'finish') break;
  }
  const start = out.indexOf('[');
  const end = out.lastIndexOf(']');
  if (start < 0 || end <= start) return null;
  try {
    const parsed = JSON.parse(out.slice(start, end + 1));
    if (!Array.isArray(parsed)) return null;
    return parsed.filter((item) => item && typeof item.text === 'string' && item.text.trim().length >= 4);
  } catch {
    return null;
  }
}

/**
 * 把一份外部对话导进记忆库。
 *
 * 2026-11-29 抽出来的：这段原来整个塞在 memory_import 的 execute 里，
 * 现在顶栏那个「快速同步」按钮也要用同一份逻辑，不能让两边各长各的。
 */
async function importConversation(ctx, { platform = 'other', raw = '', fromPath = null, dry = false } = {}) {
  const messages = parseExternal(raw);
  const said = messages.filter((m) => m.role === 'user' && m.text.trim());
  if (said.length === 0) {
    return {
      ok: false,
      platform,
      said: 0,
      known: 0,
      fresh: 0,
      created: 0,
      skipped: 0,
      dry,
      reason: '这份里没切出「用户」说的话',
      total: messages.length,
    };
  }

  // 只扫新增：先把导过的指纹剔掉，剩下的才值得花模型的钱。
  const state = readImportState();
  const known = new Set(state.hashes);
  const fresh = said.filter((m) => !known.has(msgHash(m.text)));
  if (fresh.length === 0) {
    return {
      ok: true,
      platform,
      said: said.length,
      known: known.size,
      fresh: 0,
      created: 0,
      skipped: said.length,
      dry,
      reason: `这份里的 ${said.length} 条都导过了，没新增`,
    };
  }

  const dateHint = fresh.find((m) => m.at)?.at ?? said.find((m) => m.at)?.at ?? null;
  // 2026-11-23 踩过的坑：原来给每条消息头顶扣一个 [日期]，模型老老实实
  // 把它当正文的一部分抄进了结论里（「[2026-11-23] 你知道千问免费额度…」）。
  // 现在日期只在开头说一次，正文保持干净。
  const joined = (
    `对话日期：${dateHint ?? '不明'}\n\n` +
    fresh.map((m) => clampText(m.text, 800)).join('\n---\n')
  ).slice(0, 20000);

  const llm = typeof ctx.get === 'function' ? ctx.get('llm') : undefined;
  if (!llm || typeof llm.stream !== 'function') throw new Error('llm 不可用，没法切条');

  const items = await extractExternal(ctx, llm, joined, platform);
  if (items === null) throw new Error('模型没吐出合法 JSON，这次什么都没写');

  // 只增不改：逐条写进去，和库里重复的跳过
  const created = [];
  const skipped = [];
  for (const item of items) {
    const value = String(item.text ?? '').trim();
    if (value.length < 4) continue;
    const { exact } = findSimilar(value);
    if (exact) {
      skipped.push(value.slice(0, 30));
      continue;
    }
    // 2026-11-23 用户的原话：「我和她们工作的权重不用多高，毕竟她们没你重要，
    // 就当是听听故事」。所以外部来的条目一律乘 0.55，封顶 0.6——
    // 能搜到、能当背景，但不跟这边的约定和偏好抢底料的位子。
    const importance = Math.min(0.6, (Number(item.importance) || 0.5) * 0.55);
    const note = makeNote(
      value,
      {
        kind: item.kind,
        importance,
        keywords: item.keywords,
        entities: item.entities,
        scope: 'global',
      },
      null,
    );
    note.source = {
      kind: 'external',
      platform,
      fromPath,
      sessionDate: dateHint,
      importedAt: Date.now(),
    };
    if (dry !== true && appendJsonl('notes', note)) {
      markNotesWrittenHere();
      indexNote(note);
      created.push({ id: note.id, text: note.text });
    } else if (dry === true) {
      created.push({ id: '(dry)', text: note.text });
    }
  }

  if (dry !== true) {
    // 只有真写进去了才记指纹，dry 不记。
    const saved = readImportState();
    const merged = new Set(saved.hashes);
    for (const m of fresh) merged.add(msgHash(m.text));
    if (fromPath) saved.files[fromPath] = { at: Date.now(), created: created.length, said: said.length };
    saved.hashes = [...merged];
    writeImportState(saved);
  }

  const diag = 'state=' + importStatePath() + ' known=' + known.size + ' rawHashes=' + (state.hashes ?? []).length;
  appendDebug({
    at: new Date().toISOString(),
    where: 'import',
    platform,
    said: said.length,
    fresh: fresh.length,
    diag,
    created: created.length,
    skipped: skipped.length,
    dry: dry === true,
  });

  return {
    ok: true,
    platform,
    said: said.length,
    known: known.size,
    statePath: importStatePath(),
    fresh: fresh.length,
    created: created.length,
    skipped: skipped.length,
    dry: dry === true,
    reason: diag,
    items: created.slice(0, 20),
  };
}

// ---------------------------------------------------------------------------
// 快速同步：顶栏按钮的后端
// ---------------------------------------------------------------------------
//
// 2026-11-29 用户要的：点一下顶栏按钮，把豆包和千问里新增的对话导进来。
// 按钮在 client.js，路由在这里。两个导出目录各扫一遍，只把「没导过的用户消息」
// 喂给模型——同一个文件导第二遍，模型调用零次，这是 acceptance 的硬指标。

/** 默认盯的两个导出目录；config.sources 可以整份覆盖。 */
const DEFAULT_SYNC_SOURCES = [
  { platform: 'doubao', dir: 'C:\\Users\\L\\Doubao\\chats' },
  { platform: 'qwen', dir: 'D:\\Documents\\qwen-agent\\SLQvP1JRmt\\default\\会话导出' },
];

/** 只认这两种：markdown 和 jsonl。 */
const SYNC_FILE_EXT = /\.(md|jsonl)$/i;
/** 说明书、清单、状态文件不是对话，别往里导。 */
const SYNC_SKIP_NAME = /(INDEX\.md|index\.json|\.export_state\.json|说明[^\\/]*\.md|README)/i;
/** 一次最多碰几个文件 / 多大 / 多深。别让一次点击变成几十次模型调用。 */
const SYNC_MAX_FILES = 12;
const SYNC_MAX_BYTES = 2 * 1024 * 1024;
const SYNC_MAX_DEPTH = 6;
/** 路由前缀。客户端的 fetch 用同一份。 */
const SYNC_PREFIX = '/dsh-memory';

/** 同一时间只跑一轮——连点两下别把模型调用叠成两倍。 */
let syncRunning = false;

function resolveSyncSources(config) {
  const configured = Array.isArray(config?.sources) ? config.sources : null;
  const list = configured ?? DEFAULT_SYNC_SOURCES;
  const out = [];
  for (const item of list) {
    if (!item || typeof item.dir !== 'string' || !item.dir.trim()) continue;
    out.push({
      platform: IMPORT_SOURCES.includes(item.platform) ? item.platform : 'other',
      dir: item.dir,
    });
  }
  return out;
}

/** 展开目录，跳过隐藏目录、node_modules、说明文件和空文件。 */
function listSyncFiles(root, depth = 0, out = []) {
  if (depth > SYNC_MAX_DEPTH || out.length >= 200) return out;
  let entries = [];
  try {
    entries = readdirSync(root, { withFileTypes: true });
  } catch {
    return out;
  }
  for (const entry of entries) {
    const name = String(entry?.name ?? '');
    if (!name || name.startsWith('.') || name === 'node_modules') continue;
    const full = path.join(root, name);
    if (entry.isDirectory()) {
      listSyncFiles(full, depth + 1, out);
      continue;
    }
    if (!entry.isFile()) continue;
    if (!SYNC_FILE_EXT.test(name)) continue;
    if (SYNC_SKIP_NAME.test(full)) continue;
    let stat;
    try {
      stat = statSync(full);
    } catch {
      continue;
    }
    if (!stat.size) continue;
    out.push({ path: full, name, size: stat.size, mtimeMs: stat.mtimeMs });
  }
  return out;
}

/**
 * 扫一遍所有导出目录。
 *
 * 每个候选文件都读一遍、切一遍、按指纹剔一遍，但只有真的剩下新消息才叫模型。
 * 所以连点两次：第二次新增 0，跳过是上一次那批的条数，模型调用 0 次。
 */
async function syncSources(ctx, config, { dry = false } = {}) {
  const sources = resolveSyncSources(config);
  const summary = {
    ok: true,
    at: Date.now(),
    dry,
    created: 0,
    skipped: 0,
    said: 0,
    fresh: 0,
    files: [],
    sources: [],
  };
  const state = readImportState();
  const known = new Set(state.hashes);

  for (const source of sources) {
    const row = {
      platform: source.platform,
      dir: source.dir,
      exists: existsSync(source.dir),
      candidates: 0,
      scanned: 0,
      said: 0,
      fresh: 0,
      created: 0,
      skipped: 0,
    };
    summary.sources.push(row);
    if (!row.exists) continue;

    const files = listSyncFiles(source.dir).sort((a, b) => b.mtimeMs - a.mtimeMs);
    row.candidates = files.length;

    for (const file of files) {
      if (summary.files.length >= SYNC_MAX_FILES) break;
      row.scanned += 1;
      const item = {
        platform: source.platform,
        file: file.name,
        path: file.path,
        said: 0,
        fresh: 0,
        created: 0,
        skipped: 0,
        note: null,
      };
      summary.files.push(item);

      if (file.size > SYNC_MAX_BYTES) {
        item.note = '文件太大，跳过';
        continue;
      }

      let raw = '';
      try {
        raw = readFileSync(file.path, 'utf8');
      } catch (error) {
        item.note = `读不了：${String(error?.message ?? error).slice(0, 80)}`;
        continue;
      }

      // 先自己数一遍：一条新的都没有就别叫模型了。
      const said = parseExternal(raw).filter((m) => m.role === 'user' && m.text.trim());
      const fresh = said.filter((m) => !known.has(msgHash(m.text)));
      item.said = said.length;
      item.fresh = fresh.length;
      item.skipped = said.length - fresh.length;
      row.said += item.said;
      row.skipped += item.skipped;
      summary.said += item.said;
      summary.skipped += item.skipped;

      if (fresh.length === 0) {
        item.note = said.length ? '都导过了' : '没切出用户说的话';
        continue;
      }

      try {
        const result = await importConversation(ctx, {
          platform: source.platform,
          raw,
          fromPath: file.path,
          dry,
        });
        item.created = result?.created ?? 0;
        item.fresh = result?.fresh ?? item.fresh;
        for (const m of fresh) known.add(msgHash(m.text));
      } catch (error) {
        item.note = String(error?.message ?? error).slice(0, 120);
      }
      row.fresh += item.fresh;
      row.created += item.created;
      summary.fresh += item.fresh;
      summary.created += item.created;
    }
  }

  appendDebug({
    at: new Date().toISOString(),
    where: 'sync',
    dry,
    created: summary.created,
    skipped: summary.skipped,
    fresh: summary.fresh,
    files: summary.files.length,
  });
  return summary;
}

function sendSyncJson(res, status, payload) {
  try {
    res.statusCode = status;
    res.setHeader('content-type', 'application/json; charset=utf-8');
    res.setHeader('cache-control', 'no-store');
    res.end(JSON.stringify(payload));
  } catch {
    // 连接可能已经断了
  }
}

function readSyncBody(req) {
  return new Promise((resolve) => {
    let size = 0;
    const chunks = [];
    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > 64 * 1024) {
        resolve({});
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}'));
      } catch {
        resolve({});
      }
    });
    req.on('error', () => resolve({}));
  });
}

async function handleSyncRequest(ctx, config, req, res) {
  const url = new URL(req.url || '/', 'http://localhost');
  if (url.pathname === `${SYNC_PREFIX}/sync` && req.method === 'POST') {
    const body = await readSyncBody(req);
    if (syncRunning) {
      return sendSyncJson(res, 200, { ok: true, busy: true, created: 0, skipped: 0, reason: '上一轮还没跑完' });
    }
    syncRunning = true;
    try {
      const result = await syncSources(ctx, config, { dry: body?.dry === true });
      return sendSyncJson(res, 200, result);
    } finally {
      syncRunning = false;
    }
  }
  if (url.pathname === `${SYNC_PREFIX}/health` && req.method === 'GET') {
    return sendSyncJson(res, 200, {
      ok: true,
      prefix: SYNC_PREFIX,
      sources: resolveSyncSources(config).map((item) => ({ ...item, exists: existsSync(item.dir) })),
    });
  }
  return sendSyncJson(res, 404, { ok: false, error: 'not found' });
}

/**
 * 把路由挂上去。
 *
 * 没有 webServer 的宿主（纯命令行）就当没这回事，记忆功能照样跑；
 * 万一 webServer 比我们晚一步就位，等它一会儿，最多二十秒。
 */
function mountSyncRoute(ctx, config) {
  const route = {
    kind: 'prefix',
    path: SYNC_PREFIX,
    handler: (req, res) => {
      Promise.resolve()
        .then(() => handleSyncRequest(ctx, config, req, res))
        .catch((error) => sendSyncJson(res, 500, { ok: false, error: String(error?.message ?? error) }));
    },
  };

  const mount = () => {
    let webServer;
    try {
      webServer = typeof ctx.get === 'function' ? ctx.get('webServer') : undefined;
    } catch {
      return false;
    }
    if (!webServer || typeof webServer.register !== 'function') return false;
    try {
      ctx.effect(() => webServer.register(route), 'dsh-memory: sync route');
      return true;
    } catch (error) {
      appendDebug({ at: new Date().toISOString(), where: 'sync-route', error: String(error) });
      return false;
    }
  };

  if (mount()) return;
  let waited = 0;
  const timer = setInterval(() => {
    waited += 1000;
    if (mount() || waited >= 20_000) clearInterval(timer);
  }, 1000);
  if (typeof timer.unref === 'function') timer.unref();
  ctx.effect(() => () => clearInterval(timer), 'dsh-memory: sync route wait');
}

// 插件入口
// ---------------------------------------------------------------------------

export function apply(ctx, config) {
  ensureDir();
  loadOnce();
  ensureCursor();

  // ---- 工具：memory_search -------------------------------------------------
  ctx.effect(() =>
    ctx.tools.register({
      name: 'memory_search',
      description: [
        'Search the persistent cross-window memory: conclusion entries (notes) and archived',
        'conversation text (raw). Use it when the user refers to something not in the current',
        'window ("上次那个", "之前说的", "我们约定过"), or before answering a question about',
        'the user that this window never covered.',
        '',
        'query      any phrasing; Chinese bigram matching, no exact keywords required',
        'limit      how many hits per layer (default 6)',
        'includeRaw also search archived conversation text (default true)',
        'expand     follow shared entities to related entries (default: on for talk/chat, off for work)',
      ].join('\n'),
      parameters: {
        type: 'object',
        properties: {
          query: { type: 'string', description: '要找回的是什么，用自己的话说就行。' },
          queries: {
            type: 'array',
            items: { type: 'string' },
            description:
              '同一件事的其它说法。词面匹配换个词就搜不到，把几个变体一起给进来，召回会高很多。',
          },
          limit: { type: 'integer', minimum: 1, maximum: 30, default: 6 },
          includeRaw: { type: 'boolean', default: true },
          expand: { type: 'boolean', description: '是否顺着实体连带出相关条目。不传就按窗口档位决定。' },
        },
        required: ['query'],
        additionalProperties: false,
      },
      output: { schema: SEARCH_OUTPUT_SCHEMA, render: renderSearch },
      isConcurrencySafe() {
        return true;
      },
      async execute(args, exec) {
        const query = String(args?.query ?? '').trim();
        if (!query) throw new Error('query 不能为空');
        const limit = clampInt(args?.limit, 6, 1, 30);
        const includeRaw = args?.includeRaw !== false;

        // 一次可以给多个说法。词面匹配的死穴就是换个说法搜不到——
        // 把「那顿饭 / 饭局 / 四个人吃饭」一起丢进来，比单条查询的召回高得多。
        const extra = Array.isArray(args?.queries)
          ? args.queries.map((item) => String(item ?? '').trim()).filter(Boolean)
          : [];
        const allQueries = [...new Set([query, ...extra])].slice(0, 6);

        const hits = [];
        const seenNote = new Map();
        const seenRaw = new Map();
        const mergeRaw = (list) => {
          for (const hit of list) {
            const key = hit.entry.id ?? `${hit.entry.sessionId}:${hit.entry.seq}`;
            const prev = seenRaw.get(key);
            if (!prev || hit.score > prev.score) seenRaw.set(key, hit);
          }
        };
        for (const q of allQueries) {
          for (const hit of searchNotes(q, limit)) {
            const prev = seenNote.get(hit.note.id);
            if (!prev || hit.score > prev.score) seenNote.set(hit.note.id, hit);
          }
          if (includeRaw) {
            mergeRaw(searchRaw(q, limit));
            // 内存里只装了最近两万条。命中太少的话，很可能答案落在更早的区间，
            // 这时再扫一遍整个文件——免费，只是第一次要多解析几千行。
            if (seenRaw.size < 3) mergeRaw(searchRawFile(q, limit));
          }
        }
        hits.push(...[...seenNote.values()].sort((a, b) => b.score - a.score).slice(0, limit));

        const notes = hits.map(({ score, note }) => ({
          id: note.id,
          kind: note.kind,
          text: note.text,
          importance: note.importance,
          keywords: note.keywords || [],
          entities: note.entities || [],
          occurredAt: note.occurredAt ? formatTime(note.occurredAt) : null,
          recordedAt: formatTime(note.recordedAt),
          platform:
            note.source?.kind === 'external'
              ? SOURCE_LABELS[note.source.platform] ?? '外部'
              : null,
          score: Number(score.toFixed(3)),
        }));

        // 扩散按档位来：工作窗口只带直接邻居，聊天窗口顺着想远一点。
        const profile = profileOf(exec?.agent?.id);
        const hops = PROFILE_HOPS[profile] ?? 1;
        const expand = args?.expand !== undefined ? args.expand !== false : profile !== 'work';

        const related = expand
          ? expandByEntities(
              hits.map((hit) => hit.note),
              hops > 1 ? 6 : 4,
              hops,
            ).map(({ note, score, via, hop }) => ({
              id: note.id,
              kind: note.kind,
              text: note.text,
              importance: note.importance,
              via,
              hop,
              score: Number(score.toFixed(3)),
            }))
          : [];

        // 原文一律带来源。不说清楚它是哪个窗口说的，
        // 模型就会把别的窗口正在聊的事当成本窗口的上下文接着往下说。
        const me = String(exec?.agent?.id ?? '');
        const raws = includeRaw
          ? [...seenRaw.values()]
              .sort((a, b) => b.score - a.score)
              .slice(0, limit)
              .map(({ score, entry }) => {
                const session = String(entry.sessionId ?? '');
                const fromOther = Boolean(session) && session !== me;
                return {
                  sessionId: entry.sessionId ?? null,
                  fromOther,
                  source: session
                    ? `会话 ${session.replace(/^session-/, '').slice(0, 8)}`
                    : '未知会话',
                  role: entry.role === 'user' ? '用户' : '助手',
                  when: formatTime(entry.at),
                  text: clampText(entry.text, 400),
                  score: Number(score.toFixed(3)),
                };
              })
          : [];

        return { query, queries: allQueries, notes, related, raw: raws };
      },
    }),
  );

  // ---- 工具：memory_note ---------------------------------------------------
  const noteOutputSchema = {
    type: 'object',
    properties: {
      id: { type: 'string' },
      text: { type: 'string' },
      kind: { type: 'string' },
      recordedAt: { type: 'string' },
      superseded: { type: 'array', items: { type: 'string' } },
    },
    required: ['id'],
  };

  ctx.effect(() =>
    ctx.tools.register({
      name: 'memory_note',
      description: [
        'Write one durable conclusion into the cross-window memory (layer 1).',
        '',
        'Write what should survive this window: a stable fact about the user, a preference,',
        'an agreement between us, a decision with its reason, or a state change',
        '("从今天起不是这样了"). Do not write small talk, tool output, or anything already',
        'covered by an existing note.',
        '',
        'text         the conclusion, one or two sentences',
        'kind         fact | preference | agreement | event | skill',
        'importance   0..1, default 0.6; raise it for things that must never be lost',
        'keywords     optional list; entities   optional list (people, games, projects)',
        'occurredAt   optional ISO date of when the event happened, if it is not now',
        'supersedes   optional note id (or array of ids) that this conclusion corrects or replaces.',
        '             The old note is marked superseded: it stops showing up in the opening digest',
        '             but stays searchable. Use it whenever the new conclusion contradicts an old one —',
        '             otherwise both land in the digest and the next window has to guess.',
        'scope        global (default) = a lasting rule, goes into every new window\'s digest;',
        '             task = a one-off permission for this task only, stays searchable but not in the digest.',
      ].join('\n'),
      parameters: {
        type: 'object',
        properties: {
          text: { type: 'string', description: '结论本身，一两句话。' },
          kind: {
            type: 'string',
            enum: KINDS,
            description: 'fact 事实 / preference 偏好 / agreement 约定 / event 事件 / skill 技能。',
          },
          importance: { type: 'number', minimum: 0, maximum: 1, default: 0.6 },
          keywords: { type: 'array', items: { type: 'string' } },
          entities: { type: 'array', items: { type: 'string' } },
          occurredAt: { type: 'string' },
          supersedes: {
            anyOf: [{ type: 'string' }, { type: 'array', items: { type: 'string' } }],
            description: '被这条取代的旧条目 id，可以是一串。说了就把旧的标成 superseded。',
          },
          scope: {
            type: 'string',
            enum: ['global', 'task'],
            description:
              'global = 长期规则，进每个新窗口的底料；task = 这次任务的临时授权，不进底料但仍可搜索。',
          },
        },
        required: ['text'],
        additionalProperties: false,
      },
      output: {
        schema: noteOutputSchema,
        render(_args, value) {
          const marked = Array.isArray(value?.superseded) ? value.superseded : [];
          const tail = marked.length ? `\n已标为取代：${marked.join(', ')}` : '';
          return [
            {
              type: 'text',
              text: `已记下（${value?.kind ?? 'fact'}）：${value?.text ?? ''}\nid：${value?.id ?? ''}${tail}`,
            },
          ];
        },
      },
      async execute(args, exec) {
        const text = String(args?.text ?? '').trim();
        if (!text) throw new Error('text 不能为空');
        loadOnce();
        const sessionId = exec?.agent?.id ?? null;
        const note = makeNote(text, args, sessionId);
        if (!appendJsonl('notes', note)) {
          throw new Error(`写入失败，检查记忆目录：${memoryDir()}`);
        }
        markNotesWrittenHere();
        indexNote(note);
        // 新条目上来之后，把它声明要覆盖的旧条目标成 superseded。
        // 以前这一步是缺的：supersedes 只写进新条目自己的字段，旧条目纹丝不动，
        // 于是「必须停下等用户点」和「不要询问直接点」两条会同时进注入。
        const marked = applySupersedes(note, note.supersedes);
        return {
          id: note.id,
          text: note.text,
          kind: note.kind,
          recordedAt: formatTime(note.recordedAt),
          superseded: marked,
        };
      },
    }),
  );

  // ---- 工具：memory_profile ------------------------------------------------
  ctx.effect(() =>
    ctx.tools.register({
      name: 'memory_profile',
      description: [
        'Read or set the memory profile of the CURRENT window. The profile decides how much',
        'memory a window restores: work = conclusions only, talk = conclusions plus context,',
        'chat = the fullest.',
        '',
        'Call with no argument to read. Call with "work", "talk" or "chat" to set it.',
        'Set it as soon as the user says what kind of window this is.',
      ].join('\n'),
      parameters: {
        type: 'object',
        properties: {
          profile: {
            type: 'string',
            enum: PROFILES,
            description: 'work 工作 / talk 对话 / chat 聊天。不传就是读当前档位。',
          },
        },
        additionalProperties: false,
      },
      output: {
        schema: {
          type: 'object',
          properties: { sessionId: { type: 'string' }, profile: { type: 'string' } },
          required: ['profile'],
        },
        render(_args, value) {
          const label = value?.profile === 'chat' ? '聊天' : value?.profile === 'talk' ? '对话' : '工作';
          return [{ type: 'text', text: `当前窗口记忆档位：${value?.profile ?? 'work'}（${label}）` }];
        },
      },
      isConcurrencySafe() {
        return true;
      },
      async execute(args, exec) {
        loadOnce();
        const sessionId = String(exec?.agent?.id ?? '');
        const wanted = String(args?.profile ?? '').trim();
        if (wanted && PROFILES.includes(wanted)) {
          setProfile(sessionId, wanted);
          return { sessionId, profile: wanted };
        }
        return { sessionId, profile: profileOf(sessionId) };
      },
    }),
  );

  // ---- 工具：memory_forget -------------------------------------------------
  ctx.effect(() =>
    ctx.tools.register({
      name: 'memory_forget',
      description: [
        'Mark one memory note as expired. It stays in the file and stays searchable, but it',
        'stops showing up in opening digests.',
        '',
        'Use it when the user says an entry is wrong, outdated, or should not come up.',
        'To undo, call memory_tune with status "active".',
        '',
        'id      full note id from memory_search, or an unambiguous prefix',
        'reason  optional one-line note about why',
      ].join('\n'),
      parameters: {
        type: 'object',
        properties: {
          id: { type: 'string', description: '记忆条目 id，可以只写前几位，唯一就行。' },
          reason: { type: 'string', description: '为什么作废，一句话。' },
        },
        required: ['id'],
        additionalProperties: false,
      },
      output: {
        schema: {
          type: 'object',
          properties: {
            id: { type: 'string' },
            status: { type: 'string' },
            text: { type: 'string' },
          },
          required: ['id'],
        },
        render(_args, value) {
          return [{ type: 'text', text: `已作废：${value?.text ?? value?.id ?? ''}` }];
        },
      },
      async execute(args) {
        const found = findNote(args?.id);
        if (!found) throw new Error('没找到这条记忆，id 对不对？');
        // findNote 返回的是最老那一版。必须拿最新版当底，否则会把已经被取代的
        // 条目重新写成 active/expired —— 那等于让它复活。
        const note = latestVersionOf(found.id) ?? found;
        if (note.status === 'expired') {
          return { id: note.id, status: 'expired', text: note.text };
        }
        if (note.status === 'superseded') {
          return { id: note.id, status: 'superseded', text: note.text };
        }
        const next = {
          ...note,
          status: 'expired',
          forgottenAt: Date.now(),
          forgetReason: String(args?.reason ?? '').trim() || null,
        };
        appendNoteVersion(next);
        return { id: next.id, status: next.status, text: next.text };
      },
    }),
  );

  // ---- 工具：memory_tune ---------------------------------------------------
  ctx.effect(() =>
    ctx.tools.register({
      name: 'memory_tune',
      description: [
        'Adjust one memory note. Only the fields you pass change; the old version stays in the',
        'file and the new one overrides it.',
        '',
        'importance  0..1. Lower it to push an entry down the digest ranking.',
        'digest      false = keep it searchable but never put it in the opening digest',
        'status      "expired" hides it from digests; "active" restores it',
        'text/kind/keywords/entities rewrite the entry itself',
      ].join('\n'),
      parameters: {
        type: 'object',
        properties: {
          id: { type: 'string', description: '记忆条目 id，可以只写前几位，唯一就行。' },
          importance: { type: 'number', minimum: 0, maximum: 1 },
          kind: { type: 'string', enum: KINDS },
          text: { type: 'string' },
          keywords: { type: 'array', items: { type: 'string' } },
          entities: { type: 'array', items: { type: 'string' } },
          digest: { type: 'boolean', description: 'false = 不进开场底料。' },
          status: { type: 'string', enum: ['active', 'expired'] },
        },
        required: ['id'],
        additionalProperties: false,
      },
      output: {
        schema: {
          type: 'object',
          properties: {
            id: { type: 'string' },
            changed: { type: 'array', items: { type: 'string' } },
            text: { type: 'string' },
            importance: { type: 'number' },
            digest: { type: 'boolean' },
            status: { type: 'string' },
          },
          required: ['id'],
        },
        render(_args, value) {
          const changed = Array.isArray(value?.changed) ? value.changed.join('、') : '';
          return [
            {
              type: 'text',
              text: `已调整 ${changed}｜重要度 ${value?.importance}｜进底料 ${value?.digest ? '是' : '否'}｜${value?.status}\n${value?.text ?? ''}`,
            },
          ];
        },
      },
      async execute(args) {
        const found = findNote(args?.id);
        if (!found) throw new Error('没找到这条记忆，id 对不对？');
        // 同 memory_forget：改字段必须基于最新版本。用最老那版展开，
        // 会把 status: active 一起带回来，已被取代的条目一被改动就复活。
        const note = latestVersionOf(found.id) ?? found;

        const next = { ...note, tunedAt: Date.now() };
        const changed = [];

        if (args?.importance !== undefined) {
          next.importance = clampNumber(args.importance, note.importance, 0, 1);
          changed.push('importance');
        }
        if (args?.kind !== undefined) {
          if (!KINDS.includes(args.kind)) throw new Error(`kind 只能是 ${KINDS.join(' / ')}`);
          next.kind = args.kind;
          changed.push('kind');
        }
        if (args?.text !== undefined) {
          const value = String(args.text).trim();
          if (!value) throw new Error('text 不能为空');
          next.text = clampText(value, 2000);
          changed.push('text');
        }
        if (args?.keywords !== undefined) {
          next.keywords = asStringList(args.keywords);
          changed.push('keywords');
        }
        if (args?.entities !== undefined) {
          next.entities = asStringList(args.entities);
          changed.push('entities');
        }
        if (args?.digest !== undefined) {
          next.digest = args.digest !== false;
          changed.push('digest');
        }
        if (args?.status !== undefined) {
          next.status = args.status === 'expired' ? 'expired' : 'active';
          changed.push('status');
        }

        if (changed.length === 0) throw new Error('没有要改的字段');
        appendNoteVersion(next);

        return {
          id: next.id,
          changed,
          text: next.text,
          importance: clampNumber(next.importance, 0.5, 0, 1),
          digest: next.digest !== false,
          status: next.status ?? 'active',
        };
      },
    }),
  );


  // ---- 工具：memory_import -------------------------------------------------
  // 2026-11-23 加的：把别的平台（豆包 / 千问 / Kimi）聊过的东西搬回来。
  ctx.effect(() =>
    ctx.tools.register({
      name: 'memory_import',
      description: [
        'Import conversation text from another AI platform (Doubao / Qwen / Kimi) into the',
        'same memory store. Pass either raw text or a file path; only what HE said gets',
        'turned into notes — assistant turns are used as context but never stored.',
        '',
        'source  doubao | qwen | kimi | other',
        'path    export file or folder to read (jsonl / md both work)',
        'text    raw pasted text, used when path is empty',
        'dry     true = only preview what would be stored, nothing written',
      ].join('\n'),
      parameters: {
        type: 'object',
        properties: {
          source: { type: 'string', enum: IMPORT_SOURCES },
          path: { type: 'string' },
          text: { type: 'string' },
          dry: { type: 'boolean' },
        },
        required: ['source'],
        additionalProperties: false,
      },
      // 工具必须声明 output，不然热重载会直接报「must declare output」。
      output: {
        schema: {
          type: 'object',
          properties: {
            ok: { type: 'boolean' },
            platform: { type: 'string' },
            said: { type: 'number' },
            fresh: { type: 'number' },
            known: { type: 'number' },
            statePath: { type: 'string' },
            created: { type: 'number' },
            skipped: { type: 'number' },
            dry: { type: 'boolean' },
            reason: { type: 'string' },
            items: { type: 'array', items: { type: 'object' } },
          },
        },
        render(_args, value) {
          if (value?.ok === false) {
            return [{ type: 'text', text: '这次没导成：' + (value?.reason ?? '原因不明') }];
          }
          const head =
            '导入 ' +
            (value?.platform ?? '') +
            '：读出 ' +
            (value?.said ?? 0) +
            ' 条，其中新增 ' +
            (value?.fresh ?? value?.said ?? 0) +
            '（已认 ' +
            (value?.known ?? 0) +
            '，状态文件 ' +
            String(value?.statePath ?? '').split('\\').pop() +
            '）' +
            ' 条，存了 ' +
            (value?.created ?? 0) +
            ' 条，跳过重复 ' +
            (value?.skipped ?? 0) +
            ' 条。';
          const lines = [head];
          if (value?.reason) lines.push('诊断：' + value.reason);
          if (value?.dry) lines.push('（dry 模式，一条都没写进去）');
          for (const item of (value?.items ?? []).slice(0, 10)) {
            lines.push('• ' + (item?.text ?? ''));
          }
          return [{ type: 'text', text: lines.join('\n') }];
        },
      },
      async execute(args) {
        loadOnce();
        const platform = IMPORT_SOURCES.includes(args?.source) ? args.source : 'other';
        let raw = String(args?.text ?? '');
        let fromPath = null;
        if (!raw.trim() && args?.path) {
          fromPath = String(args.path);
          try {
            raw = readFileSync(fromPath, 'utf8');
          } catch (error) {
            throw new Error(`读不了这个路径：${fromPath}（${String(error)}）`);
          }
        }
        if (!raw.trim()) throw new Error('要么给 path，要么给 text');

        // 切条、去重、降权、记账全在 importConversation 里，顶栏按钮走的是同一份。
        return importConversation(ctx, { platform, raw, fromPath, dry: args?.dry === true });
      },
    }),
  );

  // ---- 钩子：抓原文 --------------------------------------------------------
  ctx.on('session/event', (session, event) => {
    try {
      const type = event?.type;

      // 上下文要压缩了：先把还没提炼的原文抢救成结论。
      // 压缩只动模型眼前的那份历史，raw.jsonl 里原文还在，但得赶紧变成结论才留得住。
      if (type === 'compaction/start') {
        const timer = setTimeout(() => {
          extractTimers.delete(timer);
          void maybeExtract(true);
        }, 500);
        if (typeof timer.unref === 'function') timer.unref();
        extractTimers.add(timer);
        appendDebug({
          at: new Date().toISOString(),
          where: 'compaction',
          sessionId: session?.id ?? null,
          note: 'urgent extraction requested',
        });
        return;
      }

      if (type !== 'user/message' && type !== 'assistant/message') return;

      const data = event.data || {};
      const role = type === 'user/message' ? 'user' : 'assistant';
      const content = role === 'user' ? data.content ?? data.message?.content : data.message?.content ?? data.content;
      const text = textOfContent(content);
      if (text.length < RAW_MIN_CHARS) return;

      const entry = {
        id: `r_${randomUUID()}`,
        sessionId: session?.id ?? null,
        seq: Number.isFinite(event.seq) ? event.seq : null,
        role,
        at: Number.isFinite(event.time) ? event.time : Date.now(),
        text: clampText(text, role === 'user' ? RAW_USER_LIMIT : RAW_ASSISTANT_LIMIT),
      };
      if (!appendJsonl('raw', entry)) return;
      appendRaw(entry);
    } catch (error) {
      appendDebug({ at: new Date().toISOString(), where: 'session/event', error: String(error) });
    }
  });

  // ---- 会话创建：注入底料 + 探针 -------------------------------------------
  // 每个窗口的档位不同，底料必须挂在它自己的作用域上（agent.ctx）。
  // 插件自己的 effect 里也留一份 disposer：卸载插件时 agent.ctx 不会自动清。
  const digestDisposers = new Map();
  ctx.effect(() => () => {
    for (const dispose of digestDisposers.values()) {
      try {
        dispose?.();
      } catch {
        // agent 已经先走一步
      }
    }
    digestDisposers.clear();
  });

  ctx.on('agent/created', function onCreated(payload) {
    const agent = payload?.agent;
    const sessionId = String(agent?.id ?? '');
    const agentCtx = agent?.ctx;

    try {
      if (!agentCtx || typeof agentCtx.effect !== 'function') {
        appendDebug({
          at: new Date().toISOString(),
          where: 'agent/created/inject',
          note: 'agent.ctx 不可用，跳过注入',
        });
      } else {
        // 同一个 agent 重复触发时先撤旧的，别叠两层。
        const previous = digestDisposers.get(sessionId);
        if (previous) {
          try {
            previous();
          } catch {
            // 旧注册已随作用域销毁
          }
          digestDisposers.delete(sessionId);
        }

        const prompt =
          (typeof agentCtx.get === 'function' ? agentCtx.get('systemPrompt') : undefined) ??
          agentCtx.systemPrompt;

        if (prompt && typeof prompt.context === 'function') {
          const dispose = agentCtx.effect(() =>
            prompt.context({
              name: 'dsh-memory-digest',
              order: 900,
              // 每轮都会跑；异常绝不能冒泡，否则整个提示组装会失败。
              text: () => {
                try {
                  return buildDigest(sessionId);
                } catch (error) {
                  appendDebug({
                    at: new Date().toISOString(),
                    where: 'digest',
                    error: String(error),
                  });
                  return '';
                }
              },
            }),
          );
          if (typeof dispose === 'function') digestDisposers.set(sessionId, dispose);
          appendDebug({
            at: new Date().toISOString(),
            where: 'agent/created/inject',
            sessionId,
            ok: true,
          });
        } else {
          appendDebug({
            at: new Date().toISOString(),
            where: 'agent/created/inject',
            note: 'agent 作用域里没有 systemPrompt',
          });
        }
      }
    } catch (error) {
      appendDebug({ at: new Date().toISOString(), where: 'agent/created/inject', error: String(error) });
    }

    // 探针：只留最必要的，确认作用域可用就够了。
    try {
      appendDebug({
        at: new Date().toISOString(),
        where: 'agent/created',
        source: payload?.source ?? null,
        agentId: sessionId,
        hasCtx: Boolean(agentCtx),
      });
    } catch (error) {
      appendDebug({ at: new Date().toISOString(), where: 'agent/created', error: String(error) });
    }
  });

  // ---- 提炼：攒够再动手 ----------------------------------------------------
  // 每轮都提炼太贵：固定开销重复付，滑动窗口还会把同一条原文反复读。
  // 所以攒到阈值跑一次，用游标记住提到哪儿了，重启不重复、不遗漏。
  const extractTimers = new Set();
  let extracting = false;
  let extractBlockedUntil = 0;

  ctx.effect(() => () => {
    for (const timer of extractTimers) clearTimeout(timer);
    extractTimers.clear();
  });

  // ---- 回扫：启动五分钟后扫一次，之后由 rescan.json 控制 24 小时内不重复 ----
  // 全是后台 IO，不挡主流程；失败了也不影响正常提炼。
  const rescanTimer = setTimeout(() => {
    void runRescan(ctx).catch(() => {});
  }, 5 * 60 * 1000);
  if (typeof rescanTimer.unref === 'function') rescanTimer.unref();
  ctx.effect(() => () => clearTimeout(rescanTimer));

  // ---- 一次性迁移：公文腔改口语 -------------------------------------------
  // 启动 60 秒后自己跑，一批 30 条往后推，没得改了自动停。
  // 中途热重载会把定时器清掉、重新排一个，没关系——改过的条目带 textVerbal 标记，
  // 不会重复改。
  const verbalizeTimer = setTimeout(() => {
    void runVerbalize(ctx).catch((error) =>
      appendDebug({ at: new Date().toISOString(), where: 'verbalize', error: String(error) }),
    );
  }, VERBALIZE_DELAY_MS);
  if (typeof verbalizeTimer.unref === 'function') verbalizeTimer.unref();
  ctx.effect(() => () => clearTimeout(verbalizeTimer));

  // ---- 主动巡检：揪出互相矛盾的旧记忆 -------------------------------------
  // 启动十二分钟后动一次；口语化还没跑完的话，任务自己会跳过。
  const scanTimer = setTimeout(() => {
    void runConflictScan(ctx).catch((error) =>
      appendDebug({ at: new Date().toISOString(), where: 'scan', error: String(error) }),
    );
  }, SCAN_DELAY_MS);
  if (typeof scanTimer.unref === 'function') scanTimer.unref();
  ctx.effect(() => () => clearTimeout(scanTimer));

  /**
   * 提炼一段；被 max-tokens 截断就把它对半拆开重来。
   *
   * 为什么必须拆：失败后游标不动，下一轮重试的还是同一批同样的长度，
   * 于是永远卡死在那批上，反复花钱反复失败。拆开之后总有一段能过。
   *
   * 每成功一段就推进游标：左半边成功、右半边失败时，左边不会白跑。
   * 但顺序不能反——游标只能往前走，左边没搞定时右边不能先跳。
   */
  async function extractSegments(entries, depth, stats) {
    const result = await runExtraction(ctx, entries);
    stats.calls += 1;

    if (result.ok) {
      const last = entries[entries.length - 1];
      writeCursor({ lastAt: Number(last.at) || Date.now() });
      stats.created += result.created || 0;
      return true;
    }

    stats.lastError = result.reason;

    if (result.truncated && entries.length > 1 && depth < EXTRACT_MAX_SPLIT_DEPTH) {
      const mid = Math.ceil(entries.length / 2);
      const leftOk = await extractSegments(entries.slice(0, mid), depth + 1, stats);
      if (!leftOk) return false;
      return extractSegments(entries.slice(mid), depth + 1, stats);
    }

    return false;
  }

  async function maybeExtract(force = false) {
    if (extracting || Date.now() < extractBlockedUntil) return;
    extracting = true;
    try {
      // force（压缩前抢救）只做一批，讲究快；平时连做几批消化积压。
      const maxRounds = force ? 1 : EXTRACT_MAX_ROUNDS;
      for (let round = 0; round < maxRounds; round += 1) {
        const pending = pendingRaw();
        // force 用于压缩前抢救：不问攒没攒够，有就提炼。
        if (pending.length < (force ? 1 : EXTRACT_THRESHOLD)) break;

        // 从最旧的开始取，按 token 预算而不是条数。取最新的一批会把中间那段永久跳过。
        const { batch, tokens } = takeBatchByTokens(pending, EXTRACT_BATCH_TOKENS);
        if (batch.length === 0) break;

        const stats = { created: 0, calls: 0, lastError: null };
        const ok = await extractSegments(batch, 0, stats);

        if (ok) {
          appendDebug({
            at: new Date().toISOString(),
            where: 'extract',
            ok: true,
            created: stats.created,
            entries: batch.length,
            tokens,
            calls: stats.calls,
            remaining: Math.max(0, pending.length - batch.length),
          });
        } else {
          extractBlockedUntil = Date.now() + EXTRACT_RETRY_COOLDOWN_MS;
          appendDebug({
            at: new Date().toISOString(),
            where: 'extract',
            ok: false,
            reason: stats.lastError,
            entries: batch.length,
            tokens,
            calls: stats.calls,
            remaining: pending.length,
          });
          break;
        }

        // 这批没装满预算，说明已经追平了，不用再来一轮。
        if (tokens < EXTRACT_BATCH_TOKENS && batch.length < EXTRACT_BATCH_MAX_ENTRIES) break;
      }
    } catch (error) {
      extractBlockedUntil = Date.now() + EXTRACT_RETRY_COOLDOWN_MS;
      appendDebug({ at: new Date().toISOString(), where: 'extract', error: String(error) });
    } finally {
      extracting = false;
    }
  }

  // 回合收尾时排一个延时任务，同步返回，不拖慢收尾。
  // 3 秒而不是 8 秒：窗口随时可能被归档，缩短这段空窗期。
  ctx.on('agent/turn-stopping', () => {
    if (extracting || extractTimers.size > 0) return;
    const timer = setTimeout(() => {
      extractTimers.delete(timer);
      void maybeExtract();
    }, 3000);
    if (typeof timer.unref === 'function') timer.unref();
    extractTimers.add(timer);
  });

  // ---- 每轮自动回忆：把和这句话相关的记忆并进本轮输入 ----------------------
  //
  // 用户的原话是「不告诉她去搜记忆，她完全不会动这个插件」。
  // 这里不等模型自觉：每次进入一步之前先在本地检索一遍，命中了就把结果
  // 并进这一轮的输入；没命中就什么都不加，不占一个字。
  //
  // 出任何问题都退回原决定——一句回忆失败绝不能拖垮正常对话。
  ctx.on('agent/pre-step', async (payload, next) => {
    const decision = await next();
    try {
      if (!decision || decision.kind === 'reject') return decision;
      const sessionId = String(payload?.agent?.id ?? '');
      if (!sessionId) return decision;
      const claimed = Array.isArray(payload?.messages) ? payload.messages : [];
      const query = claimed
        .filter((message) => {
          const kind = message?.source?.kind;
          return !kind || kind === 'user';
        })
        .map(messageText)
        .join('\n')
        .trim();
      if (!query) return decision;
      // 先翻译成检索查询再捞——原话常常没实词，直接搜是空转。
      const llm = typeof ctx.get === 'function' ? ctx.get('llm') : undefined;
      const rewrite = await rewriteRecallQuery(ctx, llm, sessionId, query);
      const block = buildRecallBlock(sessionId, rewrite.queries);
      // 方案要求：每次改写都留一行——原话、改写结果、校验结论、命中几条。
      // 以后翻车不用猜是在哪一步出的问题。
      appendDebug({
        at: new Date().toISOString(),
        where: 'rewrite',
        original: query.slice(0, 60),
        rewritten: rewrite.queries[1] ? rewrite.queries[1].slice(0, 40) : null,
        verdict: rewrite.verdict,
        reason: rewrite.reason,
        hits: (block.match(/^- \[/gm) ?? []).length,
      });
      if (!block) return decision;
      // DSH 会把这条并进本轮的 user/message 落盘，而它回放会话时会校验
      // 「id 必须是字符串、role 必须是 user」。漏了这两个字段不是少显示一条，
      // 是整个会话从此 resume 不了（2026-11-19 就这么弄坏了三个窗口，报
      // "lacks an identified message" 和 "missing field role"）。
      const message = {
        role: 'user',
        id: randomUUID(),
        content: [{ type: 'text', text: block }],
        source: { kind: 'dsh-memory-recall', form: 'recall' },
      };
      return { ...decision, messages: [message, ...decision.messages] };
    } catch (error) {
      appendDebug({ at: new Date().toISOString(), where: 'recall', error: String(error) });
      return decision;
    }
  });

  // ---- 网页：记忆网络（2026-11-19 下线）------------------------------------
  // 用户明确说 3D 那套是面子工程，不再维护：面板和 /memory-graph 一起关掉。
  // 那套代码搬去 client.graph.js 存档了；要恢复的话，把 index.js 里的旧路由和
  // package.json 里的 dsh.client 一起加回来。现在的 client.js 是顶栏同步按钮。

  // ---- 顶栏「快速同步」按钮的后端路由（2026-11-29）-------------------------
  // 按钮挂在 conversation.session.header.actions，点了就打 POST /dsh-memory/sync；
  // 这里扫豆包和千问的导出目录，只把没导过的用户消息喂给模型。
  mountSyncRoute(ctx, config);
}

/** 自测用：把纯函数暴露出去，不参与运行时行为。 */
export const __test = {
  grams,
  diceScore,
  parseExtraction,
  isDuplicate,
  isLive,
  findSimilar,
  // 冲突处理这一块单测要用：造条目、标取代、看注入里到底剩几条
  makeNote,
  applySupersedes,
  latestVersionOf,
  buildDigest,
  buildRecallBlock,
  searchNotes,
  validateRewrite,
  solidLength,
  parseExternal,
  SOURCE_LABELS,
  rankOf,
  recencyOf,
  halfLifeOf,
  inferScope,
  isProfileNote,
  contextBefore,
  loadOnce,
  // 测试里要模拟「写入一条」这个动作，而它平时由工具自己完成
  appendJsonl,
  indexNote,
};

// touch 1795444341302
