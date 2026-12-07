/**
 * dsh-memory —— 顶栏「快速同步」按钮（浏览器端）。
 *
 * 2026-11-29 加的。点一下 → POST /dsh-memory/sync → 宿主去扫豆包和千问的导出目录，
 * 只把没导过的用户消息喂给模型，回来报「新增几条、跳过几条」。
 *
 * 注意：这里不是那套 3D 记忆网络。3D 那套在 2026-11-19 下线，代码原样搬到了
 * client.graph.js 存档；本文件只挂顶栏这一个按钮。
 */

window.__ModuleLoader__.load({
  id: '@local/dsh-memory',
  factory(require) {
    const React = require('react');
    const h = React.createElement;

    const ROUTE = '/dsh-memory';
    /** 结果在顶栏挂多久。够他看清数字，又不至于一直占着地方。 */
    const CLEAR_MS = 12_000;
    const LAST_KEY = 'dsh-memory-sync:last';

    const TEXT = {
      label: '快速同步',
      busy: '同步中…',
      failed: '同步失败',
      noFresh: '没有新增',
      hint: '把豆包和千问里新增的对话导进记忆库',
      busyHint: '正在扫导出目录，只喂没导过的消息，稍等一下',
      last: '上次同步',
      busybusy: '上一轮还没跑完',
    };

    const CSS = `
.dsh-memory-sync {
  display: inline-flex;
  align-items: center;
  height: 22px;
  padding: 0 8px;
  border-radius: 6px;
  font: inherit;
  font-size: 12px;
  line-height: 1;
  white-space: nowrap;
  cursor: pointer;
  color: var(--dsw-alias-label-secondary);
  border: 1px solid var(--dsw-alias-border-l1, rgba(127,127,127,.18));
  background: var(--dsw-alias-bg-layer-1, rgba(127,127,127,.06));
  transition: color 150ms ease, background 150ms ease;
}
.dsh-memory-sync:hover { color: var(--dsw-alias-label-primary); }
.dsh-memory-sync:disabled { cursor: progress; opacity: .6; }
.dsh-memory-sync-wrap { display: inline-flex; align-items: center; gap: 6px; }
.dsh-memory-sync-chip {
  font-size: 11px;
  line-height: 1;
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
  color: var(--dsw-alias-label-secondary);
}
.dsh-memory-sync-chip[data-tone="ok"] { color: var(--dsw-alias-state-success-primary, #2f9e6f); }
.dsh-memory-sync-chip[data-tone="error"] { color: var(--dsw-alias-state-error-primary, #c0392b); }
`;

    function stamp(ts) {
      try {
        const date = new Date(Number(ts));
        if (Number.isNaN(date.getTime())) return '';
        const pad = (value) => String(value).padStart(2, '0');
        return `${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
      } catch {
        return '';
      }
    }

    /** 响应里各个文件的明细，拼成 tooltip，鼠标放上去能看清哪份导了几条。 */
    function detailLines(summary) {
      const files = Array.isArray(summary?.files) ? summary.files : [];
      return files.slice(0, 8).map((item) => {
        const name = String(item?.file ?? '');
        const note = item?.note ? `（${item.note}）` : '';
        return `${name}：新增 ${Number(item?.created ?? 0)} · 跳过 ${Number(item?.skipped ?? 0)}${note}`;
      });
    }

    function SyncAction() {
      const [phase, setPhase] = React.useState('idle');
      const [summary, setSummary] = React.useState(null);
      const [failure, setFailure] = React.useState('');
      const timer = React.useRef(null);

      React.useEffect(
        () => () => {
          if (timer.current) window.clearTimeout(timer.current);
        },
        [],
      );

      // 打开页面先显示上一次同步的结果，省得每回都空着。
      React.useEffect(() => {
        try {
          const saved = window.localStorage.getItem(LAST_KEY);
          if (saved) setSummary(JSON.parse(saved));
        } catch {
          /* 读不出来就当没有 */
        }
      }, []);

      const run = React.useCallback(async () => {
        if (phase === 'busy') return;
        if (timer.current) window.clearTimeout(timer.current);
        setPhase('busy');
        setFailure('');
        try {
          const response = await fetch(`${ROUTE}/sync`, {
            method: 'POST',
            headers: { 'content-type': 'application/json' },
            body: '{}',
            cache: 'no-store',
          });
          if (!response.ok) throw new Error(`宿主返回 HTTP ${response.status}`);
          const data = await response.json();
          if (!data || data.ok === false) throw new Error(data?.error || data?.reason || '宿主没给结果');
          if (data.busy) throw new Error(TEXT.busybusy);
          setSummary(data);
          setPhase('done');
          try {
            window.localStorage.setItem(LAST_KEY, JSON.stringify(data));
          } catch {
            /* 存不下就算了，不影响这次的结果 */
          }
        } catch (error) {
          setFailure(String(error?.message ?? error));
          setPhase('error');
        }
        timer.current = window.setTimeout(() => setPhase('idle'), CLEAR_MS);
      }, [phase]);

      const busy = phase === 'busy';
      const created = Number(summary?.created ?? 0);
      const skipped = Number(summary?.skipped ?? 0);

      let chip = '';
      let tone = '';
      if (!busy) {
        if (phase === 'error') {
          chip = TEXT.failed;
          tone = 'error';
        } else if (phase === 'done' || summary) {
          chip = created > 0 ? `新增 ${created} · 跳过 ${skipped}` : `${TEXT.noFresh} · 跳过 ${skipped}`;
          tone = created > 0 ? 'ok' : '';
        }
      }

      const title = [busy ? TEXT.busyHint : TEXT.hint];
      if (phase === 'error') title.push(failure);
      if (summary?.at) title.push(`${TEXT.last}：${stamp(summary.at)}`);
      title.push(...detailLines(summary));

      return h(
        'span',
        { className: 'dsh-memory-sync-wrap' },
        h(
          'button',
          {
            type: 'button',
            className: 'dsh-memory-sync',
            disabled: busy,
            title: title.filter(Boolean).join('\n'),
            'aria-label': TEXT.label,
            onClick: run,
          },
          busy ? TEXT.busy : TEXT.label,
        ),
        chip ? h('span', { className: 'dsh-memory-sync-chip', 'data-tone': tone || undefined }, chip) : null,
      );
    }

    return {
      inject: ['slots'],
      apply(ctx) {
        ctx.effect(() => {
          const style = document.createElement('style');
          style.setAttribute('data-dsh-memory-sync', '');
          style.textContent = CSS;
          document.head.appendChild(style);
          return () => style.remove();
        }, 'dsh-memory: sync button styles');

        ctx.slots.inject('conversation.session.header.actions', () =>
          ctx.slots.register(
            { name: 'conversation.session.header.actions', id: 'dsh-memory-sync', order: 45 },
            SyncAction,
          ),
        );
      },
    };
  },
});
