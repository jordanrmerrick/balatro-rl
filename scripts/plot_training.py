"""Render RL training progress as one self-contained HTML page.

Reads ``runs/<name>/log.csv`` (written by ``scripts/train_rl.py``) for one or
more runs and writes an HTML page of inline SVG charts. It needs no extra
dependencies and loads nothing from the network.

    uv run python scripts/plot_training.py ppo_v1_greedydiscard
    uv run python scripts/plot_training.py run_a run_b --out runs/compare.html
    uv run python scripts/plot_training.py ppo_v1_greedydiscard --watch 30

``--watch N`` regenerates the page every N seconds. The page reloads itself
every ``--refresh`` seconds (default 30) so an open browser tab stays current.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COLORS = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2"]

# No-shop round-policy baselines (200 seeds, plain deck), from
# `python -m balatro.search.evaluate --policy all --seeds 200`.
BASELINES = {
    "blinds": [("greedy + discard, no shop", 2.00), ("search, no shop", 3.38)],
    "ante": [("greedy + discard, no shop", 1.27), ("search, no shop", 1.81)],
}

GAME_CHARTS = [
    ("ep_blinds_mean", "Blinds cleared per episode", "blinds"),
    ("ep_ante_mean", "Ante reached per episode", "ante"),
    ("win_rate", "Win rate", None),
    ("ep_return_mean", "Episode return", None),
    ("@ante5plus", "Share of games reaching ante 5+", None),
    ("@ante8plus", "Share of games reaching ante 8+", None),
    ("ep_rerolls_mean", "Shop rerolls per game", None),
    ("ep_sells_mean", "Jokers sold per game (incl. swaps)", None),
    ("ep_swaps_mean", "Joker swaps per game", None),
    ("ep_shaping_mean", "Shaping reward per game", None),
]
PPO_CHARTS = [
    ("policy_loss", "Policy loss"),
    ("value_loss", "Value loss"),
    ("entropy", "Entropy (legal actions)"),
    ("approx_kl", "Approx. KL"),
    ("clipfrac", "Clip fraction"),
    ("explained_variance", "Explained variance"),
    ("ref_kl", "KL to reference policy"),
    ("card_play_frac", "Card-play share of steps"),
    ("rollout_steps_per_s", "Rollout steps/s"),
]

# Derived columns: share of finished games whose final ante was >= k, from the
# ep_ante_1..ep_ante_8 / ep_ante_9plus histogram (logs from before it existed
# have no data for these).
DERIVED = {
    "@ante5plus": ["ep_ante_5", "ep_ante_6", "ep_ante_7", "ep_ante_8", "ep_ante_9plus"],
    "@ante8plus": ["ep_ante_8", "ep_ante_9plus"],
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def _num(v: str | None) -> float | None:
    if v is None or v == "":
        return None
    try:
        x = float(v)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def load_run(name: str, runs_dir: Path) -> dict:
    d = runs_dir / name
    rows: list[dict] = []
    if (d / "log.csv").exists():  # a run that just started may not have one yet
        with open(d / "log.csv") as f:
            rows = list(csv.DictReader(f))
    cfg = {}
    if (d / "config.json").exists():
        cfg = json.loads((d / "config.json").read_text())
    return {"name": name, "rows": rows, "config": cfg}


def series(rows: list[dict], key: str, weight_key: str | None = None):
    """(x, y, weight) points; rows where no episode finished have empty y."""
    out = []
    for r in rows:
        x = _num(r.get("global_step"))
        if key in DERIVED:
            vals = [_num(r.get(c)) for c in DERIVED[key]]
            y = None if any(v is None for v in vals) else sum(vals)
        else:
            y = _num(r.get(key))
        if x is None or y is None:
            continue
        if weight_key is not None:
            w = _num(r.get(weight_key)) or 0
            if w <= 0:
                continue
        else:
            w = 1.0
        out.append((x, y, w))
    return out


def smooth(points, frac: float = 0.06):
    """Episode-weighted moving average over a window of ``frac`` of the run."""
    if not points:
        return []
    n = len(points)
    k = max(1, int(n * frac))
    out = []
    for i in range(n):
        lo, hi = max(0, i - k), min(n, i + k + 1)
        ws = sum(p[2] for p in points[lo:hi])
        out.append((points[i][0], sum(p[1] * p[2] for p in points[lo:hi]) / ws))
    return out


# ---------------------------------------------------------------------------
# SVG
# ---------------------------------------------------------------------------


def _nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
    start = math.floor(lo / step) * step
    ticks, t = [], start
    while t <= hi + step * 1e-9:
        if t >= lo - step * 1e-9:
            ticks.append(round(t, 10))
        t += step
    return ticks


def _fmt(v: float) -> str:
    a = abs(v)
    if a >= 1e6:
        return f"{v / 1e6:.1f}M"
    if a >= 1e3:
        return f"{v / 1e3:.0f}k"
    if a == 0:
        return "0"
    if a < 0.01:
        return f"{v:.0e}"
    if a < 1:
        return f"{v:.2f}".rstrip("0").rstrip(".")
    return f"{v:.1f}".rstrip("0").rstrip(".")


def chart(title: str, runs_series: list[tuple[str, str, list, list]],
          baselines=(), w: int = 560, h: int = 270, ylog: bool = False) -> str:
    """runs_series: (label, color, raw_points, smoothed_points)."""
    ml, mr, mt, mb = 52, 14, 30, 34
    pw, ph = w - ml - mr, h - mt - mb
    xs = [p[0] for _, _, raw, _ in runs_series for p in raw]
    ys = [p[1] for _, _, raw, _ in runs_series for p in raw] + [v for _, v in baselines]
    if not xs:
        return (f'<svg class="chart" viewBox="0 0 {w} {h}"><text x="{w / 2}" y="{h / 2}" '
                f'text-anchor="middle" class="empty">{html.escape(title)}: no data yet</text></svg>')

    def tf(y):
        return math.log10(max(y, 1e-12)) if ylog else y

    x0, x1 = 0.0, max(xs)
    tys = [tf(y) for y in ys]
    y0, y1 = min(tys), max(tys)
    if not ylog:
        y0 = min(y0, 0) if y0 >= 0 and y0 < (y1 - y0) else y0
    pad = (y1 - y0) * 0.06 or 1
    y0, y1 = y0 - (0 if (not ylog and y0 == 0) else pad), y1 + pad

    def X(x):
        return ml + (x - x0) / ((x1 - x0) or 1) * pw

    def Y(y):
        return mt + ph - (tf(y) - y0) / ((y1 - y0) or 1) * ph

    parts = [f'<svg class="chart" viewBox="0 0 {w} {h}" data-title="{html.escape(title)}">',
             f'<text x="{ml}" y="18" class="title">{html.escape(title)}</text>']
    # grid + y ticks
    if ylog:
        yt = [10 ** e for e in range(math.floor(y0), math.ceil(y1) + 1)]
    else:
        yt = _nice_ticks(y0, y1)
    for t in yt:
        if not (y0 <= tf(t) <= y1):
            continue
        y = Y(t)
        parts.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{ml - 6}" y="{y + 4:.1f}" class="tick" text-anchor="end">'
                     f'{_fmt(t)}</text>')
    for t in _nice_ticks(x0, x1, 6):
        x = X(t)
        parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{mt}" y2="{mt + ph}" class="grid"/>')
        parts.append(f'<text x="{x:.1f}" y="{mt + ph + 16}" class="tick" '
                     f'text-anchor="middle">{_fmt(t)}</text>')
    parts.append(f'<text x="{ml + pw / 2}" y="{h - 3}" class="axis" text-anchor="middle">'
                 f'environment steps</text>')
    parts.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" class="frame"/>')
    # baselines
    ys_b = [Y(v) for _, v in baselines]
    for i, (label, v) in enumerate(baselines):
        y = ys_b[i]
        # Put a label under its line when another baseline sits just above it.
        below = any(j != i and 0 < y - yj < 14 for j, yj in enumerate(ys_b))
        ty = y + 12 if below else y - 4
        parts.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{y:.1f}" y2="{y:.1f}" '
                     f'class="baseline b{i}"/>')
        parts.append(f'<text x="{ml + pw - 4}" y="{ty:.1f}" class="blabel b{i}" '
                     f'text-anchor="end">{html.escape(label)} ({_fmt(v)})</text>')
    # series
    hover = []
    for label, color, raw, sm in runs_series:
        if raw:
            pts = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y, _ in raw)
            parts.append(f'<polyline points="{pts}" class="raw" stroke="{color}"/>')
        if sm:
            pts = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in sm)
            parts.append(f'<polyline points="{pts}" class="smooth" stroke="{color}"/>')
            hover.append({"label": label, "color": color,
                          "pts": [[round(X(x), 1), round(Y(y), 1), x, y] for x, y in sm]})
    # legend (only for multi-run)
    if len(runs_series) > 1:
        lx = ml + 8
        for label, color, _, _ in runs_series:
            parts.append(f'<rect x="{lx}" y="{mt + 6}" width="10" height="3" fill="{color}"/>')
            parts.append(f'<text x="{lx + 14}" y="{mt + 11}" class="legend">'
                         f'{html.escape(label)}</text>')
            lx += 14 + 7 * len(label) + 16
    parts.append(f'<g class="hover" data-series=\'{html.escape(json.dumps(hover))}\' '
                 f'data-box="{ml},{mt},{pw},{ph}"></g>')
    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def _latest(rows, key):
    for r in reversed(rows):
        v = _num(r.get(key))
        if v is not None:
            return v
    return None


def summary_cards(run: dict) -> str:
    rows, cfg = run["rows"], run["config"]
    if not rows:
        return ""
    last = rows[-1]
    total = cfg.get("total_timesteps")
    step = _num(last.get("global_step")) or 0
    blinds = smooth(series(rows, "ep_blinds_mean", "episodes"))
    ante = smooth(series(rows, "ep_ante_mean", "episodes"))
    wins = series(rows, "win_rate", "episodes")
    won_eps = sum(p[1] * p[2] for p in wins)
    eps = sum(p[2] for p in wins)
    elapsed = _num(last.get("elapsed_s")) or 0
    sps = _num(last.get("env_steps_per_s")) or 0
    eta = (total - step) / sps if total and sps else None
    cards = [
        ("Progress", (f"{step:,.0f}" + (f" / {total:,.0f}" if total else "")),
         f"{100 * step / total:.0f}% · update {last.get('update')}" if total else ""),
        ("Blinds cleared", f"{blinds[-1][1]:.2f}" if blinds else "–",
         f"best {max(y for _, y in blinds):.2f} (smoothed)" if blinds else ""),
        ("Ante reached", f"{ante[-1][1]:.2f}" if ante else "–",
         f"best {max(y for _, y in ante):.2f} (smoothed)" if ante else ""),
        ("Runs won", f"{won_eps:.0f}", f"of {eps:.0f} episodes"),
        ("Elapsed", f"{elapsed / 60:.0f} min",
         (f"{sps:.0f} steps/s" + (f" · ~{eta / 60:.0f} min left" if eta else ""))),
    ]
    return "".join(
        f'<div class="card"><div class="k">{html.escape(k)}</div><div class="v">{html.escape(v)}'
        f'</div><div class="s">{html.escape(s)}</div></div>' for k, v, s in cards)


def config_line(run: dict) -> str:
    c = run["config"]
    env = c.get("env", {})
    bits = [
        f"round policy <b>{html.escape(str(env.get('round_policy', '?')).split(':')[-1])}</b>",
        f"deck <b>{html.escape(str(env.get('deck', '?')))}</b>",
        f"stake <b>{env.get('stake', '?')}</b>",
        f"envs <b>{c.get('num_envs', '?')}</b>",
        (f"model <b>{c.get('params', 0) / 1e3:.0f}k params</b> "
         f"(d={c.get('d_model')}, {c.get('n_layers')} layers)"),
        f"device <b>{html.escape(str(c.get('device_resolved', c.get('device', '?'))))}</b>",
        f"lr <b>{c.get('learning_rate')}</b>",
        (f"reward blind/win/loss <b>{env.get('blind_cleared_reward')}/{env.get('win_reward')}/"
         f"{env.get('game_over_reward')}</b>"),
    ]
    return " · ".join(bits)


CSS = """
body{font:14px/1.4 -apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif;
margin:24px;color:#111827;background:#f9fafb}
h1{font-size:20px;margin:0 0 4px} h2{font-size:15px;margin:26px 0 8px;color:#374151}
.meta{color:#6b7280;font-size:12px;margin-bottom:10px}
.cfg{color:#374151;font-size:12px;margin:2px 0 12px}
.cards{display:flex;gap:10px;flex-wrap:wrap;margin:10px 0 4px}
.card{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:10px 14px;min-width:150px}
.card .k{font-size:11px;color:#6b7280;text-transform:uppercase;letter-spacing:.04em}
.card .v{font-size:20px;font-weight:600;margin-top:2px}.card .s{font-size:11px;color:#6b7280}
.grid2{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:12px}
.cell{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:6px;position:relative}
svg.chart{width:100%;height:auto;display:block}
.title{font-size:13px;font-weight:600;fill:#111827}.tick{font-size:10px;fill:#6b7280}
.axis{font-size:10px;fill:#9ca3af}.legend{font-size:11px;fill:#374151}
.grid{stroke:#f3f4f6;stroke-width:1}.frame{fill:none;stroke:#e5e7eb}
.raw{fill:none;stroke-width:1;opacity:.22}.smooth{fill:none;stroke-width:2.2}
.baseline{stroke-dasharray:5 4;stroke-width:1.4}.b0{stroke:#f59e0b;fill:#b45309}
.b1{stroke:#10b981;fill:#047857}.blabel{font-size:10px;stroke:none}
.empty{font-size:12px;fill:#9ca3af}
.tip{position:absolute;pointer-events:none;background:#111827;color:#fff;font-size:11px;
padding:4px 7px;border-radius:4px;white-space:nowrap;display:none}
.note{color:#6b7280;font-size:12px;margin-top:6px}
"""

JS = """
document.querySelectorAll('.cell').forEach(cell=>{
  const svg=cell.querySelector('svg'), g=svg.querySelector('g.hover'); if(!g) return;
  const S=JSON.parse(g.dataset.series||'[]'); if(!S.length) return;
  const [bx,by,bw,bh]=g.dataset.box.split(',').map(Number);
  const tip=document.createElement('div'); tip.className='tip'; cell.appendChild(tip);
  const ns='http://www.w3.org/2000/svg';
  const line=document.createElementNS(ns,'line'); line.setAttribute('y1',by);
  line.setAttribute('y2',by+bh); line.setAttribute('stroke','#9ca3af');
  line.setAttribute('stroke-dasharray','2 2'); line.style.display='none'; svg.appendChild(line);
  const dots=S.map(s=>{const c=document.createElementNS(ns,'circle'); c.setAttribute('r',3.5);
    c.setAttribute('fill',s.color); c.style.display='none'; svg.appendChild(c); return c;});
  const fmt=v=>Math.abs(v)>=100?v.toFixed(0):Math.abs(v)>=1?v.toFixed(2):v.toPrecision(3);
  svg.addEventListener('mousemove',e=>{
    const pt=svg.createSVGPoint(); pt.x=e.clientX; pt.y=e.clientY;
    const p=pt.matrixTransform(svg.getScreenCTM().inverse());
    if(p.x<bx||p.x>bx+bw){return;}
    let rows=[], step=null;
    S.forEach((s,i)=>{let best=null,bd=1e9; for(const q of s.pts){const d=Math.abs(q[0]-p.x);
      if(d<bd){bd=d;best=q;}} if(!best) return; dots[i].setAttribute('cx',best[0]);
      dots[i].setAttribute('cy',best[1]); dots[i].style.display='';
      step=best[2]; rows.push(`<span style="color:${s.color}">●</span> ${s.label}: ${fmt(best[3])}`);});
    line.setAttribute('x1',p.x); line.setAttribute('x2',p.x); line.style.display='';
    tip.innerHTML=`step ${Math.round(step).toLocaleString()}<br>`+rows.join('<br>');
    tip.style.display='block'; const r=cell.getBoundingClientRect();
    let left=e.clientX-r.left+12; if(left>r.width-170) left-=190;
    tip.style.left=left+'px'; tip.style.top=(e.clientY-r.top+10)+'px';});
  svg.addEventListener('mouseleave',()=>{tip.style.display='none'; line.style.display='none';
    dots.forEach(d=>d.style.display='none');});
});
"""


def render(runs: list[dict], refresh: int) -> str:
    multi = len(runs) > 1
    colored = [(r, COLORS[i % len(COLORS)]) for i, r in enumerate(runs)]
    title = "Balatro RL training: " + ", ".join(r["name"] for r in runs)
    body = [f"<h1>{html.escape(title)}</h1>",
            (f'<div class="meta">Updated {datetime.now():%Y-%m-%d %H:%M:%S} · '
             f"page reloads every {refresh}s · thin lines are per-update values, thick lines "
             f"are episode-weighted moving averages</div>")]
    for r, color in colored:
        if multi:
            body.append(f'<h2 style="color:{color}">{html.escape(r["name"])}</h2>')
        body.append(f'<div class="cfg">{config_line(r)}</div>')
        body.append(f'<div class="cards">{summary_cards(r)}</div>')

    body.append("<h2>Game progress</h2><div class='grid2'>")
    for key, label, base in GAME_CHARTS:
        rs = []
        for r, color in colored:
            raw = series(r["rows"], key, "episodes")
            rs.append((r["name"], color, raw, smooth(raw)))
        if not any(raw for _, _, raw, _ in rs):
            continue  # column absent in these logs (older runs)
        body.append(f'<div class="cell">{chart(label, rs, BASELINES.get(base, ()))}</div>')
    body.append("</div>")
    body.append('<div class="note">Dashed lines are the round players alone, with no shop and '
                "a plain deck (200 seeds). The agent's gain over them comes from its blind, shop "
                "and pack decisions. Its runs may use a different deck (see the config line).</div>")

    body.append("<h2>PPO diagnostics</h2><div class='grid2'>")
    for key, label in PPO_CHARTS:
        rs = []
        for r, color in colored:
            raw = series(r["rows"], key)
            rs.append((r["name"], color, raw, smooth(raw, 0.04)))
        if not any(raw for _, _, raw, _ in rs):
            continue
        log = key in ("value_loss", "approx_kl", "ref_kl")
        body.append(f'<div class="cell">{chart(label + (" (log)" if log else ""), rs, ylog=log)}'
                    f"</div>")
    body.append("</div>")

    return (f"<!doctype html><html><head><meta charset='utf-8'>"
            f"<meta http-equiv='refresh' content='{refresh}'>"
            f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body>"
            + "".join(body) + f"<script>{JS}</script></body></html>")


def build(names: list[str], runs_dir: Path, out: Path, refresh: int) -> Path:
    runs = [load_run(n, runs_dir) for n in names]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(render(runs, refresh))
    tmp.replace(out)  # atomic, so a reloading browser never sees half a page
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run names under --runs-dir")
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    ap.add_argument("--out", type=Path, default=None,
                    help="output HTML (default: runs/<name>/progress.html, or runs/compare.html)")
    ap.add_argument("--refresh", type=int, default=30, help="browser auto-reload seconds")
    ap.add_argument("--watch", type=int, default=0, help="regenerate every N seconds")
    a = ap.parse_args()
    out = a.out or (a.runs_dir / a.runs[0] / "progress.html" if len(a.runs) == 1
                    else a.runs_dir / "compare.html")
    while True:
        if not a.watch:
            print(build(a.runs, a.runs_dir, out, a.refresh))
            return
        try:
            build(a.runs, a.runs_dir, out, a.refresh)
        except (OSError, ValueError, KeyError, ZeroDivisionError) as e:  # half-written CSV row
            print(f"plot_training: {e}", flush=True)
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
