"""Standalone Copy-Trading dashboard (paper only). Read-only view of the SQLite tables written by ``copypaper.py``.

Auth: HTTP Basic using DASHBOARD_USER / DASHBOARD_PASSWORD from the environment (set by systemd EnvironmentFile or .env).
Only those keys plus DASHBOARD_HOST/PORT and COPY_DB_PATH are read; no trading secrets are loaded here.
"""

from __future__ import annotations

import asyncio
import base64
import os
from pathlib import Path
import secrets

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from copypaper import copy_payload

HTML = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Copy Trader (paper)</title><style>
:root{--bg:#0b0f14;--card:#121821;--line:#1f2937;--txt:#e5e7eb;--mut:#9ca3af;--g:#34d399;--r:#f87171;--y:#fbbf24}
body{margin:0;background:var(--bg);color:var(--txt);font:13px/1.45 system-ui,Segoe UI,sans-serif;padding:16px}
h1{font-size:18px;margin:0 0 4px}h3{font-size:13px;margin:16px 0 6px}.sub{color:var(--mut);font-size:12px}
.badge{display:inline-block;padding:2px 8px;border-radius:99px;font-size:11px;background:#3b2f0b;color:var(--y);margin-left:8px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:12px 0}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px}.kpi .l{color:var(--mut);font-size:11px}.kpi .v{font-size:20px;font-weight:600}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:8px}
th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}th{color:var(--mut);font-weight:500;font-size:11px}
.mono{font-family:ui-monospace,Consolas,monospace}.g{color:var(--g)}.r{color:var(--r)}.m{color:var(--mut)}
.wrap{overflow-x:auto}svg{width:100%;height:220px;background:var(--card);border:1px solid var(--line);border-radius:8px}
</style></head><body>
<h1>Copy Trader <span class="badge">PAPER ONLY &middot; NO ORDERS EVER</span></h1><div class="sub" id="health"></div>
<div id="off" class="sub" style="display:none;padding:16px">No data yet &mdash; is the <b>copytrader</b> service running?</div>
<div id="body"><div class="grid" id="kpis"></div>
<h3>Cumulative P&amp;L &mdash; <span class="g">Copy (vetted wallets)</span> vs <span class="m">random same-category baseline</span> (after fees &amp; slippage)</h3><svg id="chart" viewBox="0 0 800 220" preserveAspectRatio="none"></svg>
<h3>Tracked wallets</h3><div class="wrap"><table><thead><tr><th>Wallet</th><th>Status</th><th>Categories</th><th>Resolved</th><th>Win</th><th>ROI</th><th>Two-sided</th><th>Trades/day</th><th>Median $</th><th>Copies</th><th>Realized</th></tr></thead><tbody id="wallets"></tbody></table></div>
<h3>Recent simulated copies</h3><div class="wrap"><table><thead><tr><th>Detected (UTC)</th><th>Wallet</th><th>Market / outcome</th><th>Whale px</th><th>Our fill</th><th>Slip</th><th>Delay/lag</th><th>Cost</th><th>Status</th><th>P&amp;L</th></tr></thead><tbody id="trades"></tbody></table></div>
<div style="display:flex;gap:28px;flex-wrap:wrap"><div><h3>Skipped copies</h3><div id="skips"></div></div><div><h3>Wallets rejected</h3><div id="rej"></div></div><div><h3>Rules</h3><div id="rules" class="m"></div></div></div></div>
<script>
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const pnl=v=>{if(v==null||isNaN(Number(v)))return'--';const n=Number(v);return`<span class="${n>=0?'g':'r'}">${n>=0?'+':'-'}$${Math.abs(n).toFixed(2)}</span>`};
function chart(series){const all=series.flatMap(s=>s.p);if(all.length<2){document.getElementById('chart').innerHTML='<text x="20" y="110" fill="#9ca3af">waiting for data</text>';return}
const xs=all.map(p=>p[0]),ys=all.map(p=>p[1]),x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(0,...ys),y1=Math.max(0.01,...ys);
const X=x=>20+(x-x0)/Math.max(x1-x0,1)*760,Y=y=>200-(y-y0)/Math.max(y1-y0,1e-9)*180;
let h=`<line x1="20" x2="780" y1="${Y(0)}" y2="${Y(0)}" stroke="#374151"/><text x="22" y="14" fill="#9ca3af" font-size="11">$${y1.toFixed(2)}</text><text x="22" y="216" fill="#9ca3af" font-size="11">$${y0.toFixed(2)}</text>`;
for(const s of series)if(s.p.length>1)h+=`<polyline fill="none" stroke="${s.c}" stroke-width="2" points="${s.p.map(p=>X(p[0]).toFixed(1)+','+Y(p[1]).toFixed(1)).join(' ')}"/>`;
document.getElementById('chart').innerHTML=h}
function load(){fetch('/api/copy',{credentials:'same-origin'}).then(r=>r.json()).then(d=>{
if(!d.enabled){off.style.display='block';body.style.display='none';return}off.style.display='none';body.style.display='block';
const S=d.summary||{},C=S.COPY||{},B=S.BASELINE||{},H=d.health||{},W=d.wallet_counts||{},age=t=>t?Math.round(Date.now()/1000-t)+'s ago':'never';
health.textContent=`poll ${age(H.last_poll_ts)} · discover ${age(H.last_discover_ts)} · settle ${age(H.last_settle_ts)} · RSS ${H.rss_mb??'--'} MB · API errors ${H.api_errors??0}`;
const edge=(C.total_pnl!=null&&B.total_pnl!=null)?C.total_pnl-B.total_pnl:null,k=(l,v,s)=>`<div class="kpi"><div class="l">${l}</div><div class="v">${v}</div><div class="sub">${s||''}</div></div>`;
kpis.innerHTML=k('Tracked wallets',W.tracked||0,`${W.eligible||0} eligible · ${W.candidate||0} queued · ${W.rejected||0} rejected`)+k('Paper positions',`${C.open||0} open`,`${C.closed||0} closed · $${(C.deployed_usd||0).toFixed(0)} deployed`)+
k('Copy P&L',pnl(C.total_pnl),`realized ${pnl(C.realized_pnl)} · unrealized ${pnl(C.unrealized_pnl)}`)+k('Baseline P&L',pnl(B.total_pnl),`${B.trades||0} random same-category bets`)+
k('Edge vs baseline',pnl(edge),C.win_rate!=null?`copy win rate ${(C.win_rate*100).toFixed(0)}% (${C.closed||0} closed)`:'no closed copies yet')+k('Fills vs whale',C.avg_slippage!=null?`${(C.avg_slippage*100).toFixed(2)}¢ slip`:'--',C.avg_latency_s!=null?`avg ${C.avg_latency_s}s behind · fees $${(C.fees_usd||0).toFixed(2)}`:'');
const eq=d.equity||{};chart([{c:'#34d399',p:(eq.COPY||[]).map(p=>[p[0],Number(p[1])])},{c:'#9ca3af',p:(eq.BASELINE||[]).map(p=>[p[0],Number(p[1])])}]);
const sh=w=>(w||'').slice(0,6)+'…'+(w||'').slice(-4);
wallets.innerHTML=(d.wallets||[]).map(w=>`<tr><td class="mono" title="${esc(w.wallet)}">${esc(w.name||sh(w.wallet))}<div class="sub">${esc(sh(w.wallet))}</div></td><td>${esc(w.status)}</td><td>${esc(JSON.parse(w.categories||'[]').join(', '))}</td><td class="mono">${w.n_resolved||0}</td><td class="mono">${((w.win_rate||0)*100).toFixed(0)}%</td><td class="mono">${((w.roi||0)*100).toFixed(1)}%</td><td class="mono">${((w.two_sided_pct||0)*100).toFixed(0)}%</td><td class="mono">${Number(w.trades_per_day||0).toFixed(0)}</td><td class="mono">$${Number(w.median_invested||0).toFixed(0)}</td><td class="mono">${w.copies||0}</td><td class="mono">${pnl(w.realized)}</td></tr>`).join('')||'<tr><td colspan="11" class="m">No wallet has passed the filters yet.</td></tr>';
const fmt=t=>t?new Date(t*1000).toISOString().slice(5,19).replace('T',' '):'--';
trades.innerHTML=(d.trades||[]).map(t=>{const live=t.status==='OPEN'?((Number(t.proceeds_usd||0)+Number(t.shares_open||0)*Number(t.mark_price||t.vwap||0))-Number(t.cost_usd||0)):t.pnl_usd;
return`<tr><td class="mono">${fmt(t.detect_ts)}</td><td class="mono">${esc(t.name||sh(t.wallet))}</td><td>${esc((t.title||'').slice(0,60))}<div class="sub">${esc(t.outcome||'')} · ${esc(t.category||'')}</div></td><td class="mono">${Number(t.leader_price||0).toFixed(3)}</td><td class="mono">${t.vwap?Number(t.vwap).toFixed(3):'--'}</td><td class="mono">${t.slippage!=null?(Number(t.slippage)*100).toFixed(1)+'¢':'--'}</td><td class="mono">${t.delay_s!=null?Math.round(t.delay_s)+'s / '+(t.latency_s!=null?Math.round(t.latency_s)+'s':'--'):'--'}</td><td class="mono">${t.cost_usd?'$'+Number(t.cost_usd).toFixed(2):'--'}</td><td>${esc(t.status==='SKIPPED'?'SKIP: '+t.skip_reason:t.status)}</td><td class="mono">${t.status==='SKIPPED'?'--':pnl(live)}</td></tr>`}).join('')||'<tr><td colspan="10" class="m">No copies yet — waiting for a tracked wallet to open a new position.</td></tr>';
skips.innerHTML=(d.skips||[]).map(x=>`${esc(x.reason)}: <b>${x.n}</b>`).join('<br>')||'none';rej.innerHTML=(d.reject_reasons||[]).map(x=>`${esc(x.reason)}: <b>${x.n}</b>`).join('<br>')||'none yet';
const c=d.config||{};rules.innerHTML=`Stake $${c.stake_usd??'--'} per copy · wait ${c.delay_min_s??'--'}–${c.delay_max_s??'--'}s · skip if fill > ${((c.max_slippage||0)*100).toFixed(0)}¢ worse than the wallet · taker fee ${(c.fee_rate||0)*100}%·p·(1−p) · mirror exits · ≤ ${c.max_wallets??'--'} wallets`}).catch(()=>{})}
load();setInterval(load,30000);
</script></body></html>"""


def create_app(db_path: str | Path, user: str, password: str) -> FastAPI:
    app = FastAPI(title="Copy Trader (paper)")

    def _auth(request: Request) -> None:
        if not password:
            return
        h = request.headers.get("authorization") or ""
        try:
            u, p = base64.b64decode(h[6:].strip()).decode().split(":", 1) if h.startswith("Basic ") else ("", "")
        except Exception:
            u, p = "", ""
        if not (secrets.compare_digest(u, user) and secrets.compare_digest(p, password)):
            raise HTTPException(status_code=401, detail="Unauthorized", headers={"WWW-Authenticate": 'Basic realm="Copy Trader"'})

    @app.get("/", response_class=HTMLResponse, dependencies=[Depends(_auth)])
    async def index() -> HTMLResponse:
        return HTMLResponse(HTML, headers={"Cache-Control": "no-store"})

    @app.get("/api/copy", dependencies=[Depends(_auth)])
    async def api_copy(hours: float = 168.0) -> JSONResponse:
        return JSONResponse(await asyncio.to_thread(copy_payload, db_path, hours))

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"ok": True}

    return app


def main() -> None:
    import uvicorn

    base = Path(__file__).resolve().parent
    db = Path(os.getenv("COPY_DB_PATH") or base / "data" / "copytrader.db")
    app = create_app(db, os.getenv("DASHBOARD_USER", "admin"), os.getenv("DASHBOARD_PASSWORD", ""))
    uvicorn.run(app, host=os.getenv("DASHBOARD_HOST", "127.0.0.1"), port=int(os.getenv("DASHBOARD_PORT", "8000")), log_level="warning")


if __name__ == "__main__":
    main()
