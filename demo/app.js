import {$, get, num, pct, line, scatter, stats, group, range} from './kit.js';
import {plan, simulate, Z} from './model.js';

const D = await get('data.json'), n = D.orders.length;
const day = w => new Date(w + 'T00:00Z').toLocaleDateString('en-GB', {day:'numeric', month:'short', year:'2-digit', timeZone:'UTC'});
const weeks = [...D.weeks, ...D.ahead.weeks], xt = {xTicks:weeks.map((w, i) => [i, day(w)]).filter((_, i) => i % 13 === 0), tipX:i => 'Week of ' + day(weeks[i])};
const COLOR = {SARIMA:'var(--s1)', XGBoost:'var(--s4)', 'Holt-Winters':'var(--s5)', Naive:'#99958c'};
const TABS = {forecast:'Forecast', stock:'Stock', sellers:'Sellers'};
let tab = location.hash.slice(1) in TABS ? location.hash.slice(1) : 'forecast', on = new Set(['SARIMA']), horizon = 12;
const actual = D.orders.slice(-8);
const mape = m => D.held[m].reduce((s, v, i) => s + Math.abs(v - actual[i]) / actual[i], 0) / 8;

const VIEW = {
  forecast() {
    $('#title').textContent = 'How many orders next week?';
    $('#intro').textContent = 'Four models had to predict eight weeks they had never seen. Switch them on and compare.';
    $('#side').innerHTML = `<div class="btns" id="models"></div><label class="f">Weeks ahead<output></output><input type="range" id="hz" min="0" max="20" value="${horizon}"></label>`;
    $('#note').textContent = 'SARIMA was refitted here and matches the notebook. The range ahead covers four outcomes in five, if the pattern holds. The data ends in August 2018.';
    $('#stage').innerHTML = `<div class="card" style="flex:none" id="st"></div><div class="card fill"><div class="head"><h2>Orders per week</h2><small>grey area: the eight test weeks · <button class="tblbtn" data-table="#c">Show table</button></small></div><div id="c"></div><div class="key" id="k" style="margin-top:8px"></div></div>`;
    range('#hz', v => { horizon = v; draw(); });
    const draw = () => {
      $('#models').innerHTML = Object.keys(D.held).map(m => `<button class="btn${on.has(m) ? ' on' : ''}" aria-pressed="${on.has(m)}" data-m="${m}">${m}</button>`).join('');
      stats($('#st'), [...on].map(m => [pct(mape(m), 1), m + ', average miss']).concat(on.size ? [] : [['–', 'switch on a model']]));
      const last = n - 1, series = [{name:'Orders', color:'#ece8df', pts:D.orders.map((v, i) => [i, v])}];
      for (const m of on) series.push({name:m, color:COLOR[m], width:2.5, pts:D.held[m].map((v, i) => [n - 8 + i, v])});
      if (horizon) series.push({name:'SARIMA ahead', color:COLOR.SARIMA, dash:true, pts:[[last, D.orders[last]], ...D.ahead.mean.slice(0, horizon).map((v, i) => [n + i, v])], band:D.ahead.mean.slice(0, horizon).map((_, i) => [n + i, Math.max(0, D.ahead.low[i]), D.ahead.high[i]])});
      line($('#c'), {x:[0, last + Math.max(horizon, 1)], y:[0, Math.max(3100, ...(horizon ? D.ahead.high.slice(0, horizon) : [0]))], ...xt, xName:'Week', shade:[[n - 8, n - 1]], series, label:'Weekly orders and forecasts'});
      $('#k').innerHTML = series.map(s => `<span><i class="sw" style="background:${s.color}"></i>${s.name}</span>`).join('');
    };
    $('#models').onclick = e => { const m = e.target.dataset.m; if (!m) return; on.has(m) ? on.delete(m) : on.add(m); draw(); };
    draw();
  },
  stock() {
    $('#title').textContent = 'How much should you order?';
    $('#intro').textContent = 'The classic formula balances delivery cost and storage cost. Then the plan has to survive eight real weeks of forecast demand.';
    $('#side').innerHTML = [['lead','Weeks until delivery',1,6,1,2],['sl','Demand covered',0,5,1,3],['cost','Cost per order, R$',25,1500,25,150],['hold','Storage, % of value a year',5,60,5,25]].map(([i, l, a, b, s, v]) => `<label class="f">${l}<output></output><input type="range" id="${i}" min="${a}" max="${b}" step="${s}" value="${v}"></label>`).join('');
    $('#note').textContent = 'Costs are assumptions from the notebook, not Olist figures. The plan allows one open order at a time, which is why cheap, small orders run dry.';
    $('#stage').innerHTML = `<div class="card" style="flex:none" id="st"></div><div class="card fill"><div class="head"><h2>Stock at the end of each week</h2><small id="verdict"></small></div><div id="c"></div><div class="key" style="margin-top:8px"><span><i class="sw" style="background:var(--s2)"></i>in stock</span><span><i class="sw" style="background:var(--s1)"></i>orders you could not fill</span></div></div>`;
    const draw = () => {
      const p = plan({mean:D.mean, std:D.std, lead:+$('#lead').value, z:Z[+$('#sl').value][1], cost:+$('#cost').value, hold:+$('#hold').value / 100}), s = simulate(D.held.SARIMA, p);
      stats($('#st'), [[num(p.eoq), 'units per order'], [num(p.rop), 'reorder when stock hits'], [num(p.safety), 'safety stock'], ['R$' + num(p.total), 'cost a year']]);
      const lost = s.short.reduce((a, b) => a + b, 0), all = D.held.SARIMA.reduce((a, b) => a + b, 0);
      $('#verdict').textContent = lost ? `${pct(lost / all)} of demand could not be served` : 'every order served';
      line($('#c'), {x:[0, 7], y:[0, Math.max(p.rop, ...s.stock, ...s.short) * 1.1], xTicks:D.weeks.slice(-8).map((w, i) => [i, day(w)]), tipX:i => 'Week of ' + day(D.weeks[n - 8 + i]), xName:'Week', rules:[{y:p.rop, label:'reorder point'}], label:'Simulated stock',
        series:[{name:'In stock', color:'var(--s2)', dots:true, pts:s.stock.map((v, i) => [i, v])}, {name:'Not filled', color:'var(--s1)', dots:true, pts:s.short.map((v, i) => [i, v])}]});
    };
    range('#lead', draw, v => v + (v === 1 ? ' week' : ' weeks')); range('#sl', draw, v => Z[v][0] + '%'); range('#cost', draw, v => 'R$' + num(v)); range('#hold', draw, v => v + '%');
    draw();
  },
  sellers() {
    let min = 0, find = '', pick = D.sellers[0];
    $('#title').textContent = 'Which sellers deliver late?';
    $('#intro').textContent = 'Each dot is a seller with at least 20 delivered items. Bigger dots sell more.';
    $('#side').innerHTML = `<label class="f">Lowest risk score shown<output></output><input type="range" id="min" min="0" max="60" value="0"></label><div class="card" id="one" style="padding:12px 14px"></div>`;
    $('#note').textContent = 'Risk is 50% how often a seller is late, 30% how late, 20% total delivery time. Olist publishes sellers as anonymous codes.';
    $('#stage').innerHTML = `<div class="card" style="flex:none" id="st"></div><div class="card fill"><div class="head"><h2>Late deliveries and delivery time</h2><small>click a dot · <button class="tblbtn" data-table="#c">Show table</button></small></div><div id="c"></div><div class="key" style="margin-top:8px"><span><i class="sw" style="background:var(--s3)"></i>low risk</span><span><i class="sw" style="background:var(--s1)"></i>medium or high risk</span></div></div>`;
    const draw = () => {
      const s = D.sellers.filter(r => r[5] >= min);
      stats($('#st'), [[num(s.length), 'sellers shown'], [num(s.filter(r => r[5] > 30).length), 'medium or high risk'], [s.length ? pct(s.reduce((a, r) => a + r[2], 0) / s.length, 1) : '–', 'late on average']]);
      $('#one').innerHTML = `<b>Seller ${pick[0]}</b><br><small>risk score ${num(pick[5])} of 100<br>${num(pick[1])} items delivered<br>${pct(pick[2])} late, by ${num(pick[3], 1)} days on average<br>${num(pick[4], 1)} days from order to door</small>`;
      scatter($('#c'), {x:[0, .52], y:[0, 45], xFmt:v => pct(v), xTitle:'Share delivered late', yFmt:v => v + ' d', label:'Sellers by late share and delivery days', cols:['Seller','Items','Late','Days to door','Risk'],
        pts:D.sellers.map(r => ({x:r[2], y:Math.min(45, r[4]), r:3 + Math.sqrt(r[1]) / 5, color:r[5] > 30 ? 'var(--s1)' : 'var(--s3)', on:r[5] >= min, pick:r === pick, r0:r, tip:`<b>Seller ${r[0]}</b>${pct(r[2])} late · ${num(r[4], 1)} days`, row:[r[0], num(r[1]), pct(r[2], 1), num(r[4], 1), num(r[5], 1)]})),
        onPick:p => { pick = p.r0; draw(); }});
    };
    range('#min', v => { min = v; draw(); }); pick = [...D.sellers].sort((a, b) => b[5] - a[5])[0]; draw();
  }};
function open(t) { tab = t; history.replaceState(null, '', '#' + t); group($('#tabs'), Object.entries(TABS), tab, open); VIEW[t](); }
open(tab);
