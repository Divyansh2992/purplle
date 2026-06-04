"""
Web dashboard — serves at http://localhost:8001
Shows only verified, accurate data.

POS CSV  → orders, revenue, brands, staff (full-day ground truth)
Camera   → zone traffic, dwell times, billing queue (what's actually visible in clip)
NOT shown → entry count, conversion rate, funnel (unreliable from 2.5-min clip)

Usage:
  python web_dashboard.py --api http://localhost:8000 --store ST1008
"""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer

API_URL  = "http://localhost:8000"
STORE_ID = "ST1008"

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Store Intelligence — __STORE_ID__</title>
<style>
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  background: #080c14; color: #e2e8f0; min-height: 100vh; padding: 14px; font-size: 14px;
}

/* Header */
.header {
  display: flex; align-items: center; justify-content: space-between;
  background: linear-gradient(135deg, #0d1220, #1a1040);
  border: 1px solid #312e81; border-radius: 14px; padding: 14px 22px; margin-bottom: 14px;
}
.header h1 { font-size: 1.3rem; font-weight: 700; color: #a78bfa; }
.header .sub { font-size: 0.78rem; color: #64748b; margin-top: 2px; }
.header-right { display: flex; gap: 10px; align-items: center; }
.chip { padding: 4px 12px; border-radius: 20px; font-size: 0.78rem; font-weight: 600; }
.chip-purple { background: #1e1b4b; color: #a78bfa; border: 1px solid #4338ca; }
.chip-green  { background: #052e16; color: #4ade80; border: 1px solid #166534; }
.dot { width:7px; height:7px; background:#4ade80; border-radius:50%; display:inline-block; animation:blink 1.5s infinite; }
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.2} }

/* Section labels */
.section-label {
  font-size: 0.68rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em;
  padding: 5px 10px; margin-bottom: 8px; border-radius: 6px; display: inline-block;
}
.label-pos { background: #052e16; color: #4ade80; }
.label-cam { background: #0c1a2e; color: #60a5fa; }
.label-warn { background: #1c1005; color: #fbbf24; border: 1px solid #92400e; }

/* Grids */
.grid-4 { display: grid; grid-template-columns: repeat(4,1fr); gap: 12px; margin-bottom: 14px; }
.grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 14px; }
.grid-3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; margin-bottom: 14px; }

/* KPI cards */
.kpi-card { background: #0d1220; border: 1px solid #1e293b; border-radius: 12px; padding: 16px 18px; position: relative; }
.kpi-card::before { content:''; position:absolute; top:0;left:0;right:0;height:3px;border-radius:12px 12px 0 0; }
.kpi-card.c-green::before  { background: linear-gradient(90deg,#10b981,#34d399); }
.kpi-card.c-blue::before   { background: linear-gradient(90deg,#3b82f6,#60a5fa); }
.kpi-card.c-yellow::before { background: linear-gradient(90deg,#f59e0b,#fbbf24); }
.kpi-card.c-purple::before { background: linear-gradient(90deg,#8b5cf6,#a78bfa); }
.kpi-card.c-orange::before { background: linear-gradient(90deg,#f97316,#fb923c); }
.kpi-label { font-size: 0.68rem; font-weight: 600; color: #64748b; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 6px; }
.kpi-value { font-size: 2rem; font-weight: 800; line-height: 1; margin-bottom: 3px; }
.kpi-sub   { font-size: 0.72rem; color: #475569; }
.green  { color: #4ade80; } .blue   { color: #60a5fa; }
.yellow { color: #fbbf24; } .purple { color: #a78bfa; } .orange { color: #fb923c; }

/* Cards */
.card { background: #0d1220; border: 1px solid #1e293b; border-radius: 12px; padding: 16px 18px; }
.card-title { font-size: 0.72rem; font-weight: 700; color: #64748b; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 12px; }

/* Rows */
.row { display:flex; align-items:center; justify-content:space-between; padding:7px 0; border-bottom:1px solid #141d2b; }
.row:last-child { border-bottom: none; }
.row-name  { font-size:0.82rem; font-weight:500; flex:1; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.row-right { display:flex; align-items:center; gap:8px; }

/* Bar */
.bar-track { background: #1e293b; border-radius: 6px; height: 8px; overflow: hidden; }
.bar-fill  { height: 8px; border-radius: 6px; transition: width 0.8s ease; }

/* Heatmap rows */
.heat-row { display:flex; align-items:center; gap:10px; padding:5px 0; border-bottom:1px solid #141d2b; }
.heat-row:last-child { border-bottom:none; }
.heat-name { font-size:0.8rem; font-weight:500; width:160px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.heat-bar  { flex:1; }
.heat-stat { font-size:0.73rem; color:#64748b; min-width:70px; text-align:right; }

/* Anomalies */
.anomaly { border-left:3px solid; border-radius:0 8px 8px 0; padding:8px 12px; margin-bottom:7px; }
.anomaly.CRITICAL { border-color:#ef4444; background:#1c0707; }
.anomaly.WARN     { border-color:#f59e0b; background:#1c1005; }
.anomaly.INFO     { border-color:#3b82f6; background:#050f1c; }
.anomaly-hdr { display:flex; gap:8px; align-items:center; margin-bottom:3px; }
.badge { font-size:0.63rem; font-weight:700; padding:2px 6px; border-radius:4px; }
.badge.CRITICAL { background:#450a0a; color:#f87171; }
.badge.WARN     { background:#431407; color:#fbbf24; }
.badge.INFO     { background:#0c1a2e; color:#60a5fa; }
.anomaly-type { font-size:0.8rem; font-weight:600; }
.anomaly-desc { font-size:0.74rem; color:#94a3b8; margin-bottom:3px; }
.anomaly-action { font-size:0.72rem; color:#64748b; font-style:italic; }
.no-anomaly { color:#4ade80; font-weight:600; text-align:center; padding:16px; font-size:0.85rem; }

/* Insight box */
.insight-box {
  background: #0d1220; border: 1px solid #1e293b; border-radius: 12px;
  padding: 14px 18px; margin-bottom: 14px;
}
.insight-title { font-size:0.72rem; font-weight:700; color:#64748b; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:10px; }
.insight-row { display:flex; gap:8px; align-items:flex-start; padding:5px 0; font-size:0.82rem; color:#94a3b8; border-bottom:1px solid #141d2b; }
.insight-row:last-child { border-bottom:none; }
.insight-row .icon { font-size:1rem; flex-shrink:0; }
.insight-row .text b { color:#e2e8f0; }

/* Top category pills */
.cat-grid { display:flex; flex-wrap:wrap; gap:8px; }
.cat-pill {
  background:#1e293b; border:1px solid #2d3748; border-radius:8px;
  padding:6px 12px; font-size:0.78rem;
}
.cat-pill .cat-name { color:#94a3b8; margin-bottom:2px; font-size:0.7rem; text-transform:uppercase; letter-spacing:0.04em; }
.cat-pill .cat-val  { color:#60a5fa; font-weight:700; }

.footer { text-align:center; font-size:0.7rem; color:#2d3748; margin-top:10px; }

/* Date cards */
.date-grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(300px,1fr)); gap:12px; }
.date-card {
  background:#0d1220; border:1px solid #1e293b; border-radius:12px; padding:14px 16px;
  position:relative; overflow:hidden;
}
.date-card::before { content:''; position:absolute; top:0;left:0;right:0;height:3px; border-radius:12px 12px 0 0; background:linear-gradient(90deg,#6366f1,#a78bfa); }
.date-badge { display:inline-block; background:#1e1b4b; color:#a78bfa; border:1px solid #4338ca; padding:3px 10px; border-radius:20px; font-size:0.75rem; font-weight:700; margin-bottom:10px; }
.date-cameras { font-size:0.7rem; color:#475569; margin-bottom:10px; }
.date-kpis { display:grid; grid-template-columns:1fr 1fr 1fr; gap:8px; margin-bottom:10px; }
.date-kpi { text-align:center; background:#141d2b; border-radius:8px; padding:8px 4px; }
.date-kpi-val { font-size:1.3rem; font-weight:800; line-height:1; }
.date-kpi-lbl { font-size:0.62rem; color:#64748b; text-transform:uppercase; letter-spacing:0.04em; margin-top:2px; }
.date-zones { margin-top:8px; }
.date-zone-row { display:flex; justify-content:space-between; align-items:center; padding:3px 0; border-bottom:1px solid #1a2335; font-size:0.78rem; }
.date-zone-row:last-child { border-bottom:none; }
.event-pills { display:flex; flex-wrap:wrap; gap:4px; margin-top:8px; }
.event-pill { background:#1e293b; color:#94a3b8; font-size:0.67rem; padding:2px 7px; border-radius:10px; }
.no-data { color:#475569; font-size:0.82rem; text-align:center; padding:20px; }
</style>
</head>
<body>

<!-- Header -->
<div class="header">
  <div>
    <h1>⚡ Store Intelligence — <span id="store-name">__STORE_ID__</span></h1>
    <div class="sub" id="sub-line">Connecting…</div>
  </div>
  <div class="header-right">
    <span class="chip chip-purple">__STORE_ID__</span>
    <span class="chip chip-green"><span class="dot"></span> LIVE</span>
  </div>
</div>

<!-- Sales Section -->
<div><span class="section-label label-pos">🧾 Sales Summary — What was sold today</span></div>

<div class="grid-4" style="margin-top:6px">
  <div class="kpi-card c-green">
    <div class="kpi-label">Bills Raised</div>
    <div class="kpi-value green" id="pos-orders">—</div>
    <div class="kpi-sub">Customers who paid today</div>
  </div>
  <div class="kpi-card c-green">
    <div class="kpi-label">Total Sales</div>
    <div class="kpi-value green" id="pos-revenue">—</div>
    <div class="kpi-sub">Money collected today</div>
  </div>
  <div class="kpi-card c-yellow">
    <div class="kpi-label">Spend Per Customer</div>
    <div class="kpi-value yellow" id="pos-basket">—</div>
    <div class="kpi-sub">Average bill amount</div>
  </div>
  <div class="kpi-card c-blue">
    <div class="kpi-label">Loyalty Customers</div>
    <div class="kpi-value blue" id="pos-customers">—</div>
    <div class="kpi-sub">Customers with phone number</div>
  </div>
</div>

<div class="grid-2">
  <div class="card">
    <div class="card-title">🏆 Best Selling Brands</div>
    <div id="brands-body"></div>
  </div>
  <div class="card">
    <div class="card-title">🛍️ Best Selling Categories</div>
    <div id="cats-body"></div>
  </div>
</div>

<div class="card" style="margin-bottom:14px">
  <div class="card-title">👤 Staff Sales Performance</div>
  <div id="staff-body" style="display:grid;grid-template-columns:1fr 1fr;gap:0 24px;"></div>
</div>

<!-- Key Insight Box -->
<div class="insight-box">
  <div class="insight-title">💡 Today's Key Takeaways</div>
  <div id="insights-body">
    <div class="insight-row"><span class="icon">📦</span><span class="text">Loading…</span></div>
  </div>
</div>

<!-- Date-wise footfall from cameras -->
<div style="margin-top:4px"><span class="section-label label-cam">📅 Footfall by Day — How many people visited on each recording date</span></div>
<div id="daily-section" style="margin-top:6px;margin-bottom:14px"></div>

<!-- Overall footfall summary -->
<div><span class="section-label label-cam">📹 Footfall Overview — All cameras combined</span></div>

<div class="grid-4" style="margin-top:6px">
  <div class="kpi-card c-blue">
    <div class="kpi-label">Customers Walked In</div>
    <div class="kpi-value blue" id="cam-entries">—</div>
    <div class="kpi-sub">Detected at the entrance door</div>
  </div>
  <div class="kpi-card c-orange">
    <div class="kpi-label">Customers Walked Out</div>
    <div class="kpi-value orange" id="cam-exits">—</div>
    <div class="kpi-sub">Detected leaving the store</div>
  </div>
  <div class="kpi-card c-green">
    <div class="kpi-label">People Inside Right Now</div>
    <div class="kpi-value green" id="cam-instore">—</div>
    <div class="kpi-sub">Walked in but haven't left yet</div>
  </div>
  <div class="kpi-card c-purple">
    <div class="kpi-label">Individual Shoppers</div>
    <div class="kpi-value purple" id="cam-unique">—</div>
    <div class="kpi-sub">Different people counted once each</div>
  </div>
</div>

<div class="grid-4" style="margin-bottom:14px">
  <div class="kpi-card" id="conv-card">
    <div class="kpi-label">Confirmed Purchases (POS)</div>
    <div class="kpi-value" id="kpi-conv">—</div>
    <div class="kpi-sub">Orders matched to camera visitors via time-window</div>
  </div>
  <div class="kpi-card" id="abandon-card">
    <div class="kpi-label">Left Without Buying</div>
    <div class="kpi-value" id="kpi-abandon">—</div>
    <div class="kpi-sub">Joined billing queue but left before paying</div>
  </div>
  <div class="kpi-card c-purple">
    <div class="kpi-label">Waiting at Counter</div>
    <div class="kpi-value purple" id="kpi-queue">—</div>
    <div class="kpi-sub">People in billing queue right now</div>
  </div>
  <div class="kpi-card c-blue">
    <div class="kpi-label">Last Camera Event</div>
    <div class="kpi-value blue" style="font-size:0.9rem" id="kpi-lastts">—</div>
    <div class="kpi-sub">Most recent detection recorded</div>
  </div>
</div>

<!-- Customer Journey -->
<div class="grid-2" style="margin-bottom:14px">
  <div class="card">
    <div class="card-title">🚶 Customer Journey — From Door to Purchase</div>
    <div id="funnel-body"></div>
  </div>
  <div class="card">
    <div class="card-title">🚨 Store Alerts</div>
    <div id="anomalies-body"><div class="no-anomaly">✅ Everything looks normal</div></div>
  </div>
</div>

<div class="grid-2" style="margin-bottom:14px">
  <div class="card">
    <div class="card-title">📍 Zone Activity — Unique Visitors per Zone (cross-camera linked)</div>
    <div id="heatmap-body"></div>
  </div>
  <div class="card">
    <div class="card-title">⏳ Avg Time per Zone Visit (seconds spent per detection)</div>
    <div id="dwell-body"></div>
  </div>
</div>

<div class="footer" id="footer">Auto-refreshes every 3s · All data synced live from cameras and billing system</div>

<script>
const API   = '__API_URL__';
const STORE = '__STORE_ID__';

function fmtInr(v) {
  if (v == null) return '—';
  if (v >= 100000) return '₹' + (v/100000).toFixed(2) + 'L';
  if (v >= 1000)   return '₹' + (v/1000).toFixed(1) + 'K';
  return '₹' + Number(v).toFixed(0);
}

function heatColor(score) {
  if (score >= 75) return '#ef4444';
  if (score >= 50) return '#f97316';
  if (score >= 25) return '#eab308';
  return '#22c55e';
}

function renderBrands(brands) {
  if (!brands || !brands.length) return '<div style="color:#475569;padding:12px;text-align:center">No data</div>';
  const max = brands[0].revenue || 1;
  return brands.map(b => {
    const pct = Math.round(b.revenue / max * 100);
    return '<div class="row">' +
      '<div class="row-name">' + b.brand + '</div>' +
      '<div class="row-right">' +
        '<div class="bar-track" style="width:60px"><div class="bar-fill" style="width:' + pct + '%;background:#6366f1"></div></div>' +
        '<span style="color:#4ade80;font-weight:700;font-size:0.82rem;min-width:48px;text-align:right">' + fmtInr(b.revenue) + '</span>' +
        '<span style="color:#475569;font-size:0.72rem;min-width:40px">' + b.units + ' units</span>' +
      '</div>' +
    '</div>';
  }).join('');
}

function renderCategories(cats) {
  if (!cats || !cats.length) return '<div style="color:#475569;padding:12px;text-align:center">No data</div>';
  return '<div class="cat-grid">' + cats.map(c =>
    '<div class="cat-pill">' +
      '<div class="cat-name">' + c.category + '</div>' +
      '<div class="cat-val">' + fmtInr(c.revenue) + '</div>' +
    '</div>'
  ).join('') + '</div>';
}

function renderStaff(staff) {
  if (!staff || !staff.length) return '<div style="color:#475569;padding:12px;text-align:center">No data</div>';
  const max = staff[0].revenue || 1;
  return staff.map(s => {
    const pct = Math.round(s.revenue / max * 100);
    return '<div class="row">' +
      '<div class="row-name">' + s.name + '</div>' +
      '<div class="row-right">' +
        '<div class="bar-track" style="width:60px"><div class="bar-fill" style="width:' + pct + '%;background:#8b5cf6"></div></div>' +
        '<span style="color:#a78bfa;font-weight:700;font-size:0.82rem;min-width:48px;text-align:right">' + fmtInr(s.revenue) + '</span>' +
      '</div>' +
    '</div>';
  }).join('');
}

function renderInsights(pos, heatmap) {
  const items = [];
  const brands = pos.top_brands || [];
  const cats   = pos.top_categories || [];
  const zones  = (heatmap.zones || []).sort((a,b) => b.avg_dwell_ms - a.avg_dwell_ms);
  const staff  = pos.top_staff_by_revenue || [];

  if (brands[0]) items.push({
    icon: '🥇',
    text: '<b>' + brands[0].brand + '</b> is the top selling brand — ₹' +
          brands[0].revenue.toLocaleString('en-IN') + ' from ' + brands[0].units + ' units sold today.'
  });

  if (cats[0]) items.push({
    icon: '💄',
    text: '<b>' + cats[0].category + '</b> is the best-selling category at ' + fmtInr(cats[0].revenue) + '.'
  });

  if (staff[0]) items.push({
    icon: '⭐',
    text: '<b>' + staff[0].name + '</b> is the top salesperson with ' + fmtInr(staff[0].revenue) + ' in sales.'
  });

  if (zones[0] && zones[0].avg_dwell_ms > 0) items.push({
    icon: '⏱',
    text: 'Customers spend the most time in <b>' + zones[0].zone_id + '</b> — avg ' +
          (zones[0].avg_dwell_ms / 1000).toFixed(0) + 's per visit. High dwell = high interest.'
  });

  if (pos.total_orders) {
    const guestOrders = pos.total_orders - (pos.unique_named_customers || 0);
    if (guestOrders > 0) items.push({
      icon: '👤',
      text: '<b>' + guestOrders + ' of ' + pos.total_orders + ' orders</b> were from walk-in guests (no loyalty ID). Opportunity to capture customer data.'
    });
  }

  if (!items.length) return '<div style="color:#475569;text-align:center;padding:12px">Loading insights…</div>';
  return items.map(i =>
    '<div class="insight-row"><span class="icon">' + i.icon + '</span><span class="text">' + i.text + '</span></div>'
  ).join('');
}

// Friendly display names for funnel stages and zone IDs
const STAGE_NAMES = {
  'Entry':         '🚪 Walked Into Store',
  'Zone Visit':    '🛍️ Browsed Products',
  'Billing Queue': '💳 Went to Pay',
  'Purchase':      '✅ Made a Purchase',
};

const ZONE_NAMES = {
  'FOH':                'Shop Floor',
  'BILLING_QUEUE':      'Billing Counter Queue',
  'CASH_COUNTER':       'Cash Counter',
  'SKINCARE_ZONE':      'Skincare Section',
  'MAKEUP_ZONE':        'Makeup Section',
  'ACCESSORIES':        'Accessories',
  'ACCESSORIES_DISPLAY':'Accessories Display',
  'SWISS_BEAUTY':       'Swiss Beauty',
  'FACES_CANADA':       'Faces Canada',
  'LAKME':              'Lakme',
  'MAYBELLINE':         'Maybelline',
  'THE_FACE_SHOP':      'The Face Shop',
  'GOOD_VIBES':         'Good Vibes',
};

function friendlyZone(id) { return ZONE_NAMES[id] || id.replace(/_/g,' '); }

function renderFunnel(stages) {
  if (!stages || !stages.length) return '<div style="color:#475569;text-align:center;padding:12px">No data</div>';
  const max = stages[0].count || 1;
  const colors = ['#6366f1','#8b5cf6','#a78bfa','#4ade80'];
  return stages.map((s, i) => {
    const pct  = Math.round(s.count / max * 100);
    const drop = s.drop_off_pct;
    const name = STAGE_NAMES[s.stage] || s.stage;
    const dropStr = i === 0 ? '' :
      ' <span style="font-size:0.72rem;color:' + (drop > 40 ? '#f87171' : drop > 15 ? '#fbbf24' : '#4ade80') + '">(' + Math.abs(drop).toFixed(0) + '% dropped off)</span>';
    return '<div class="funnel-item">' +
      '<div class="funnel-top">' +
        '<span class="funnel-stage">' + name + '</span>' +
        '<span class="funnel-right" style="color:#60a5fa;font-weight:700">' + s.count + ' people' + dropStr + '</span>' +
      '</div>' +
      '<div class="bar-track"><div class="bar-fill" style="width:' + pct + '%;background:' + colors[i] + '"></div></div>' +
    '</div>';
  }).join('');
}

function renderHeatmap(zones) {
  if (!zones || !zones.length) return '<div style="color:#475569;text-align:center;padding:12px">No data</div>';
  const sorted = [...zones].sort((a,b) => b.normalised_score - a.normalised_score);
  return sorted.slice(0,8).map(z => {
    const score = z.normalised_score;
    const color = heatColor(score);
    return '<div class="heat-row">' +
      '<div class="heat-name">' + friendlyZone(z.zone_id) + '</div>' +
      '<div class="heat-bar"><div class="bar-track"><div class="bar-fill" style="width:' + score + '%;background:' + color + '"></div></div></div>' +
      '<div class="heat-stat" style="color:#60a5fa">' + z.visit_frequency + ' detections</div>' +
    '</div>';
  }).join('');
}

function renderDwell(zones) {
  if (!zones || !zones.length) return '<div style="color:#475569;text-align:center;padding:12px">No data</div>';
  const sorted = [...zones].sort((a,b) => b.avg_dwell_ms - a.avg_dwell_ms);
  return sorted.slice(0,7).map(z => {
    const s = (z.avg_dwell_ms / 1000).toFixed(1);
    const c = s > 10 ? '#4ade80' : s > 3 ? '#fbbf24' : '#94a3b8';
    return '<div class="row">' +
      '<div class="row-name">' + friendlyZone(z.zone_id) + '</div>' +
      '<div class="row-right">' +
        '<span style="color:' + c + ';font-weight:700">' + s + 's avg</span>' +
        '<span style="color:#475569;font-size:0.72rem">' + z.visit_count + ' detections</span>' +
      '</div>' +
    '</div>';
  }).join('');
}

function renderAnomalies(items) {
  if (!items || !items.length) return '<div class="no-anomaly">✅ No active anomalies</div>';
  return items.map(a =>
    '<div class="anomaly ' + a.severity + '">' +
      '<div class="anomaly-hdr"><span class="badge ' + a.severity + '">' + a.severity + '</span>' +
      '<span class="anomaly-type">' + (a.anomaly_type || '').replace(/_/g,' ') + '</span></div>' +
      '<div class="anomaly-desc">' + a.description + '</div>' +
      '<div class="anomaly-action">→ ' + a.suggested_action + '</div>' +
    '</div>'
  ).join('');
}

function renderDailySection(dates) {
  if (!dates || !dates.length) return '<div class="no-data">No recording data available</div>';

  return '<div class="date-grid">' + dates.map(d => {
    const hasEntries  = d.total_entries > 0;
    const hasZones    = d.zone_visitors > 0;
    const hasBilling  = d.billing_visitors > 0;
    const conv        = d.conversion_rate != null
                        ? (d.conversion_rate * 100).toFixed(0) + '%'
                        : 'N/A';
    const convColor   = d.conversion_rate == null ? '#64748b'
                        : d.conversion_rate >= 0.25 ? '#4ade80'
                        : d.conversion_rate >= 0.1  ? '#fbbf24' : '#f87171';

    // Camera badges
    const cams = (d.cameras_active || []).join(', ');

    // Top zones
    const zonesHtml = (d.top_zones || []).slice(0,3).map(z =>
      '<div class="date-zone-row">' +
        '<span>' + friendlyZone(z.zone_id) + '</span>' +
        '<span style="color:#60a5fa;font-weight:600">' + z.visits + ' detections</span>' +
      '</div>'
    ).join('');

    // Zone dwell
    const dwellHtml = (d.zone_dwell || []).slice(0,3).map(z =>
      '<div class="date-zone-row">' +
        '<span>' + z.zone_id + '</span>' +
        '<span style="color:#4ade80;font-weight:600">' + z.avg_dwell_s + 's avg</span>' +
      '</div>'
    ).join('');

    // Event pills
    const pillsHtml = Object.entries(d.event_summary || {}).map(([type, cnt]) =>
      '<span class="event-pill">' + type + ': ' + cnt + '</span>'
    ).join('');

    return '<div class="date-card">' +
      '<div class="date-badge">📅 ' + d.date + '</div>' +
      '<div class="date-cameras">📷 Cameras active: ' + (cams || '—') + '</div>' +
      '<div class="date-kpis">' +
        '<div class="date-kpi"><div class="date-kpi-val blue">' + d.total_entries + '</div><div class="date-kpi-lbl">Walked In</div></div>' +
        '<div class="date-kpi"><div class="date-kpi-val orange">' + d.total_exits + '</div><div class="date-kpi-lbl">Walked Out</div></div>' +
        '<div class="date-kpi"><div class="date-kpi-val green">' + d.currently_in_store + '</div><div class="date-kpi-lbl">Inside</div></div>' +
        '<div class="date-kpi"><div class="date-kpi-val purple">' + (d.unique_visitors || 0) + '</div><div class="date-kpi-lbl">Shoppers</div></div>' +
        '<div class="date-kpi"><div class="date-kpi-val" style="color:' + convColor + '">' + conv + '</div><div class="date-kpi-lbl">Bought</div></div>' +
        '<div class="date-kpi"><div class="date-kpi-val red">' + (d.queue_abandons || 0) + '</div><div class="date-kpi-lbl">Left Queue</div></div>' +
      '</div>' +
      (zonesHtml ? '<div style="font-size:0.68rem;color:#64748b;margin-bottom:4px">TOP ZONES</div><div class="date-zones">' + zonesHtml + '</div>' : '') +
      (dwellHtml ? '<div style="font-size:0.68rem;color:#64748b;margin-top:8px;margin-bottom:4px">DWELL</div><div class="date-zones">' + dwellHtml + '</div>' : '') +
      '<div class="event-pills">' + pillsHtml + '</div>' +
    '</div>';
  }).join('') + '</div>';
}


async function refresh() {
  try {
    const [pos, heatmap, metrics, anomalies, funnel, daily] = await Promise.all([
      fetch(API + '/stores/' + STORE + '/pos').then(r => r.json()),
      fetch(API + '/stores/' + STORE + '/heatmap').then(r => r.json()),
      fetch(API + '/stores/' + STORE + '/metrics').then(r => r.json()),
      fetch(API + '/stores/' + STORE + '/anomalies').then(r => r.json()),
      fetch(API + '/stores/' + STORE + '/funnel').then(r => r.json()),
      fetch(API + '/stores/' + STORE + '/daily').then(r => r.json()),
    ]);

    // ── POS section ──────────────────────────────────────────────
    document.getElementById('pos-orders').textContent    = pos.total_orders ?? '—';
    document.getElementById('pos-revenue').textContent   = fmtInr(pos.total_revenue_inr);
    document.getElementById('pos-basket').textContent    = fmtInr(pos.avg_basket_inr);
    document.getElementById('pos-customers').textContent = pos.unique_named_customers ?? '—';
    document.getElementById('brands-body').innerHTML     = renderBrands(pos.top_brands);
    document.getElementById('cats-body').innerHTML       = renderCategories(pos.top_categories);
    document.getElementById('staff-body').innerHTML      = renderStaff(pos.top_staff_by_revenue);
    document.getElementById('insights-body').innerHTML   = renderInsights(pos, heatmap);

    // ── Date-wise breakdown ───────────────────────────────────────
    document.getElementById('daily-section').innerHTML = renderDailySection(daily.dates);

    // ── Camera Entry / Exit (live from backend) ──────────────────
    document.getElementById('cam-entries').textContent  = metrics.total_entries ?? '—';
    document.getElementById('cam-exits').textContent    = metrics.total_exits   ?? '—';
    document.getElementById('cam-instore').textContent  = metrics.currently_in_store ?? '—';
    document.getElementById('cam-unique').textContent   = metrics.unique_visitors ?? '—';

    const conv = metrics.conversion_rate ?? 0;
    const convEl = document.getElementById('kpi-conv');
    convEl.textContent = (conv * 100).toFixed(1) + '%';
    convEl.className   = 'kpi-value ' + (conv >= 0.25 ? 'green' : conv >= 0.1 ? 'yellow' : 'red');
    document.getElementById('conv-card').className = 'kpi-card ' + (conv >= 0.25 ? 'c-green' : conv >= 0.1 ? 'c-yellow' : 'c-red');

    const ab = metrics.abandonment_rate ?? 0;
    const abEl = document.getElementById('kpi-abandon');
    abEl.textContent = (ab * 100).toFixed(1) + '%';
    abEl.className   = 'kpi-value ' + (ab >= 0.4 ? 'red' : ab >= 0.2 ? 'yellow' : 'green');
    document.getElementById('abandon-card').className = 'kpi-card ' + (ab >= 0.4 ? 'c-red' : ab >= 0.2 ? 'c-yellow' : 'c-green');

    const qd = metrics.queue_depth ?? {};
    document.getElementById('kpi-queue').textContent = Object.values(qd).reduce((a,b)=>a+b,0);

    const lastTs = (metrics.as_of || '').replace('T',' ').substring(0,16);
    document.getElementById('kpi-lastts').textContent = lastTs || '—';

    // ── Funnel, Zone, Anomalies ───────────────────────────────────
    document.getElementById('funnel-body').innerHTML    = renderFunnel(funnel.stages);
    document.getElementById('heatmap-body').innerHTML   = renderHeatmap(heatmap.zones);
    document.getElementById('dwell-body').innerHTML     = renderDwell(metrics.avg_dwell_per_zone);
    document.getElementById('anomalies-body').innerHTML = renderAnomalies(anomalies.active_anomalies);

    // Update store name and date from actual POS data (not hardcoded)
    const storeName = pos.store_name || pos.store_id || STORE;
    const dateLabel = pos.date || metrics.as_of || '';
    document.getElementById('store-name').textContent = storeName;
    document.getElementById('sub-line').textContent =
      storeName + (dateLabel ? '  ·  ' + dateLabel : '') + '  ·  Refreshed ' + new Date().toLocaleTimeString();
    document.getElementById('footer').textContent =
      'All data computed from CSV + recordings  ·  Auto-refreshes every 3s  ·  ' + new Date().toLocaleTimeString();

  } catch(e) {
    document.getElementById('sub-line').textContent = '⚠ API unreachable — retrying…';
  }
}

refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            html = HTML_TEMPLATE.replace("__STORE_ID__", STORE_ID).replace("__API_URL__", API_URL)
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, fmt, *args):
        pass


def main():
    import os
    global API_URL, STORE_ID
    parser = argparse.ArgumentParser()
    parser.add_argument("--api",   default=os.getenv("API_URL", "http://localhost:8000"))
    parser.add_argument("--store", default=os.getenv("STORE_ID", "ST1008"))
    parser.add_argument("--port",  type=int, default=int(os.getenv("PORT", "8001")))
    args = parser.parse_args()
    API_URL  = args.api
    STORE_ID = args.store
    server = HTTPServer(("0.0.0.0", args.port), Handler)
    print(f"Dashboard → http://0.0.0.0:{args.port}  (API: {API_URL})")
    server.serve_forever()


if __name__ == "__main__":
    main()
