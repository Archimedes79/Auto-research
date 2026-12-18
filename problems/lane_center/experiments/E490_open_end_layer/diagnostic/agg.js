// usage: node agg.js : every variant of every pass, per network (means of the seeds that are there), the numbers of the verdict and the guards
const fs = require('fs');
const dir = __dirname.replace(/\\/g, '/') + '/out/';   // the outputs kept beside this script (it ran from temp/bu_junctions of the main checkout)
const nets = { champion: ['E477.forkall_s0', 'E477.forkall_s1'], base_v2: ['E479.a_s0', 'E479.a_s1'], E481: ['E481.geo_s0', 'E481.geo_s1'], E487: ['E487.all_s0'] };
const M = ['topo_F1', 'junction_F1', 'junction_P', 'junction_R', 'lanes_found', 'F1@1.0', 'dup_frac', 'vert100_dp'];
const sg = (x, d = 3) => (x >= 0 ? '+' : '') + x.toFixed(d);
for (const [net, runs] of Object.entries(nets)) {
  const vars = {}; let base = null, nb = 0;
  for (const run of runs) for (const tag of ['', '_pass2', '_pass3', '_pass4']) {
    const p = dir + run + tag + '.json';
    if (!fs.existsSync(p)) continue;
    const j = JSON.parse(fs.readFileSync(p, 'utf8'));
    if (tag === '' || (tag === '_pass4' && !fs.existsSync(dir + run + '.json'))) { base = base || {}; for (const m of M) base[m] = (base[m] || 0) + j.scorer[m]; nb++; }
    for (const [k, v] of Object.entries(j.variants || {})) {
      const key = k + (tag === '_pass2' && ['oracle_merge', 'gate_flag1_merge'].includes(k) ? ' (again)' : '');
      vars[key] = vars[key] || { n: 0, d: {}, lo: {}, hi: {}, seeds: [], drop: 0, moved: 0 };
      const e = vars[key]; e.n++; e.seeds.push(run.slice(-2)); e.drop += v.dropped_per_frame; e.moved += v.moved_per_frame || 0;
      for (const m of M) { e.d[m] = (e.d[m] || 0) + v.numbers[m].diff; e.lo[m] = Math.min(e.lo[m] === undefined ? 9 : e.lo[m], v.numbers[m].diff); e.hi[m] = Math.max(e.hi[m] === undefined ? -9 : e.hi[m], v.numbers[m].diff); }
    }
  }
  if (!base) continue;
  console.log(`\n=== ${net}: base (mean of ${nb}) ` + M.map(m => `${m} ${(base[m] / nb).toFixed(m === 'vert100_dp' ? 2 : 4)}`).join('  '));
  console.log('variant'.padEnd(26) + 'seeds  cut/fr mov/fr   junction F1 (per seed)      topo F1 (per seed)         lanes found (worst)   F1@1.0    dup      vert100   junc P    junc R');
  for (const [k, e] of Object.entries(vars)) {
    if (k.endsWith('(again)')) continue;
    const a = (m, d = 3) => sg(e.d[m] / e.n, d);
    console.log(k.padEnd(26) + String(e.n).padEnd(6) + (e.drop / e.n).toFixed(2).padStart(6) + (e.moved / e.n).toFixed(2).padStart(7) + '   ' +
      `${a('junction_F1')} (${sg(e.lo.junction_F1)} .. ${sg(e.hi.junction_F1)})`.padEnd(28) + `${a('topo_F1', 4)} (${sg(e.lo.topo_F1, 4)} .. ${sg(e.hi.topo_F1, 4)})`.padEnd(30) +
      `${a('lanes_found', 4)} (${sg(e.lo.lanes_found, 4)})`.padEnd(22) + a('F1@1.0', 4).padEnd(10) + a('dup_frac', 4).padEnd(9) + a('vert100_dp', 2).padEnd(10) + a('junction_P').padEnd(10) + a('junction_R'));
  }
}
