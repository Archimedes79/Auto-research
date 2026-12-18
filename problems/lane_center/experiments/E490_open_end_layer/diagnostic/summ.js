// usage: node summ.js <json> [<json> ...]: the tables of junction_causes.py in short
const fs = require('fs');
const f3 = (x) => (x === null || x === undefined || Number.isNaN(x)) ? ' nan ' : x.toFixed(3);
const sg = (x) => (x >= 0 ? '+' : '') + x.toFixed(3);
for (const path of process.argv.slice(2)) {
  const j = JSON.parse(fs.readFileSync(path, 'utf8'));
  console.log(`\n===== ${j.run}  frames ${j.frames}  links/frame ${(j.links_per_frame || 0).toFixed(1)}  unmapped ${j.unmapped}`);
  const s = j.scorer, r = j.record || {};
  console.log(`scorer  topo F1 ${f3(s.topo_F1)}  junction F1 / P / R ${f3(s.junction_F1)} / ${f3(s.junction_P)} / ${f3(s.junction_R)}`);
  if (j.record) console.log(`record  topo F1 ${f3(r.topo_F1)}  junction F1 / P / R ${f3(r.junction_F1)} / ${f3(r.junction_P)} / ${f3(r.junction_R)}`);
  console.log(`delivered ${j.delivered.n} (${j.delivered.per_frame.toFixed(2)} a frame), hit ${j.delivered.hit}; by kind`, JSON.stringify(j.delivered.by_kind));
  console.log(`true ${j.true.n} (${j.true.per_frame.toFixed(2)} a frame), hit ${j.true.hit}; by kind`, JSON.stringify(j.true.by_kind));
  console.log('hit kind (delivered -> true)', JSON.stringify(j.hit_kind));
  console.log(`FALSE ${j.false.n} (${j.false.per_frame.toFixed(2)} a frame)`);
  console.log('  kind x relation      ', JSON.stringify(j.false.by_kind));
  console.log('  structure x kind     ', JSON.stringify(j.false.by_structure));
  console.log('  relation x structure ', JSON.stringify(j.false.relation_structure));
  console.log('  stub length          ', JSON.stringify(j.false.stub_len), ' same lane', JSON.stringify(j.false.same_lane));
  console.log(`MISSED ${j.missed.n} (${j.missed.per_frame.toFixed(2)} a frame)`);
  console.log('  kind x cause         ', JSON.stringify(j.missed.by_kind));
  console.log('  marked near (3 m)    ', JSON.stringify(j.missed.marked), ' hits', JSON.stringify(j.true.marked_hits));
  for (const side of ['merge', 'split']) {
    const d = j.separability[side];
    console.log(`  ${side}: n ${d.n} hit ${d.hit}  AUC flag ${f3(d.auc_flag)} flag1 ${f3(d.auc_flag1)} type ${f3(d.auc_type)} p2 ${f3(d.auc_p2)}  marked hits/false: flag ${f3(d.marked_flag.share_of_hits)}/${f3(d.marked_flag.share_of_false)} flag1 ${f3(d.marked_flag1.share_of_hits)}/${f3(d.marked_flag1.share_of_false)} type ${f3(d.marked_type.share_of_hits)}/${f3(d.marked_type.share_of_false)}`);
  }
  if (j.variants) {
    console.log('variant            drop/fr  topo F1 (diff, 95 %)             junction F1 (diff, 95 %)          junc P    junc R    topo P    topo R    lanes found');
    for (const [k, v] of Object.entries(j.variants)) {
      const n = v.numbers, c = (m) => `${f3(n[m].a)} (${sg(n[m].diff)}, ${sg(n[m].lo)} .. ${sg(n[m].hi)})`;
      console.log(k.padEnd(20), v.dropped_per_frame.toFixed(2).padStart(5), ' ', c('topo_F1'), ' ', c('junction_F1'), ' ', f3(n.junction_P.a), '  ', f3(n.junction_R.a), '  ', f3(n.topo_P.a), '  ', f3(n.topo_R.a), '  ', `${f3(n.lanes_found.a)} (${sg(n.lanes_found.diff)})`);
    }
  }
}
