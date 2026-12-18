// usage: node tax.js : the taxonomy of the first pass per run, a frame's counts and shares
const fs = require('fs');
const dir = __dirname.replace(/\\/g, '/') + '/out/';   // the outputs kept beside this script (it ran from temp/bu_junctions of the main checkout)
const runs = ['E477.forkall_s0', 'E477.forkall_s1', 'E479.a_s0', 'E479.a_s1'];
const sum = (o) => Object.values(o || {}).reduce((a, b) => a + (typeof b === 'number' ? b : sum(b)), 0);
const rows = [];
for (const run of runs) {
  const p = dir + run + '.json';
  if (!fs.existsSync(p)) continue;
  const j = JSON.parse(fs.readFileSync(p, 'utf8'));
  const F = j.false, M = j.missed, n = j.frames;
  const same = ['topo_F1', 'junction_F1', 'junction_P', 'junction_R', 'lanes_found', 'F1@1.0', 'dup_frac', 'vert100_dp'].every(m => Math.abs(j.scorer[m] - j.record[m]) < 5e-7);
  const st = (k) => sum(F.by_structure[k]) / F.n, rel = (k) => sum(F.relation_structure[k]) / F.n;
  const kind = (k) => sum(F.by_kind[k]) / F.n;
  const cause = (c) => (sum(Object.values(M.by_kind).map(o => o[c] || 0))) / M.n;
  const mk = Object.values(M.marked).reduce((a, o) => a + o.flag_near, 0) / M.n;
  rows.push({ run, same, deliv: j.delivered.per_frame, tru: j.true.per_frame, fal: F.per_frame, mis: M.per_frame, merge: kind('merge'), split: kind('split'),
    stub_on: st('stub_on'), stub_off: st('stub_off'), l2l: st('lane_to_lane'), bubble: st('bubble'), off: st('off_lane'), stub3: F.stub_len.under_3m / F.n,
    none_near: rel('none_near'), displaced: rel('displaced'), dbl: rel('double'),
    m_split: sum(M.by_kind.split) / M.n, m_cov: cause('arms_covered'), m_dis: cause('displaced'), m_one: cause('one_arm_missing'), m_more: cause('more_arms_missing'), m_marked: mk,
    hit_marked: j.true.marked_hits.flag_near / j.true.marked_hits.n,
    auc_m_flag: j.separability.merge.auc_flag, auc_m_type: j.separability.merge.auc_type, auc_m_p2: j.separability.merge.auc_p2, auc_s_flag: j.separability.split.auc_flag, auc_s_p2: j.separability.split.auc_p2,
    mh: j.separability.merge.marked_flag1.share_of_hits, mf: j.separability.merge.marked_flag1.share_of_false });
}
const keys = Object.keys(rows[0]).filter(k => k !== 'run');
console.log('field'.padEnd(12) + rows.map(r => r.run.padStart(17)).join(''));
for (const k of keys) console.log(k.padEnd(12) + rows.map(r => (typeof r[k] === 'number' ? r[k].toFixed(3) : String(r[k])).padStart(17)).join(''));
