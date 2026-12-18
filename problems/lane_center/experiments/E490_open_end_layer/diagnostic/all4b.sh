#!/bin/bash
# the fourth pass on the networks whose topo gain the junction guard stopped (E481: the close-token step in the training forward; E487: the bundle), lowest priority
for r in E481.geo_s0 E487.all_s0 E481.geo_s1; do
  bash /mnt/c/Linux/auto-research/temp/bu_junctions/run4.sh ${r}_pass4 $r --boot 300 > /dev/null 2>&1
  echo "$r done $(date +%H:%M:%S) $(tail -n 1 /mnt/c/Linux/auto-research/temp/bu_junctions/out/${r}_pass4.log)"
done
