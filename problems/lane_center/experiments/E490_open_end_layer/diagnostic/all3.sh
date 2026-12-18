#!/bin/bash
# the third pass (the choice of the link that stays) on seed 0 of both networks, one process at a time, lowest priority
for r in E477.forkall_s0 E479.a_s0; do
  bash /mnt/c/Linux/auto-research/temp/bu_junctions/run3.sh ${r}_pass3 $r --boot 300 > /dev/null 2>&1
  echo "$r done $(date +%H:%M:%S) $(tail -n 1 /mnt/c/Linux/auto-research/temp/bu_junctions/out/${r}_pass3.log)"
done
