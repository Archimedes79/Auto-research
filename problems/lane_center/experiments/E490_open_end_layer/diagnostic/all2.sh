#!/bin/bash
# the four stored networks one after another (one process at a time, lowest priority)
for r in E477.forkall_s0 E479.a_s0 E477.forkall_s1 E479.a_s1; do
  bash /mnt/c/Linux/auto-research/temp/bu_junctions/run2.sh ${r}_pass2 $r --boot 300 > /dev/null 2>&1
  echo "$r done $(date +%H:%M:%S) $(tail -n 1 /mnt/c/Linux/auto-research/temp/bu_junctions/out/${r}_pass2.log)"
done
