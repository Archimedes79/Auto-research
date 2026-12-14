#!/usr/bin/env bash
# A quick end-to-end run of the lane champion's recipe on nuScenes v1.0-mini, shortened to 300 training steps.
# The score means nothing; it shows that every step runs on this machine. README.md of this folder.
#
#   bash problems/lane_center/reproduce/mini.sh <nuScenes mini folder> <new work folder> <GaussianCaR clone> <nuscenes_map.ckpt>
#
# Everything it makes lies in the work folder: data, runs, a machine file and a scratch clone of this repository (the research system commits
# and tags there; nothing is pushed). Run it when no other job uses the GPU. PY names the gcar interpreter if it is not at the default place.
set -euo pipefail
[ $# -eq 4 ] || { sed -n '2,9p' "$0"; exit 2; }

NUSC=$(realpath -e "$1")
WORK=$(realpath -m "$2")
export GCAR_REPO=$(realpath -e "$3")
export GCAR_WEIGHTS=$(realpath -e "$4")
PY=${PY:-$HOME/miniconda3/envs/gcar/bin/python}
REPO=$(cd "$(dirname "$0")/../../.." && pwd)

[ -d "$NUSC/v1.0-mini" ] || { echo "$NUSC holds no v1.0-mini" >&2; exit 2; }
[ ! -e "$WORK/repo" ] || { echo "$WORK/repo exists: give a new work folder" >&2; exit 2; }

mkdir -p "$WORK/data" "$WORK/runs"
[ -e "$WORK/data/nuscenes" ] || ln -s "$NUSC" "$WORK/data/nuscenes"
git clone -q "$REPO" "$WORK/repo"
git -C "$WORK/repo" config user.name reproduce
git -C "$WORK/repo" config user.email reproduce@localhost

export RESEARCH_MACHINE="$WORK/machine.json"
cd "$WORK/repo/autoresearch"
[ -e "$RESEARCH_MACHINE" ] || "$PY" -m research machine init --data "$WORK/data" --runs "$WORK/runs" --python "gcar=$PY" --gpu-slots 1

echo "== 1/4 lane ground truth"
(cd "$WORK/repo" && "$PY" -m GtGenerator generate-lane "$WORK/data/nuscenes" --rig lane_center --set small --workers 4)

echo "== 2/4 features and inputs"
"$PY" -m research py lane_center -m lane_center.reproduce.mini_inputs

echo "== 3/4 token cache"
for split in train val; do
  "$PY" -m research py lane_center -m lane_center.net.prep.lane_tokcache build --run runs/e292_a_s0 --split "$split" --K 512
done

echo "== 4/4 training, prediction, score"
card=$("$PY" -m research new lane_center mini "reproduce: the champion recipe on nuScenes mini" | tail -1)
[ -d "$card" ] || card=$(ls -d "$WORK"/repo/problems/lane_center/experiments/E*_mini | tail -1)
id=$(basename "$card"); id=${id%%_*}
cat > "$card/experiment.md" <<EOF
# $id reproduce on nuScenes mini

\`\`\`json card
{
 "id": "$id",
 "title": "reproduce: the champion recipe on nuScenes mini",
 "question": "does every step of the champion recipe run on nuScenes mini?",
 "hypothesis": "every step runs; the score means nothing (2 VAL sequences, 300 steps)",
 "kind": "measure",
 "seeds": [0],
 "steps": ["stage2", "predict", "evaluate"],
 "kill": [],
 "arms": {"mini": {"set": {"stage2": {"steps": 300, "workers": 2}}}}
}
\`\`\`
EOF
"$PY" -m research check lane_center "$id"
"$PY" -m research start lane_center "$id"

run="$id.mini_s0"
while :; do
  sleep 30
  state=$("$PY" -m research status lane_center "$id" | awk -v r="$run" '$1 == r {print $2}')
  case "$state" in ok|failed|stopped|killed) break ;; esac
done
"$PY" -m research status lane_center "$id"
[ "$state" = ok ] || { echo "the run ended '$state': its logs are in $WORK/runs/lane_center/$run" >&2; exit 1; }
find "$WORK" -name result.json -path "*$run*" -exec grep -E '"(value|frames|scenes)"' {} +
echo "done: every step ran. The work folder $WORK can be removed."
