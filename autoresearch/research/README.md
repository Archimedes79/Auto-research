# research - the core of autoresearch

An agent asks a question as an experiment card: arms as settings of the problem's base config, seeds, the rule that decides. The core
freezes card and code in one git snapshot, runs every arm and seed from it, and lets code decide the verdict (KEEP, CUT, TIE,
INCONCLUSIVE, INVALID) from the stored numbers, not the agent. A KEEP that a reviewer accepts becomes the problem's champion.

## Use
From `autoresearch/` under WSL:
```
python3 -m research new toy width "does a wider network find the disc better?"   # then fill experiments/E001_width/experiment.md
python3 -m research check toy E1                    # what start would refuse
python3 -m research start toy E1                    # the snapshot, one worker per run
python3 -m research status toy                      # the state of every run
python3 -m research judge toy E1 --write            # the verdict, committed with the records
python3 -m research review toy E1 a --verdict accept --report review.md --by ar-critic
python3 -m research adopt toy E1 a                  # the accepted arm becomes the champion
```
`python3 -m research --help` lists every verb, `<verb> --help` its options. After a change of a problem's code: `research tests <p>`.

## More
- The rules: `../METHOD.md`. A new problem: `../EXTENDING.md`.
- Every verb, the files a problem writes, the records, what the code guarantees, the machine file: `REFERENCE.md`.
- How a part does it: its module's docstring.
