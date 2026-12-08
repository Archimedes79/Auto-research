# 4. Experiments done, very short

The champion's recipe was chosen before the move to this research system (decision D120, cards E372 and E373 in tag `v1`). In the system:

Table: The experiments of the research system on this problem. VAL, 873 frames, two seeds; the score is topo F1.

| experiment | idea | result | verdict |
|---|---|---|---|
| E396 | measure the champion in the new system (stored weights) | the numbers of the old cards to the last digit | measured |
| E397 | keep a node at a `none` probability below 0.5 instead of 0.6 | -0.0026, inside the band of 0.010 | TIE, the champion's value stays |
| E398 | train the champion's two stages again and compare | {{pooled_diff}}, inside the band; seed 0 equals the champion bit for bit | {{verdict}} |
