# 2. The system: architecture and description

The drawing above is the current champion (`E396.champ`), drawn from the code; a box names the file that holds it.

| stage | what happens | learned? |
|---|---|---|
| 1 Foundation | six cameras and one radar scan give a bird's-eye-view feature map (39 channels, 200 x 200 cells of 0.5 m) from GaussianCaR | frozen, features cached |
| 2 Lane head B' | a feature pyramid and a node head: one candidate node per 2 m cell with existence, position, heading and type flags; a soft Matrix-NMS layer thins close nodes | pyramid frozen; node head trained in stage 2 |
| 3 Tokens | the 512 candidates with the largest existence become tokens | named hard step (budget) |
| 4 Token head | three self-attention layers with a relative-geometry bias and an allowed-pair gate; per source one softmax over successors plus a `none` slot, for short (up to 8 m) and long links; a seven-way node-type softmax | learned; the gate is a named hard step |
| 5 Read-out | a link is kept at probability 0.3 (short) or 0.2 (long), a node when its `none` probability is below 0.6 | named thresholds |

The output is a graph of lane centre-lines in the frame of the car: nodes, directed links and node types.

**What is a rule and what is learned.** The delivered path has four named hard steps (the top-512 budget, the allowed-pair gate, the link
thresholds, the node threshold) and two frozen parts (GaussianCaR, the pyramid of B'). Everything else is learned through differentiable
steps.

**Training.** Stage 1 trains the token head alone on cached tokens of the frozen B' (12,000 steps, batch 8, learning rate 0.001): a
likelihood of the true successors (or `none`) per source, a node-type cross-entropy and the handle scales of the connector curves; sources
without a successor weigh 0.25. Stage 2 runs B' live and trains the head and B''s node head together (3,000 steps, learning rate 0.0001):
the same token loss plus B''s own node loss with weight 1.0.

**Size and time.** 2.323 M parameters on the path from the cached features to the graph. The time per frame is in chapter 5.
