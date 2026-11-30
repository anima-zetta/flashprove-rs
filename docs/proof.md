# How the proof works

Read top down: the whole model, then one segment, then one op, then the shared building blocks at
the bottom. Every function used is defined somewhere in this file.

```
COMMIT(weights)  -> roots                     // offline, once per model
PROVE(spec, trace, roots) -> proof
VERIFY(spec, roots, proof) -> accept | reject
```

---

# Level 1: the whole model

```
PROVE(spec, trace, roots)
  segments = SPLIT_OP_GRAPH(spec)               // deterministic from the spec alone
  for each segment, in parallel:
    bundle[s] = PROVE_SEGMENT(segments[s], trace, weights)
  links = LINK_SCHEDULE(segments)               // every cell a later segment copies
  for each link: OPEN_ON_BOTH_SIDES(link)
  return proof(segments, bundles, window, bounds, head)
```

```
VERIFY(spec, roots, proof)
  check every weight root in the proof == the pre-shared root      // binds the real model
  check the segment split == SPLIT_OP_GRAPH(spec)
  for each segment, in parallel:
    ok[s] = VERIFY_SEGMENT(segments[s], bundle[s], roots)
  check every link: both sides open to the same value
  check the head: every shard <= max, the token's shard == max
  accept
```

```
COMMIT(weights)                                 // offline
  for each tensor: roots[tensor] = COMMIT_TABLE(tensor.values)
  return roots
```

## SPLIT_OP_GRAPH

A segment is a group of cells plus the ops that write them. Both sides run the same function on the
same spec, so they agree on ownership without talking.

```
SPLIT_OP_GRAPH(spec)                            // MAX_CELLS = --segments (40 by default)
  segments = []
  cur = []
  for op in spec.ops:                           // spec order
    if op writes a cell in spec.head and cur is not empty:
      segments.append(cur); cur = []            // a logits shard always starts a segment,
                                                // so its huge tables are never stacked with others
    for cell in op.outputs:
      if cell not seen before: cur.append(cell)
    if len(cur) >= MAX_CELLS:
      segments.append(cur); cur = []
  if cur not empty: segments.append(cur)
  segments[0] += every cell in spec.cells that no op writes     // model inputs
  return segments
```

## LINK_SCHEDULE

An op may read a cell that an earlier segment owns. Opening the earlier segment's root for that
value would work, but the earlier segment would have to keep its table alive; instead the cell is
**copied** into the receiving segment, and the two copies are tied by one evaluation at a public
point.

```
LINK_SCHEDULE(segments)
  links = []
  for to, ops in enumerate(segments):
    for op in ops:
      for cell in op.inputs + op.outputs:       // everything the op touches
        if cell is not owned by `to`:
          from = the segment that owns it
          links.append({from: from, to: to, cell: cell})     // once per (to, cell)
  return links
```

## OPEN_ON_BOTH_SIDES

```
OPEN_ON_BOTH_SIDES(link)
  m     = log2(padded size of the cell)
  point = TRANSCRIPT(link.to, link.cell, m)     // public: no prover input at all
  the owner segment records:  CLAIM(owner, cell, point, v)
  the receiver segment records: CLAIM(receiver, cell copy, point, v)
  // VERIFY: both segments' claim lists are looked up at `point` and must agree
```

The sender records the opening when it is proved; the receiver's copy is a cell in its own table,
so its opening costs nothing extra.

## Public inputs

Carried in the proof file, and checked by the verifier:

```
window        the 64 token ids the prover ran
bounds        the value ranges of the public tables (silu, exp, sign, digits, rope)
head_token    the token the argmax claim is about
head_max      the value it ties with
output_pos    which logits row the argmax is read from
```

The head *cells* themselves are named by the spec (`spec.head`), not by the proof.

---

# Level 2: one segment

```
PROVE_SEGMENT(cells, ops, weights)
  seg = SEAL(cells)                             // all cells stacked into one table
  tr  = TRANSCRIPT(seg.root)                    // every challenge comes from here
  for op in ops:                                // spec order, always the same order
    PROVE_OP(op, seg, weights, tr)
  proof = WHIR_PROVE(seg, tr)                   // ONE proof covering everything above
  return (seg.root, claims, weight_proofs, proof)
```

```
VERIFY_SEGMENT(ops, bundle, roots)
  tr = TRANSCRIPT(bundle.root)
  for op in ops:
    VERIFY_OP(op, bundle, tr)                   // mirror of PROVE_OP
  check the weight roots the ops opened == roots
  return WHIR_VERIFY(bundle.root, claims, bundle.proof)
```

```
PROVE_OP(op, seg, weights, tr)                  // the dispatcher
  switch op.kind:
    matmul     -> CLAIM_MATMUL      (opens the weight's own committed root)
    add        -> CLAIM_ADD
    mul        -> CLAIM_MUL
    norm       -> CLAIM_NORM
    scores     -> CLAIM_SCORES
    softmax    -> CLAIM_SOFTMAX
    weighted_v -> CLAIM_WEIGHTED_V
    silu, exp  -> CLAIM_LOOKUP
    gather     -> CLAIM_GATHER
    moe_combine-> CLAIM_SCATTER_ADD
    top_k      -> CLAIM_TOPK
    embed      -> CLAIM_EMBED
    reshape    -> nothing                       // same data, re-indexed
```

```
VERIFY_OP(op, bundle, tr)                       // one arm per kind, mirroring the above
  re-absorb the same cell ids and roots into `tr`
  derive the same points
  read the prover's claimed values out of the bundle
  check the arithmetic relations between them
  remember the point evaluations in the claim list     <- WHIR_VERIFY checks them all at once
```

---

# Level 3: the per-op claims

Every claim below is stated the same way: `CLAIM(seg, cell, point, value)` — "this table, read at
this point, is this value". The verifier does not check it now; it remembers it and checks the whole
set in one WHIR opening at the end of the segment.

## matmul

```
CLAIM_MATMUL(seg, W, x, y)                      // y = W·x  (outs x cols, batch)
  r = SAMPLE(tr, log2(outs))                    // random point on the output axis
  s = SAMPLE(tr, log2(batch))                   // random point on the batch axis
  SUMCHECK over the contraction axis            // the whole rectangle, in log rounds
  a = last challenge                            // random point on the contraction axis
  CLAIM(seg,    y, (r, s), v_y)
  CLAIM(weight, W, (r, a), v_w)
  CLAIM(seg,    x, (a, s), v_x)
  // and v_y == v_w · v_x
```

## add, mul

```
CLAIM_ADD(seg, out, inputs)                     // elementwise out = a + b + ...
  h = SAMPLE_VECTOR(tr, n)                      // one random weight per entry
  CLAIM(seg, out, h, <h,out>)
  CLAIM(seg, a,   h, <h,a>)
  CLAIM(seg, b,   h, <h,b>)
  // <h,out> == <h,a> + <h,b>

CLAIM_MUL(seg, out, a, b)                       // elementwise out = a*b
  h = SAMPLE_VECTOR(tr, n)
  SUMCHECK over the entries                     // <h, a∘b> -> evaluations of a and b
  CLAIM(seg, out, point, value)
```

## norm (one claim per row)

```
CLAIM_NORM(seg, x, gamma, out)                  // out = requant(inv * x * gamma, 14)
  xr = a cell holding a copy of this row of x
  ss = CLAIM_SUM_SQUARES(xr)                    // Σ x², a sumcheck over the row
  CLAIM_MUL(h = xr ⊙ gamma)
  CLAIM_EQ_PUBLIC(gamma_copy, public gamma)     // the copy is the weight, not prover-chosen
  // inv is not claimed: the verifier derives inv = 2^14 / sqrt(ss/hidden)
  CLAIM(inv·h) at one random point              // point pair, both sides
  CLAIM_REQUANT(y -> ob)                        // the rounding step
  TIE(xr == x's row), TIE(out == ob)            // block openings at one point
```

## scores, weighted_v

```
CLAIM_SCORES(seg, q, k, out)                    // per head: out[l][t] = q[l]·k[t]·inv_scale
  for each head: CLAIM_MATMUL over (query x key), summed over head_dim

CLAIM_WEIGHTED_V(seg, w, v, out)                // per head: out[l] = Σ_t w[l][t]·v[t]
  the same shape, summed over the key axis
```

## softmax (one claim per token and head)

```
CLAIM_SOFTMAX(seg, s, out)
  CLAIM_LOOKUP(d = scores - max, e = exp, exp_table)   // whole op, against the public table
  for each (token, head):
    CLAIM_ROW_MAX over the causal prefix        // the max is the row's max, not a choice
    s_masked = <mask, e>                        // linear claim using the causal mask
    // inv is derived by the verifier from s_masked, not claimed
    CLAIM_MUL(probs = e ⊙ inv)
    CLAIM_REQUANT(probs -> nrm)
```

## gather, moe_combine, top_k

```
CLAIM_GATHER(seg, src, choice, out, e)          // out[r] = src[i] for positions i that chose e
  rows = the positions i where the mask row has a 1 in column e   // public index list
  CLAIM_SELECTION(choice, e, rows)              // the mask's ones are exactly that list
  CLAIM_ROWS(out, rows, src)                    // one random functional on both sides:
                                                // <h,out> == <h restricted to rows, src>
  return rows

CLAIM_SCATTER_ADD(seg, out, terms, rows)        // out[rows[r]] += term[e][r]
  CLAIM_ROWS(out, rows, term) in reverse, then a linear claim for the sum over experts

CLAIM_TOPK(seg, logits, choice)
  per row: CLAIM_SIGN over the routing delta    // every non-selected expert below the
                                                // selected minimum (public sign table)
  CLAIM_SELECTION: exactly k ones per row
```

## embed

```
CLAIM_EMBED(seg, window, W, emb)
  r = SAMPLE(tr, log2(hidden))
  for each position t:
    point = derive(t, window[t], r)             // token row + hidden point, Boolean-extended
    CLAIM(weight W, point, v_t)                 // the table's row
    CLAIM(seg, emb, point, v_t)                 // the activation equals it
```

## head (argmax), one per logits shard

```
CLAIM_HEAD(seg, shard, row, token, max)
  CLAIM_LOOKUP: sign(max - x) = 1 for every column      // nothing above the max
  CLAIM: Σ ones == width                                // no column skipped
  if this shard holds `token`:
    CLAIM(shard, point of that column, max)             // exactly equal, not just <=
```

---

# Level 4: the building blocks

## SEAL / COMMIT_TABLE — what a commitment is

```
COMMIT_TABLE(values)                            // values: n int32, padded to 2^m
  t        = pad_to_power_of_two(values)        // zero fill
  codeword = REED_SOLOMON(t, rate = 1/2)        // length 2^(m+1), a code with distance
  root     = MERKLE_ROOT(codeword)              // BLAKE3 over the codeword
  return (root, m)

SEAL(cells)                                     // many cells -> one table
  append every cell's values to one flat vector (each cell keeps its own power-of-two height)
  return COMMIT_TABLE(that vector) + a map  name -> (offset, height, width)
```

Because the code has distance, a root pins the whole table: two different tables cannot share a
root, and any single wrong value is caught by the queries.

## CLAIM — a point evaluation

```
CLAIM(seg, cell, point, value)
  record (cell, point, value) in the claim list
  // the verifier checks the whole list at once, at the end of the segment
  // `point` may be a tuple (row point, column point) or a single flat point

MLE(cell, point)                                // the multilinear extension of the table,
                                                // read at a random point
```

## TIE — "these n values are a copy of that row"

```
TIE(cellA, offsetA, cellB, offsetB, n)          // block equality inside one stacked table
  h = SAMPLE_VECTOR(tr, n)
  CLAIM linear functional h over [offsetA .. offsetA+n)
  CLAIM the same functional over [offsetB .. offsetB+n)
  // the verifier checks the two functional values are equal
```

## CLAIM_ROWS — "these rows came from those rows"

```
CLAIM_ROWS(dest, src, rows)                     // dest[r] == src[rows[r]] for every r
  h = SAMPLE_VECTOR(tr, dest.size)              // random weights over the whole cell
  CLAIM: <h, dest> == <h, src restricted to `rows`>
  // `rows` is public data, so the verifier builds the right-hand side itself
```

## CLAIM_EQ_PUBLIC — "this cell is that public vector"

```
CLAIM_EQ_PUBLIC(cell, public_values)
  point = SAMPLE(tr, log2(len(public_values)))
  CLAIM(cell, point, value)
  // the verifier evaluates the public vector at the same point itself and compares
```

## TRANSCRIPT — where the randomness comes from

```
TRANSCRIPT(root)
  absorb the segment root
  then, in a fixed order: cell ids, weight roots, sample values
  SAMPLE(n) / SAMPLE_VECTOR(n)                  // deterministic from everything absorbed so far
```

Prover and verifier absorb the same things in the same order, so they derive the same points. That
ordering is what Fiat–Shamir means here.

## SUMCHECK

```
SUMCHECK(sum over a hypercube)
  round 1: send the partial sums along one axis
  round i: sample a challenge, fold the remaining sum into it, send the next partial sums
  after log(n) rounds: one point evaluation of the summed function
```

Used by `CLAIM_MATMUL` (over the contraction axis), `CLAIM_MUL`, `CLAIM_NORM` (sum of squares) and
`CLAIM_LOOKUP` (the rational identity).

## CLAIM_SUM_SQUARES

```
CLAIM_SUM_SQUARES(row)                          // Σ_i row[i]²
  SUMCHECK over the row's hypercube
  CLAIM the final value against a point evaluation of the row
  // the verifier now holds the sum, so it can derive the norm's reciprocal itself
```

## CLAIM_ROW_MAX

```
CLAIM_ROW_MAX(row, prefix, max, tstar)
  CLAIM_SIGN: every row[i] - max <= 0 for i <= prefix   // sign lookup on the difference
  CLAIM: Σ 1[row[i] > max] == 0                         // the lookup's counts sum to zero
  CLAIM: row[tstar] == max at a Boolean point           // and the bound is achieved
  // upper bound + achieved  =>  it is the maximum; `max` stops being prover-chosen
```

## CLAIM_SIGN

```
CLAIM_SIGN(delta)                               // one row of differences
  CLAIM_LOOKUP(delta, sign_table)              // sign(delta) is in the public table, so the
                                               // sign is not chosen: counts must agree
```

## CLAIM_LOOKUP — LogUp

```
CLAIM_LOOKUP(input, output, table)              // every (x, f(x)) pair must be a row of `table`
  gamma = SAMPLE(tr)
  count_in[x]  = how many times x appears
  count_out[t] = how many times t is used
  CLAIM the multiplicity cell (public per table row)
  CLAIM the input side
  SUMCHECK: Σ_x count_in[x]/(gamma + x + gamma²·f(x))
         == Σ_t count_out[t]/(gamma + t + gamma²·f(t))
```

One random `gamma` turns "same multiset of pairs" into one identity; the table's own counts are
public, so the verifier rebuilds its half.

## CLAIM_DECOMP — range checks

```
CLAIM_DECOMP(cell, k)                           // every value inside [0, 2^k)
  split each value into base-2^d digits
  CLAIM_LOOKUP(digits, digit_table)             // each digit is a row of the public table
  CLAIM_ADD: the digits recombine to the value
```

## CLAIM_REQUANT — the rounding step

```
CLAIM_REQUANT(seg, x, out, k)                   // out = round_half_away(x / 2^k)
  s      = (x < 0)                              // boolean: s⊙s = s
  sx     = s ⊙ x
  sout   = s ⊙ out
  abs_x  = x - 2·sx                             // linear
  abs_out= out - 2·sout                         // linear
  rem    = abs_x - 2^k·abs_out + 2^(k-1)        // linear, and rem ∈ [0, 2^k)
  CLAIM_DECOMP(rem, k)
  CLAIM_DECOMP(x)                               // x inside the signed digit range
```

## CLAIM_SELECTION — a 0/1 mask is exactly a list

```
CLAIM_SELECTION(mask_cell, e, rows)
  CLAIM: Σ over the listed positions of the mask column == number listed
  CLAIM: Σ over the whole column of the mask         == row count
  // together: no extra one, no missing one
```

## WHIR_PROVE / WHIR_VERIFY — opening everything at once

```
WHIR_PROVE(seg, tr)
  codeword = REED_SOLOMON(seg.values, rate = 1/2)
  tree     = MERKLE(codeword)
  repeat folding rounds:
    alpha = SAMPLE(tr)
    fold the codeword in half, commit the folded one
  answer the verifier's queries with Merkle paths, after proof-of-work
  return proof
```

```
WHIR_VERIFY(root, claims, proof)
  for each folding round:
    check the folded commitment is the fold of the previous one
    (spot-checked by Merkle paths at the queried positions)
  combine all claims into one value with SAMPLE_VECTOR(tr)   // batch the whole list
  check the final codeword evaluates as required at the queried points
  check the proof-of-work was done
  return accept | reject
```

Verifier cost: `O(log n)` per claim plus one WHIR check per segment — a handful of Merkle paths,
never the table.

---

## Soundness, in three lines

- A wrong cell value changes some claimed evaluation, so the WHIR check fails.
- A wrong weight cannot pass: the proof opens against the pre-shared roots.
- Every challenge is fixed by the transcript, so the prover cannot choose the points after seeing
  them.
