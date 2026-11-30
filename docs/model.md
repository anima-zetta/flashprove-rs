# One OLMoE layer

Repeated 16 times (`layer.0.*` … `layer.15.*`); the reduced dev config repeats it once.
Before the layers: `x = embed(tokens)`. After them: `final_norm`, then the `lm_head` shards and an
argmax.

All values are `int32`; every op ends with a rescale (`requant`).

```
norm_in      = norm(x, input_layernorm)
q, k, v      = matmul(norm_in, {q,k,v}_proj)
q, k         = norm(q, q_norm), norm(k, k_norm)
q, k, v      = reshape into 16 heads x 128
q, k         = rope(q), rope(k)
scores       = q · k per head            (scores)
weights      = softmax(scores, causal)   (causal_softmax)
attn_heads   = weights · v per head      (weighted_v)
attn         = reshape, concat heads
attn_out     = matmul(attn, o_proj)
residual_1   = x + attn_out              (add)
norm_moe     = norm(residual_1, post_attention_layernorm)
logits       = matmul(norm_moe, router)  (64 x 64)
choice       = top_k(logits, 8)
for e in 64 experts:                     (8 of them see real rows)
    inp  = gather(norm_moe, e)
    g    = matmul(inp, gate_proj)        (rows x 1024)
    u    = matmul(inp, up_proj)          (rows x 1024)
    a    = silu(g)
    h    = mul(a, u)
    d    = matmul(h, down_proj)          (rows x 2048)
moe          = moe_combine(choice, all d)
residual_2   = residual_1 + moe          (add)
```

---

## requant  (used by every op below)

```
REQUANT(x, k)                       // divide by 2^k, rounding half away from zero
  half = 2^(k-1)
  if x >= 0:  out = (x + half) / 2^k
  else:       out = -((-x + half) / 2^k)
  return out
```

## embed

```
EMBED(tokens, table)                // tokens: L ids,  table: V x 2048 int8
  for i = 0 .. L-1
    out[i] = table[tokens[i]]       // copy the whole 2048-number row
  return out                        // L x 2048
```

## norm

```
NORM(x, gamma)                      // x: rows x 2048,  gamma: 2048
  for i = 0 .. rows-1               // one token per row
    sum_sq = 0
    for j = 0 .. 2047
      sum_sq = sum_sq + x[i][j] * x[i][j]
    root = sqrt(sum_sq / 2048 + 1)
    inv  = 2^14 / root              // 1/root in 14-bit fixed point, integer division
    for j = 0 .. 2047
      out[i][j] = requant(x[i][j] * gamma[j] * inv, 14)
  return out                        // same shape as x
```

## matmul

```
MATMUL(x, W, shift)                 // x: rows x cols,  W: outs x cols (int8)
  for i = 0 .. rows-1               // one input row
    for o = 0 .. outs-1             // one weight row = one output feature
      acc = 0
      for c = 0 .. cols-1
        acc = acc + x[i][c] * W[o][c]
      out[i][o] = requant(acc, shift)
  return out                        // rows x outs
```

## reshape

```
RESHAPE_HEADS(x, heads, head_dim)   // x: L x (heads*head_dim), flat
  for l = 0 .. L-1
    for h = 0 .. heads-1
      for d = 0 .. head_dim-1
        out[l][h][d] = x[l][h*head_dim + d]     // index arithmetic only
  return out                        // L x heads x head_dim
```

```
RESHAPE_FLAT(x, heads, head_dim)    // the inverse, for concat heads
  for l = 0 .. L-1
    for h = 0 .. heads-1
      for d = 0 .. head_dim-1
        out[l][h*head_dim + d] = x[l][h][d]
  return out                        // L x (heads*head_dim)
```

## rope

```
ROPE(x, cos, sin)                   // x: L x heads x head_dim
                                    // cos/sin: L x (head_dim/2), 15-bit fixed point
  for p = 0 .. L-1                  // position
    for h = 0 .. heads-1
      for j = 0 .. head_dim/2-1     // adjacent pair (2j, 2j+1)
        e = x[p][h][2j]
        o = x[p][h][2j+1]
        out[p][h][2j]   = requant(e*cos[p][j] - o*sin[p][j], 15)
        out[p][h][2j+1] = requant(e*sin[p][j] + o*cos[p][j], 15)
  return out
```

## scores

```
SCORES(q, k, inv_scale, shift)      // q, k: L x heads x head_dim
  for l = 0 .. L-1                  // query token
    for h = 0 .. heads-1
      for t = 0 .. L-1              // key token
        acc = 0
        for d = 0 .. head_dim-1
          acc = acc + q[l][h][d] * k[t][h][d]
        out[l][h*L + t] = requant(acc * inv_scale, shift)   // inv_scale ~ 2^shift / sqrt(head_dim)
  return out                        // L x (heads*L): all heads side by side
```

## causal_softmax

```
SOFTMAX(s)                          // s: L x heads x L, already scaled
  for l = 0 .. L-1
    for h = 0 .. heads-1
      m = -inf
      for t = 0 .. l                 // causal: only keys up to this token
        m = max(m, s[l][h][t])
      total = 0
      for t = 0 .. L-1
        if t <= l: e[t] = exp_table[clamp(s[l][h][t] - m, -32768, 0)]
        else:      e[t] = 0          // masked future
        total = total + e[t]
      inv = 2^14 / total
      for t = 0 .. L-1
        out[l][h][t] = requant(e[t] * inv, 14)
  return out                        // rows sum to 2^0, future entries are 0
```

## weighted_v

```
WEIGHTED_V(w, v)                    // w: L x heads x L,  v: L x heads x head_dim
  for l = 0 .. L-1
    for h = 0 .. heads-1
      for d = 0 .. head_dim-1
        acc = 0
        for t = 0 .. L-1
          acc = acc + w[l][h][t] * v[t][h][d]
        out[l][h][d] = requant(acc, 15)
  return out                        // L x heads x head_dim
```

## add

```
ADD(a, b, shift)                    // a, b: same shape
  for i = 0 .. rows-1
    for j = 0 .. cols-1
      out[i][j] = requant(a[i][j] + b[i][j], shift)
  return out
```

## top_k

```
TOP_K(logits, k)                    // logits: L x E
  for i = 0 .. L-1
    order = experts sorted by logits[i][e], largest first
    for e = 0 .. E-1
      choice[i][e] = 1 if e is in order[0 .. k-1] else 0
  return choice                     // L x E, eight 1s per row; logits unchanged
```

## gather

```
GATHER(x, choice, e)                // x: L x hidden,  choice: L x E
  rows = [ i for i in 0 .. L-1 where choice[i][e] == 1 ]
  n = next_power_of_two(max(1, len(rows)))
  out = zeros(n, hidden)
  for r = 0 .. len(rows)-1
    out[r] = x[rows[r]]             // copy the whole row
  return out                        // n x hidden, unused rows are zero
```

## silu

```
SILU(x)                             // elementwise, table lookup
  for every element v
    out = silu_table[v]             // precomputed round(v * sigmoid(v)), with an offset
  return out                        // same shape as x
```

## mul

```
MUL(a, b, shift)                    // a, b: same shape, elementwise
  for i = 0 .. rows-1
    for j = 0 .. cols-1
      out[i][j] = requant(a[i][j] * b[i][j], shift)
  return out
```

## moe_combine

```
MOE_COMBINE(choice, d)              // d[e]: n_e x hidden output of expert e
  out = zeros(L, hidden)
  for e = 0 .. E-1
    rows = [ i for i in 0 .. L-1 where choice[i][e] == 1 ]
    for r = 0 .. len(rows)-1
      out[rows[r]] = out[rows[r]] + d[e][r]      // add back at the original position
  return out                        // L x hidden
```
