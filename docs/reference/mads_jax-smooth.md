# Smooth stand-ins: `mads_jax.smooth`

Named smooth versions of discrete operations, cuts and guards.

Named smooth stand-ins for discrete operations, exact mode, and named gradient cuts.

Families, each in its own module, and the question that picks among them:

- floors and bounds (`floors`): must the value stay non-negative, and must it be
  exact away from zero?
- minimum and maximum (`minmax`): must the cap never be exceeded, and are the
  inputs on different scales?
- steps (`steps`): how much gradient is needed far from the threshold, and what
  noise model fits?
- magnitude, sign, rounding (`shapes`)
- choice among options (`choice`): shares for everyone, sparse shares, or one
  random pick?
- ranking and sorting (`order`)
- rationing (`econ`)
- cuts, and discrete sites kept exact on purpose (`cuts`)

`CATALOGUE` holds the machine-readable properties of every stand-in.

## Contents

| Name | Kind | Summary |
|---|---|---|
| [`abs_logcosh`](#abs_logcosh) | function | tau * log cosh(x / tau), a smooth |x| that is exact at zero and never above |x|. |
| [`abs_smooth`](#abs_smooth) | function | sqrt(x^2 + tau^2), a smooth |x| that never falls below it (pseudo-Huber). |
| [`bias_at_kink`](#bias_at_kink) | function | Smooth value minus exact value at the point of non-differentiability. |
| [`CATALOGUE`](#catalogue) | constant |  |
| [`choice_gumbel`](#choice_gumbel) | function | A Gumbel-softmax sample (Jang, Gu and Poole 2017; Maddison, Mnih and Teh 2017): a smooth, random one-hot draw from the logit choice probabilities. |
| [`choice_logit`](#choice_logit) | function | Softmax shares, the multinomial logit: share_i proportional to exp(u_i / tau). |
| [`choice_segment`](#choice_segment) | function | Logit shares within groups: each member's share of its group, from its score. |
| [`choice_sparse`](#choice_sparse) | function | Sparsemax shares (Martins and Astudillo 2016): the Euclidean projection of u / tau onto the simplex, which gives clearly worse options a share of exactly zero. |
| [`clip`](#clip) | function | A smooth clip to [lo, hi], built from two softplus floors. |
| [`cut`](#cut) | function | Stop the gradient through `x`: a named, reasoned departure from differentiability. |
| [`exact`](#exact) | function | Inside this block, stand-ins take exact values forward and smooth slopes backward. |
| [`guard`](#guard) | function | `x` where it is positive and `fill` elsewhere, as a named numerical guard. |
| [`is_exact`](#is_exact) | function | True inside `exact()`. |
| [`keep`](#keep) | function | Keep `value` exactly discrete: no smoothing, and no gradient through it. |
| [`n_way_bias`](#n_way_bias) | function | The bias of `smax_n` with n equal values. |
| [`piecewise_linear`](#piecewise_linear) | function | A smooth piecewise-linear schedule through 0, with slopes[k] between knots k-1 and k. |
| [`rank`](#rank) | function | Smooth ascending rank from 0, the sum over others of sigmoid((x_i - x_j) / tau). |
| [`ration`](#ration) | function | Proportional rationing: each claimant receives demand * smin(1, supply / total demand). |
| [`relu`](#relu) | function | Softplus, tau * log(1 + exp(x / tau)), a smooth max(x, 0). |
| [`relu_quadratic`](#relu_quadratic) | function | A quadratic blend on [-tau, tau], exactly max(x, 0) outside it (once differentiable). |
| [`relu_square`](#relu_square) | function | Squareplus, (x + sqrt(x^2 + 4 tau^2)) / 2, an algebraic smooth max(x, 0). |
| [`relu_swish`](#relu_swish) | function | Swish, x * sigmoid(x / tau): zero bias at zero, but it dips below zero. |
| [`round_`](#round_) | function | A smooth round to the nearest integer, exact at integers (soft rounding). |
| [`sign`](#sign) | function | tanh(x / tau), a smooth sign. |
| [`smax`](#smax) | function | Log-sum-exp smooth max(a, b). |
| [`smax_n`](#smax_n) | function | Log-sum-exp smooth max along an axis. |
| [`smax_poly`](#smax_poly) | function | Polynomial smooth max: exactly max(a, b) when the inputs differ by more than tau. |
| [`smin`](#smin) | function | Log-sum-exp smooth min(a, b). |
| [`smin_n`](#smin_n) | function | Log-sum-exp smooth min along an axis. |
| [`smin_poly`](#smin_poly) | function | Polynomial smooth min: exactly min(a, b) when the inputs differ by more than tau. |
| [`smin_power`](#smin_power) | function | Power smooth min of positive inputs, (a^-p + b^-p)^(-1/p). |
| [`sort`](#sort) | function | Smooth descending sort by the NeuralSort relaxation (Grover et al. |
| [`StandIn`](#standin) | dataclass | The properties of one stand-in, for choosing between them and for the audit. |
| [`step`](#step) | function | Logistic step, sigmoid((x - threshold) / tau). |
| [`step_algebraic`](#step_algebraic) | function | Algebraic step, (1 + z / sqrt(1 + z^2)) / 2 with z = (x - threshold) / tau. |
| [`step_arctan`](#step_arctan) | function | Arctangent step, 1/2 + arctan((x - threshold) / tau) / pi. |
| [`step_cubic`](#step_cubic) | function | Cubic smoothstep on [threshold - tau, threshold + tau], exact outside it. |
| [`step_probit`](#step_probit) | function | Normal-CDF step, Phi((x - threshold) / tau). |
| [`step_ramp`](#step_ramp) | function | Linear ramp on [threshold - tau, threshold + tau], exact outside it. |

## Reference

### `abs_logcosh`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/shapes.py#L45)

```python
abs_logcosh(site: str, x: Array, tau: Array) -> Array
```

tau * log cosh(x / tau), a smooth |x| that is exact at zero and never above |x|.

**Use when:** a distance should be exactly zero when two values agree, such as the
gap between two agents' opinions in a bounded-confidence model, or the size of
a price change for a menu cost that is zero when the price does not move.
**Why:** it is zero at zero and below |x| everywhere, approaching |x| - tau * log 2
far away. Near zero it is quadratic, like a squared error, and far away linear,
like an absolute error, which makes it a robust loss as well.

### `abs_smooth`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/shapes.py#L23)

```python
abs_smooth(site: str, x: Array, tau: Array) -> Array
```

sqrt(x^2 + tau^2), a smooth |x| that never falls below it (pseudo-Huber).

**Use when:** a magnitude must never be understated, such as a gross flow that
feeds a transaction cost, or a distance used as a denominator.
**Why:** it is at least |x| everywhere and never zero, so dividing by it is safe.
Its bias is tau at zero and falls like tau^2 / (2 |x|) away from it.

### `bias_at_kink`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/_core.py#L140)

```python
bias_at_kink(kind: str, tau: float) -> float
```

Smooth value minus exact value at the point of non-differentiability.

### `CATALOGUE`

*constant*

```python
CATALOGUE = <dict>
```

### `choice_gumbel`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/choice.py#L109)

```python
choice_gumbel(site: str, logits: Array, tau: Array, key: Array, axis: int = -1) -> Array
```

A Gumbel-softmax sample (Jang, Gu and Poole 2017; Maddison, Mnih and Teh 2017):
a smooth, random one-hot draw from the logit choice probabilities.

**Use when:** each agent must make one actual, random discrete choice, not hold
fractional shares, such as a worker accepting exactly one of several offers, or
a firm picking one supplier, and the draws must stay differentiable.
**Why:** as tau falls the sample approaches a one-hot draw from softmax(logits),
and in exact mode the forward pass is exactly one-hot with smooth gradients
behind it (the straight-through estimator). Its gradients are biased, and noisy
from draw to draw, so average over draws or seeds.

### `choice_logit`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/choice.py#L29)

```python
choice_logit(site: str, utilities: Array, tau: Array, axis: int = -1) -> Array
```

Softmax shares, the multinomial logit: share_i proportional to exp(u_i / tau).

**Use when:** agents choose among options and their choices vary for reasons the
model does not track, such as households spreading demand across sellers by
price and taste, or workers applying across firms by wage.
**Why:** it is exactly the random-utility model with Gumbel taste shocks of scale
tau, the workhorse of discrete-choice economics, so tau has a behavioural
meaning and not only a numerical one. Every option keeps a positive share,
which keeps gradients alive but means no option is ever fully dropped.

### `choice_segment`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/choice.py#L163)

```python
choice_segment(
    site: str,
    scores: Array,
    groups: Array,
    mask: Array,
    tau: Array,
    n_groups: int,
) -> Array
```

Logit shares within groups: each member's share of its group, from its score.

**Use when:** each agent splits something across its own links, and agents have
different numbers of links, such as a bank spreading its lending over the firms
it is linked to, or a household spreading demand over the shops it can reach.
`groups` gives each member's group (for links, the source agent), and `mask`
marks the members that exist (active links).
**Why:** it is `choice_logit` computed separately for every group, so shares are
non-negative and sum to one within each group that has an active member, and
to zero in a group with none. Inactive members get nothing. In exact mode the
best active member of each group takes everything.

### `choice_sparse`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/choice.py#L72)

```python
choice_sparse(site: str, utilities: Array, tau: Array, axis: int = -1) -> Array
```

Sparsemax shares (Martins and Astudillo 2016): the Euclidean projection of u / tau
onto the simplex, which gives clearly worse options a share of exactly zero.

**Use when:** most options should get nothing, such as a household that buys from
a handful of the hundreds of sellers it could reach, or a bank that lends to a
few of many applicants.
**Why:** shares outside the support are exactly zero, so the model keeps a sparse
network of links instead of a dense web of tiny ones, while staying piecewise
linear and differentiable almost everywhere. An option with zero share gets no
gradient, so the optimiser cannot learn that it was close. When the best option
leads the second by at least tau, the shares are exactly the one-hot argmax.

### `clip`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/floors.py#L134)

```python
clip(site: str, x: Array, lo: Array, hi: Array, tau: Array) -> Array
```

A smooth clip to [lo, hi], built from two softplus floors.

**Use when:** a quantity has hard bounds on both sides, such as a share, a
utilisation rate, a loan-to-value cap or a probability computed by a rule
that could otherwise leave [0, 1].
**Why:** the result always stays strictly inside (lo, hi), so a bounded quantity
never leaves its range, and the slope is positive everywhere, so an agent
pinned at a bound still feels a gradient. Near each bound the bias is about
tau * log 2 inward.

### `cut`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/cuts.py#L15)

```python
cut(site: str, x: Array, reason: str) -> Array
```

Stop the gradient through `x`: a named, reasoned departure from differentiability.

**Use when:** a value must enter the forward pass but its gradient is meaningless
or harmful, such as a diagnostic, a lagged expectation the model treats as
given, or a quantity whose derivative is known to be numerical noise.
**Why:** every cut breaks the paper's first characteristic for the paths through
it, so the package makes each one a named call that the audit can list, and
refuses a cut without a reason.

### `exact`

*function*

```python
exact(on: bool = True) -> Iterator[None]
```

Inside this block, stand-ins take exact values forward and smooth slopes backward.

### `guard`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/cuts.py#L53)

```python
guard(site: str, x: Array, reason: str, fill: float = 1.0) -> Array
```

`x` where it is positive and `fill` elsewhere, as a named numerical guard.

**Use when:** a comparison only protects arithmetic, such as a divisor that is zero
for an agent with no links or no stock, and is not a decision of the model.
**Why:** the audit counts every comparison on a simulated quantity as a discrete
decision, so an unnamed `jnp.where(n > 0, n, 1.0)` lowers the first
characteristic. A guard is a named call (`mads_guard__<site>`), which the audit
lists separately from decisions. Its slope is 1 where `x` is positive and 0
elsewhere. A guard that changes the model's behaviour is a decision in disguise,
and belongs in a smooth stand-in or `keep`.

### `is_exact`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/_core.py#L53)

```python
is_exact() -> bool
```

True inside `exact()`.

### `keep`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/cuts.py#L30)

```python
keep(site: str, value: Array, reason: str) -> Array
```

Keep `value` exactly discrete: no smoothing, and no gradient through it.

**Use when:** an operation must stay exact because a smooth version would misstate
the model, such as an integer headcount, an exact default event, or which of a
mechanism's alternative closures is active. Compute the value with ordinary
exact operations, then pass it through `keep`.
**Why:** the derivative of an exact discrete operation is zero almost everywhere,
and a zero read as evidence says the parameters upstream do not matter, which
is false. `keep` stops the gradient, so nothing pretends otherwise, and names
the site (`mads_discrete__<site>` in the jaxpr) so the audit lists it. The
parameters that act only through such sites are trained by gradient-free
search (`mads_jax.inference`), and the zero-gradient report finds them.

### `n_way_bias`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/minmax.py#L201)

```python
n_way_bias(n: int, tau: float) -> float
```

The bias of `smax_n` with n equal values. `smin_n` has the negative.

### `piecewise_linear`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/floors.py#L172)

```python
piecewise_linear(site: str, x: Array, knots: Array, slopes: Array, tau: Array) -> Array
```

A smooth piecewise-linear schedule through 0, with slopes[k] between knots k-1 and k.

**Use when:** an institution defines a schedule by brackets, such as an income-tax
schedule with marginal rates, a benefit that tapers above an earnings
threshold, or a tiered interest rate. `slopes` has one more entry than
`knots`, and the schedule passes through 0 at x = 0.
**Why:** the schedule is a sum of floors, one per bracket threshold, so each kink
is smoothed by its own softplus. The institution itself is exactly piecewise
linear (a tier-1 fact), so the smoothing only matters near a threshold, and
there each kink adds a bias of tau * log 2 times its change in slope.

### `rank`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/order.py#L26)

```python
rank(site: str, x: Array, tau: Array) -> Array
```

Smooth ascending rank from 0, the sum over others of sigmoid((x_i - x_j) / tau).

**Use when:** a rule depends on an agent's position in a queue, such as a seller
serving buyers in order of their bids, or a firm hiring the best-ranked
applicants first.
**Why:** each pairwise comparison is a logistic step, so the rank moves smoothly as
values pass each other. Ties share the middle rank, as in the exact convention
used here (half a place for each tied rival).

### `ration`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/econ.py#L34)

```python
ration(site: str, demand: Array, supply: Array, tau: Array, axis: int = -1) -> Array
```

Proportional rationing: each claimant receives demand * smin(1, supply / total demand).

**Use when:** a seller, lender or employer faces more claims than it can meet and
serves every claimant the same fraction, such as goods rationed across buyers,
credit across borrowers, or hours across workers. `supply` has the shape of
`demand` without `axis`.
**Why:** the fill rate is a power smooth minimum of 1 and supply over demand,
(1 + ratio^(-1/tau))^(-tau), which lies between 0 and the exact fill rate, so
no claimant receives more than it asked for, none receives a negative amount,
and the total delivered never exceeds supply. At a ratio of exactly 1 the fill
rate is 2^(-tau), about 1 - tau * log 2 for small tau. No supply delivers
nothing, and a total demand of zero delivers zero with finite gradients.

### `relu`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/floors.py#L33)

```python
relu(site: str, x: Array, tau: Array) -> Array
```

Softplus, tau * log(1 + exp(x / tau)), a smooth max(x, 0). The DABS default.

**Use when:** a stock or flow is floored at zero and must stay strictly positive,
for instance because a later step divides by it or takes its log, such as an
inventory, a wage bill or a quantity demanded.
**Why:** it never touches zero and its slope is the logistic function, so the
gradient never dies. The cost is a bias of tau * log 2 at zero that never
vanishes for finite tau, so a stock that should rest at zero rests slightly
above it, and the bias accumulates when the floor is applied every step.

### `relu_quadratic`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/floors.py#L83)

```python
relu_quadratic(site: str, x: Array, tau: Array) -> Array
```

A quadratic blend on [-tau, tau], exactly max(x, 0) outside it (once differentiable).

**Use when:** the floor is usually far from binding, and exactness there matters,
such as a capacity floor that only binds in a crisis, or a bankruptcy floor on
equity that most agents never approach.
**Why:** outside the band it is the exact floor, so no bias leaks into the normal
state, and inside the band the bias is at most tau / 4. Like the exact floor,
its gradient is zero below -tau, so an agent deep below the floor gives the
optimiser no signal.

### `relu_square`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/floors.py#L59)

```python
relu_square(site: str, x: Array, tau: Array) -> Array
```

Squareplus, (x + sqrt(x^2 + 4 tau^2)) / 2, an algebraic smooth max(x, 0).

**Use when:** the same job as `relu` but the input can be very large or very
negative, or the floor sits in a hot loop over many agents.
**Why:** it needs one square root and no exponential or log, so it cannot overflow
and is cheap. Its tails are polynomial (the gap to max(x, 0) falls like
tau^2 / |x|), so far from zero it is a little less exact than softplus, and
its bias at zero is tau.

### `relu_swish`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/floors.py#L108)

```python
relu_swish(site: str, x: Array, tau: Array) -> Array
```

Swish, x * sigmoid(x / tau): zero bias at zero, but it dips below zero.

**Use when:** an unbiased value at the kink matters more than staying non-negative,
such as a desired adjustment that should be zero when there is no gap and may
briefly turn slightly negative without breaking an accounting identity.
**Why:** it is exactly zero at x = 0, unlike every other floor here. Its minimum is
about -0.278 tau near x = -1.28 tau, so never apply it to a stock that must
stay non-negative.

### `round_`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/shapes.py#L91)

```python
round_(site: str, x: Array, tau: Array) -> Array
```

A smooth round to the nearest integer, exact at integers (soft rounding).

**Use when:** a quantity is indivisible, such as a headcount, a number of houses or
a lot size, and the model must not hire 3.4 workers.
**Why:** it passes through every integer exactly, flattens between them as tau
falls, and becomes the identity as tau grows, so tau sets how strongly the
model feels indivisibility. This form follows Agustsson and Theis (2020). At a
half-integer it equals the half-integer, a bias of -0.5 against rounding half
up, the exact form used here.

### `sign`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/shapes.py#L69)

```python
sign(site: str, x: Array, tau: Array) -> Array
```

tanh(x / tau), a smooth sign.

**Use when:** only the direction of a gap matters, such as whether a firm raises or
cuts its price given excess demand, or whether a trader buys or sells.
**Why:** it is exactly zero at zero, odd, and bounded by one in magnitude, so a
direction never overshoots. Its tails are exponential.

### `smax`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/minmax.py#L57)

```python
smax(site: str, a: Array, b: Array, tau: Array) -> Array
```

Log-sum-exp smooth max(a, b).

**Use when:** a quantity is the larger of two candidates and must never fall short
of either, such as a price floor max(cost-plus price, minimum price), or a
requirement that is the larger of two regulatory limits.
**Why:** it never falls below the exact maximum. At a tie it lies tau * log 2
above it, and far from a tie the gap falls exponentially.

### `smax_n`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/minmax.py#L181)

```python
smax_n(site: str, x: Array, tau: Array, axis: int = -1) -> Array
```

Log-sum-exp smooth max along an axis.

**Use when:** an aggregate is the largest of many, such as the best wage offer a
worker receives or the highest bid in an auction.
**Why:** it never falls below the exact maximum, and with n equal values it lies
tau * log n above them.

### `smax_poly`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/minmax.py#L104)

```python
smax_poly(site: str, a: Array, b: Array, tau: Array) -> Array
```

Polynomial smooth max: exactly max(a, b) when the inputs differ by more than tau.

**Use when:** as for `smin_poly`, with a maximum, such as a price that is either
clearly above its floor or clearly at it.
**Why:** exact outside the band, once differentiable, at most tau / 4 above the
maximum inside it.

### `smin`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/minmax.py#L34)

```python
smin(site: str, a: Array, b: Array, tau: Array) -> Array
```

Log-sum-exp smooth min(a, b). The DABS default.

**Use when:** one quantity caps another and the cap must never be exceeded, such as
sales = smin(demand, stock) or hires = smin(vacancies, applicants).
**Why:** it never exceeds the exact minimum, so feasibility holds by construction,
and both inputs always receive gradient, so the optimiser learns about the
slack input too. At a tie it lies tau * log 2 below the minimum, and far from
a tie the gap falls exponentially.

### `smin_n`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/minmax.py#L154)

```python
smin_n(site: str, x: Array, tau: Array, axis: int = -1) -> Array
```

Log-sum-exp smooth min along an axis.

**Use when:** the binding constraint is the smallest of many, such as Leontief
production limited by the scarcest of n inputs, or the lowest price among the
sellers a buyer can reach.
**Why:** it never exceeds the exact minimum. With n equal values it lies
tau * log n below them, so the bias grows with the number of candidates and
tau should shrink as n grows.

### `smin_poly`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/minmax.py#L80)

```python
smin_poly(site: str, a: Array, b: Array, tau: Array) -> Array
```

Polynomial smooth min: exactly min(a, b) when the inputs differ by more than tau.

**Use when:** the cap usually binds clearly or clearly does not, and exactness in
those regimes matters, such as a firm whose stock is either plentiful or
sold out on most days.
**Why:** the blend only acts within tau of a tie, where it is once differentiable
and lies at most tau / 4 below the minimum. Outside the band it is the exact
minimum, so only the input that binds receives gradient, as in the exact model.

### `smin_power`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/minmax.py#L126)

```python
smin_power(site: str, a: Array, b: Array, p: Array) -> Array
```

Power smooth min of positive inputs, (a^-p + b^-p)^(-1/p). Sharper as p grows.

**Use when:** the inputs are positive quantities on very different scales, or the
minimum has an economic reading of its own. It is the Leontief limit of a CES
aggregate (a production or matching function with elasticity 1 / (1 + p)), and
it has the form of the matching function used by den Haan, Ramey and Watson
(2000), m = u v / (u^p + v^p)^(1/p).
**Why:** it is homogeneous of degree one, so doubling both inputs doubles the
result and the approximation error is relative, not absolute. It never exceeds
the exact minimum. At a tie it equals a * 2^(-1/p), a relative bias of
2^(-1/p) - 1, which depends on the input, so the catalogue gives no fixed bias.
Inputs must be positive.

### `sort`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/order.py#L57)

```python
sort(site: str, s: Array, tau: Array) -> Array
```

Smooth descending sort by the NeuralSort relaxation (Grover et al. 2019).

**Use when:** a quantity depends on order statistics, such as the price of the
marginal unit in a merit-order market, or the k-th highest bid, or when agents
are matched in order of a score.
**Why:** each sorted entry is a weighted average of the inputs, with weights from a
relaxed permutation matrix whose rows are softmaxes, so it stays within the
range of the inputs and becomes the exact sort as tau falls.

### `StandIn`

*dataclass* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/_core.py#L108)

```python
StandIn(
    family: str,
    exact: str,
    kink: str,
    bias: Callable[[float], float] | None,
    side: str,
    compact: bool,
    tails: str,
)
```

The properties of one stand-in, for choosing between them and for the audit.

`side` says where the smooth value lies relative to the exact one, everywhere:
`above` (never below it), `below` (never above it), `inside` (within the
exact operation's range, such as an interval or the probability simplex), or
`either`. `compact` is True when the stand-in equals the exact operation
outside a band of width set by its temperature, to within a few units of float64
rounding where the formula subtracts nearly equal numbers (`choice_sparse`).
`tails` says how fast it approaches the exact form far from the kink:
`exponential`, `gaussian`, `polynomial` or `none` (exact outside the band).

| Field | Type | Default |
|---|---|---|
| `family` | `str` | *required* |
| `exact` | `str` | *required* |
| `kink` | `str` | *required* |
| `bias` | `Callable[[float], float] | None` | *required* |
| `side` | `str` | *required* |
| `compact` | `bool` | *required* |
| `tails` | `str` | *required* |

### `step`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/steps.py#L37)

```python
step(site: str, x: Array, threshold: Array, tau: Array) -> Array
```

Logistic step, sigmoid((x - threshold) / tau). The DABS default.

**Use when:** a binary decision depends on a threshold and a logit reading fits,
such as a household taking up a loan when its expected gain exceeds a cost,
with logistic taste noise across households.
**Why:** it is the probability that x plus logistic noise of scale tau exceeds the
threshold, the same model as a binary logit choice. Its tails are exponential,
a fair compromise between exactness and gradient far from the threshold.

### `step_algebraic`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/steps.py#L111)

```python
step_algebraic(site: str, x: Array, threshold: Array, tau: Array) -> Array
```

Algebraic step, (1 + z / sqrt(1 + z^2)) / 2 with z = (x - threshold) / tau.

**Use when:** a smooth step is evaluated for very many agents every step and must
be cheap and overflow-free, such as a participation decision for each of
hundreds of thousands of individuals.
**Why:** one square root, no exponential, so it cannot overflow. Its tails are
polynomial (the gap to exact falls like tau^2 / x^2), between the logistic and
the arctangent.

### `step_arctan`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/steps.py#L85)

```python
step_arctan(site: str, x: Array, threshold: Array, tau: Array) -> Array
```

Arctangent step, 1/2 + arctan((x - threshold) / tau) / pi.

**Use when:** training starts far from the threshold and needs a gradient there,
such as a policy trigger that the initial parameters place well away from
where the data says it binds.
**Why:** its slope falls only like tau / x^2, so agents far from the threshold
still pull on the parameters. The price is a bias that also falls only like
tau / x, so it is a poor final approximation. Use it early in training, or
where the Cauchy noise reading (heavy-tailed shocks) is the intended model.

### `step_cubic`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/steps.py#L140)

```python
step_cubic(site: str, x: Array, threshold: Array, tau: Array) -> Array
```

Cubic smoothstep on [threshold - tau, threshold + tau], exact outside it.

**Use when:** the rule is exact except near its threshold, such as a means test
that applies in full to everyone whose income is clearly above or below the
limit.
**Why:** it is exactly 0 or 1 outside the band, so no bias leaks to agents far from
the threshold, and it is once differentiable. Its gradient is zero outside the
band, as for the exact step, so only agents near the threshold inform training.

### `step_probit`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/steps.py#L63)

```python
step_probit(site: str, x: Array, threshold: Array, tau: Array) -> Array
```

Normal-CDF step, Phi((x - threshold) / tau).

**Use when:** the threshold test is made on a quantity measured with normal noise,
such as a firm defaulting when the market value of its assets, seen with
Gaussian error, falls below its debt, in the manner of a Merton model.
**Why:** it is the probability that x plus normal noise of standard deviation tau
exceeds the threshold. Its tails are Gaussian, lighter than the logistic's, so
it is closer to exact away from the threshold and gives less gradient there.

### `step_ramp`

*function* [source](https://github.com/murzua7/mads-jax/blob/main/mads_jax/smooth/steps.py#L162)

```python
step_ramp(site: str, x: Array, threshold: Array, tau: Array) -> Array
```

Linear ramp on [threshold - tau, threshold + tau], exact outside it.

**Use when:** the institution itself phases in linearly, such as a benefit that is
withdrawn at a fixed rate over an income band, or a tax credit that phases in
over a range. There the ramp is not an approximation at all: it is the rule.
**Why:** it is the simplest band step, continuous but with corners at the band's
edges, where its derivative jumps. Prefer `step_cubic` when the ramp is only
an approximation and those corners matter.
