# Smooth stand-ins

A smooth stand-in replaces a discrete operation, such as a floor, a minimum, a step or a
rounding, by a smooth function with a temperature `tau` that controls how closely it follows
the exact one. Each is a named call (`mads_smooth_<kind>__<site>` in the compiled program),
so the audit can list every place a model smooths a decision. In exact mode
(`with smooth.exact():`) each returns the exact value with the stand-in's slope.

This page is generated from `smooth.CATALOGUE` and the docstrings by
`docs/scripts/gen_reference.py`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/standins-dark.svg">
  <img alt="Eight smooth stand-ins drawn against the exact operations they replace" src="assets/standins-light.svg">
</picture>

*Stays* is the side of the exact value the stand-in keeps to. *Bias at the kink* is the
stand-in minus the exact value where the exact one has its kink, at a temperature of 1;
`smooth.bias_at_kink(kind, tau)` gives it at any temperature.

| Stand-in | Family | Exact form | At | Stays | Exact outside a band | Bias at the kink, tau = 1 |
|---|---|---|---|---|---|---|
| [`clip`](reference/mads_jax-smooth.md#clip) | bound | `clip(x, lo, hi)` | x = lo and x = hi | inside | no | none |
| [`choice_gumbel`](reference/mads_jax-smooth.md#choice_gumbel) | choice | `one-hot argmax of noisy logits` | a tie for best | inside | no | none |
| [`choice_logit`](reference/mads_jax-smooth.md#choice_logit) | choice | `one-hot argmax` | a tie for best | inside | no | none |
| [`choice_segment`](reference/mads_jax-smooth.md#choice_segment) | choice | `one-hot argmax within each group` | a tie for best | inside | no | none |
| [`choice_sparse`](reference/mads_jax-smooth.md#choice_sparse) | choice | `one-hot argmax` | a tie for best | inside | yes | none |
| [`relu`](reference/mads_jax-smooth.md#relu) | floor | `max(x, 0)` | x = 0 | above | no | 0.6931 |
| [`relu_quadratic`](reference/mads_jax-smooth.md#relu_quadratic) | floor | `max(x, 0)` | x = 0 | above | yes | 0.25 |
| [`relu_square`](reference/mads_jax-smooth.md#relu_square) | floor | `max(x, 0)` | x = 0 | above | no | 1 |
| [`relu_swish`](reference/mads_jax-smooth.md#relu_swish) | floor | `max(x, 0)` | x = 0 | either | no | 0 |
| [`abs_logcosh`](reference/mads_jax-smooth.md#abs_logcosh) | magnitude | `abs(x)` | x = 0 | below | no | 0 |
| [`abs_smooth`](reference/mads_jax-smooth.md#abs_smooth) | magnitude | `abs(x)` | x = 0 | above | no | 1 |
| [`smax`](reference/mads_jax-smooth.md#smax) | max | `max(a, b)` | a = b | above | no | 0.6931 |
| [`smax_n`](reference/mads_jax-smooth.md#smax_n) | max | `max along an axis` | equal values | above | no | none |
| [`smax_poly`](reference/mads_jax-smooth.md#smax_poly) | max | `max(a, b)` | a = b | above | yes | 0.25 |
| [`smin`](reference/mads_jax-smooth.md#smin) | min | `min(a, b)` | a = b | below | no | -0.6931 |
| [`smin_n`](reference/mads_jax-smooth.md#smin_n) | min | `min along an axis` | equal values | below | no | none |
| [`smin_poly`](reference/mads_jax-smooth.md#smin_poly) | min | `min(a, b)` | a = b | below | yes | -0.25 |
| [`smin_power`](reference/mads_jax-smooth.md#smin_power) | min | `min(a, b), a, b > 0` | a = b | below | no | none |
| [`rank`](reference/mads_jax-smooth.md#rank) | order | `rank among the others` | a tie | either | no | none |
| [`sort`](reference/mads_jax-smooth.md#sort) | order | `descending sort` | a tie | either | no | none |
| [`ration`](reference/mads_jax-smooth.md#ration) | rationing | `demand * min(1, supply / total)` | supply = total demand | below | no | none |
| [`round`](reference/mads_jax-smooth.md#round_) | round | `floor(x + 1/2)` | x = k + 1/2 | either | no | -0.5 |
| [`piecewise_linear`](reference/mads_jax-smooth.md#piecewise_linear) | schedule | `sum of max(x - knot, 0)` | each knot | either | no | none |
| [`sign`](reference/mads_jax-smooth.md#sign) | sign | `sign(x)` | x = 0 | inside | no | 0 |
| [`step`](reference/mads_jax-smooth.md#step) | step | `1 if x >= c` | x = c | inside | no | -0.5 |
| [`step_algebraic`](reference/mads_jax-smooth.md#step_algebraic) | step | `1 if x >= c` | x = c | inside | no | -0.5 |
| [`step_arctan`](reference/mads_jax-smooth.md#step_arctan) | step | `1 if x >= c` | x = c | inside | no | -0.5 |
| [`step_cubic`](reference/mads_jax-smooth.md#step_cubic) | step | `1 if x >= c` | x = c | inside | yes | -0.5 |
| [`step_probit`](reference/mads_jax-smooth.md#step_probit) | step | `1 if x >= c` | x = c | inside | no | -0.5 |
| [`step_ramp`](reference/mads_jax-smooth.md#step_ramp) | step | `1 if x >= c` | x = c | inside | yes | -0.5 |

## When to use each

### `clip`

*bound*

A smooth clip to [lo, hi], built from two softplus floors.

**Use when:** a quantity has hard bounds on both sides, such as a share, a
utilisation rate, a loan-to-value cap or a probability computed by a rule
that could otherwise leave [0, 1].
**Why:** the result always stays strictly inside (lo, hi), so a bounded quantity
never leaves its range, and the slope is positive everywhere, so an agent
pinned at a bound still feels a gradient. Near each bound the bias is about
tau * log 2 inward.

### `choice_gumbel`

*choice*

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

*choice*

Softmax shares, the multinomial logit: share_i proportional to exp(u_i / tau).

**Use when:** agents choose among options and their choices vary for reasons the
model does not track, such as households spreading demand across sellers by
price and taste, or workers applying across firms by wage.
**Why:** it is exactly the random-utility model with Gumbel taste shocks of scale
tau, the workhorse of discrete-choice economics, so tau has a behavioural
meaning and not only a numerical one. Every option keeps a positive share,
which keeps gradients alive but means no option is ever fully dropped.

### `choice_segment`

*choice*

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

*choice*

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

### `relu`

*floor*

Softplus, tau * log(1 + exp(x / tau)), a smooth max(x, 0). The DABS default.

**Use when:** a stock or flow is floored at zero and must stay strictly positive,
for instance because a later step divides by it or takes its log, such as an
inventory, a wage bill or a quantity demanded.
**Why:** it never touches zero and its slope is the logistic function, so the
gradient never dies. The cost is a bias of tau * log 2 at zero that never
vanishes for finite tau, so a stock that should rest at zero rests slightly
above it, and the bias accumulates when the floor is applied every step.

### `relu_quadratic`

*floor*

A quadratic blend on [-tau, tau], exactly max(x, 0) outside it (once differentiable).

**Use when:** the floor is usually far from binding, and exactness there matters,
such as a capacity floor that only binds in a crisis, or a bankruptcy floor on
equity that most agents never approach.
**Why:** outside the band it is the exact floor, so no bias leaks into the normal
state, and inside the band the bias is at most tau / 4. Like the exact floor,
its gradient is zero below -tau, so an agent deep below the floor gives the
optimiser no signal.

### `relu_square`

*floor*

Squareplus, (x + sqrt(x^2 + 4 tau^2)) / 2, an algebraic smooth max(x, 0).

**Use when:** the same job as `relu` but the input can be very large or very
negative, or the floor sits in a hot loop over many agents.
**Why:** it needs one square root and no exponential or log, so it cannot overflow
and is cheap. Its tails are polynomial (the gap to max(x, 0) falls like
tau^2 / |x|), so far from zero it is a little less exact than softplus, and
its bias at zero is tau.

### `relu_swish`

*floor*

Swish, x * sigmoid(x / tau): zero bias at zero, but it dips below zero.

**Use when:** an unbiased value at the kink matters more than staying non-negative,
such as a desired adjustment that should be zero when there is no gap and may
briefly turn slightly negative without breaking an accounting identity.
**Why:** it is exactly zero at x = 0, unlike every other floor here. Its minimum is
about -0.278 tau near x = -1.28 tau, so never apply it to a stock that must
stay non-negative.

### `abs_logcosh`

*magnitude*

tau * log cosh(x / tau), a smooth |x| that is exact at zero and never above |x|.

**Use when:** a distance should be exactly zero when two values agree, such as the
gap between two agents' opinions in a bounded-confidence model, or the size of
a price change for a menu cost that is zero when the price does not move.
**Why:** it is zero at zero and below |x| everywhere, approaching |x| - tau * log 2
far away. Near zero it is quadratic, like a squared error, and far away linear,
like an absolute error, which makes it a robust loss as well.

### `abs_smooth`

*magnitude*

sqrt(x^2 + tau^2), a smooth |x| that never falls below it (pseudo-Huber).

**Use when:** a magnitude must never be understated, such as a gross flow that
feeds a transaction cost, or a distance used as a denominator.
**Why:** it is at least |x| everywhere and never zero, so dividing by it is safe.
Its bias is tau at zero and falls like tau^2 / (2 |x|) away from it.

### `smax`

*max*

Log-sum-exp smooth max(a, b).

**Use when:** a quantity is the larger of two candidates and must never fall short
of either, such as a price floor max(cost-plus price, minimum price), or a
requirement that is the larger of two regulatory limits.
**Why:** it never falls below the exact maximum. At a tie it lies tau * log 2
above it, and far from a tie the gap falls exponentially.

### `smax_n`

*max*

Log-sum-exp smooth max along an axis.

**Use when:** an aggregate is the largest of many, such as the best wage offer a
worker receives or the highest bid in an auction.
**Why:** it never falls below the exact maximum, and with n equal values it lies
tau * log n above them.

### `smax_poly`

*max*

Polynomial smooth max: exactly max(a, b) when the inputs differ by more than tau.

**Use when:** as for `smin_poly`, with a maximum, such as a price that is either
clearly above its floor or clearly at it.
**Why:** exact outside the band, once differentiable, at most tau / 4 above the
maximum inside it.

### `smin`

*min*

Log-sum-exp smooth min(a, b). The DABS default.

**Use when:** one quantity caps another and the cap must never be exceeded, such as
sales = smin(demand, stock) or hires = smin(vacancies, applicants).
**Why:** it never exceeds the exact minimum, so feasibility holds by construction,
and both inputs always receive gradient, so the optimiser learns about the
slack input too. At a tie it lies tau * log 2 below the minimum, and far from
a tie the gap falls exponentially.

### `smin_n`

*min*

Log-sum-exp smooth min along an axis.

**Use when:** the binding constraint is the smallest of many, such as Leontief
production limited by the scarcest of n inputs, or the lowest price among the
sellers a buyer can reach.
**Why:** it never exceeds the exact minimum. With n equal values it lies
tau * log n below them, so the bias grows with the number of candidates and
tau should shrink as n grows.

### `smin_poly`

*min*

Polynomial smooth min: exactly min(a, b) when the inputs differ by more than tau.

**Use when:** the cap usually binds clearly or clearly does not, and exactness in
those regimes matters, such as a firm whose stock is either plentiful or
sold out on most days.
**Why:** the blend only acts within tau of a tie, where it is once differentiable
and lies at most tau / 4 below the minimum. Outside the band it is the exact
minimum, so only the input that binds receives gradient, as in the exact model.

### `smin_power`

*min*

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

### `rank`

*order*

Smooth ascending rank from 0, the sum over others of sigmoid((x_i - x_j) / tau).

**Use when:** a rule depends on an agent's position in a queue, such as a seller
serving buyers in order of their bids, or a firm hiring the best-ranked
applicants first.
**Why:** each pairwise comparison is a logistic step, so the rank moves smoothly as
values pass each other. Ties share the middle rank, as in the exact convention
used here (half a place for each tied rival).

### `sort`

*order*

Smooth descending sort by the NeuralSort relaxation (Grover et al. 2019).

**Use when:** a quantity depends on order statistics, such as the price of the
marginal unit in a merit-order market, or the k-th highest bid, or when agents
are matched in order of a score.
**Why:** each sorted entry is a weighted average of the inputs, with weights from a
relaxed permutation matrix whose rows are softmaxes, so it stays within the
range of the inputs and becomes the exact sort as tau falls.

### `ration`

*rationing*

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

### `round_`

*round*

A smooth round to the nearest integer, exact at integers (soft rounding).

**Use when:** a quantity is indivisible, such as a headcount, a number of houses or
a lot size, and the model must not hire 3.4 workers.
**Why:** it passes through every integer exactly, flattens between them as tau
falls, and becomes the identity as tau grows, so tau sets how strongly the
model feels indivisibility. This form follows Agustsson and Theis (2020). At a
half-integer it equals the half-integer, a bias of -0.5 against rounding half
up, the exact form used here.

### `piecewise_linear`

*schedule*

A smooth piecewise-linear schedule through 0, with slopes[k] between knots k-1 and k.

**Use when:** an institution defines a schedule by brackets, such as an income-tax
schedule with marginal rates, a benefit that tapers above an earnings
threshold, or a tiered interest rate. `slopes` has one more entry than
`knots`, and the schedule passes through 0 at x = 0.
**Why:** the schedule is a sum of floors, one per bracket threshold, so each kink
is smoothed by its own softplus. The institution itself is exactly piecewise
linear (a tier-1 fact), so the smoothing only matters near a threshold, and
there each kink adds a bias of tau * log 2 times its change in slope.

### `sign`

*sign*

tanh(x / tau), a smooth sign.

**Use when:** only the direction of a gap matters, such as whether a firm raises or
cuts its price given excess demand, or whether a trader buys or sells.
**Why:** it is exactly zero at zero, odd, and bounded by one in magnitude, so a
direction never overshoots. Its tails are exponential.

### `step`

*step*

Logistic step, sigmoid((x - threshold) / tau). The DABS default.

**Use when:** a binary decision depends on a threshold and a logit reading fits,
such as a household taking up a loan when its expected gain exceeds a cost,
with logistic taste noise across households.
**Why:** it is the probability that x plus logistic noise of scale tau exceeds the
threshold, the same model as a binary logit choice. Its tails are exponential,
a fair compromise between exactness and gradient far from the threshold.

### `step_algebraic`

*step*

Algebraic step, (1 + z / sqrt(1 + z^2)) / 2 with z = (x - threshold) / tau.

**Use when:** a smooth step is evaluated for very many agents every step and must
be cheap and overflow-free, such as a participation decision for each of
hundreds of thousands of individuals.
**Why:** one square root, no exponential, so it cannot overflow. Its tails are
polynomial (the gap to exact falls like tau^2 / x^2), between the logistic and
the arctangent.

### `step_arctan`

*step*

Arctangent step, 1/2 + arctan((x - threshold) / tau) / pi.

**Use when:** training starts far from the threshold and needs a gradient there,
such as a policy trigger that the initial parameters place well away from
where the data says it binds.
**Why:** its slope falls only like tau / x^2, so agents far from the threshold
still pull on the parameters. The price is a bias that also falls only like
tau / x, so it is a poor final approximation. Use it early in training, or
where the Cauchy noise reading (heavy-tailed shocks) is the intended model.

### `step_cubic`

*step*

Cubic smoothstep on [threshold - tau, threshold + tau], exact outside it.

**Use when:** the rule is exact except near its threshold, such as a means test
that applies in full to everyone whose income is clearly above or below the
limit.
**Why:** it is exactly 0 or 1 outside the band, so no bias leaks to agents far from
the threshold, and it is once differentiable. Its gradient is zero outside the
band, as for the exact step, so only agents near the threshold inform training.

### `step_probit`

*step*

Normal-CDF step, Phi((x - threshold) / tau).

**Use when:** the threshold test is made on a quantity measured with normal noise,
such as a firm defaulting when the market value of its assets, seen with
Gaussian error, falls below its debt, in the manner of a Merton model.
**Why:** it is the probability that x plus normal noise of standard deviation tau
exceeds the threshold. Its tails are Gaussian, lighter than the logistic's, so
it is closer to exact away from the threshold and gives less gradient there.

### `step_ramp`

*step*

Linear ramp on [threshold - tau, threshold + tau], exact outside it.

**Use when:** the institution itself phases in linearly, such as a benefit that is
withdrawn at a fixed rate over an income band, or a tax credit that phases in
over a range. There the ramp is not an approximation at all: it is the rule.
**Why:** it is the simplest band step, continuous but with corners at the band's
edges, where its derivative jumps. Prefer `step_cubic` when the ramp is only
an approximation and those corners matter.
