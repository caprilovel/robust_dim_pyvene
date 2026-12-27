# Soft anchor vote -- a difference-in-means (DiM) direction from a
# contaminated pos/neg activation pool plus a few trusted ("anchor") rows per
# class. Same inputs as mean_diff.py's anchored_shrinkage_dim:
#
#     direction, info = soft_vote_dim(pos, neg, trusted_pos_idx, trusted_neg_idx)
#
# The anchors are used neither as a direction nor as a shrinkage target, but
# as witnesses. The pool is searched for two-group structure; a group that
# holds fewer anchors than a clean group of its size would is treated as
# contamination and down-weighted by the posterior probability that it is
# clean given that anchor count. There is no hand-set cut-off on the weight:
# with many anchors (or a large group) the posterior goes to 0 and this is a
# hard filter, with few anchors it stays near 1 and the result is plain DiM.
#
# Three routes, picked from the pool and the anchors alone (info["route"]):
#
#   "unpaired"  pos and neg are separate sets of texts (refusal, sycophancy).
#               tolerant_vote: bimodal splits along the leading principal
#               directions of the class-centred pool; the side of a split
#               that the anchors avoid is down-weighted, the most separated
#               such split first. A split with anchors spread over both sides
#               is structure of the clean data and is left alone -- and
#               nothing less separated than it is touched afterwards.
#   "pairs"     pos[i] and neg[j] hold the same content (translation). The
#               pairing is not declared: recover_pairs reads it off the
#               activations (mutual nearest neighbours) and accepts it only
#               if it matches the anchor examples to each other. pair_rule
#               then works on the pair differences pos[i] - neg[j].
#   "crossed"   paired, and the two rows of a pair differ in a dominant
#               nuisance factor (persona: the Yes/No answer token, which is
#               5-50x longer than the persona direction). Recognised when the
#               two rows of nearly every anchor pair lie on opposite sides of
#               a bimodal split. pair_strat_vote filters broken pairs inside
#               each orientation and averages the two orientations with equal
#               weight, so that the nuisance factor cancels.
#
# What it needs, and where it stops working:
#   * About 10 trusted rows per class. With 5 it mostly falls back to plain
#     DiM; the crossed route cannot be certified with fewer than 7 pairs.
#   * Paired data: the anchors must be complete examples (both rows of the
#     same example). With anchors drawn separately per class the pairing is
#     not recognised and the unpaired route is taken.
#   * Up to TOL (10%) of the anchors may themselves be bad rows.
#   * Label flips are not handled: a flipped row is an ordinary row of the
#     other class, not a separate group.
#   * The paired routes recognise a broken pair only if pos and neg rows
#     were replaced independently (the two rows then hold different content).
#   * Contamination has to form a group that is more separated than the clean
#     data's own structure; weak, diffuse contamination is left in.
#
# Self-contained (torch only). All constants are below; none is tuned per
# model or dataset. Run `python soft_vote.py` for a synthetic smoke test.

import math
from typing import List, Optional, Tuple

import torch

F = torch.nn.functional

K_PCS = 5              # leading principal directions searched for two-group structure
MIN_SHARE = 0.05       # a mixture component with a smaller share of the rows is not a group
MIN_KEEP = 0.2         # never remove so much that less than this share of a class (or of the pairs) is left
TOL = 0.1              # assumed largest share of bad anchors per class (0 = every anchor is trusted fully)
GATE_ALPHA = 0.05      # level of every "this few anchors in a clean group?" binomial test
PRIOR = 0.5            # prior probability that a group is clean (neutral)
PAIR_KS = (0, 1, 2, 5, 10, 20)   # numbers of leading directions projected out before matching pos rows to neg rows
MIN_FOUND = 0.7        # a pairing is used only if it is found for at least this share of the anchor examples


# --- Building blocks ----------------------------------------------------------

def split_1d(s: torch.Tensor):
    """Two-component equal-variance Gaussian mixture on 1-D scores, started
    from the 2-means split. Returns (significant, threshold, share of the
    high component, separation of the two means in within-component sd).
    `significant` = the mixture beats a single Gaussian in BIC and both
    components hold at least MIN_SHARE of the rows."""
    n = s.shape[0]
    if n < 20:
        return False, 0.0, 0.0, 0.0
    xs, _ = torch.sort(s.double())
    cs, cs2 = torch.cumsum(xs, 0), torch.cumsum(xs ** 2, 0)
    k = torch.arange(1, n, device=s.device, dtype=torch.double)
    ssl = cs2[:-1] - cs[:-1] ** 2 / k
    ssr = (cs2[-1] - cs2[:-1]) - (cs[-1] - cs[:-1]) ** 2 / (n - k)
    j = int(torch.argmin(ssl + ssr))
    thr = float((xs[j] + xs[j + 1]) / 2)
    x = s.double()
    hi = x > thr
    pi = float(hi.double().mean())
    mu1, mu2 = float(x[~hi].mean()), float(x[hi].mean())
    var = float(((x[~hi] - mu1) ** 2).sum() + ((x[hi] - mu2) ** 2).sum()) / n
    var_tot = float(x.var(unbiased=False))
    if var <= 0 or var_tot <= 0:
        return False, thr, pi, 0.0
    for _ in range(40):
        l1 = math.log(max(1 - pi, 1e-12)) - (x - mu1) ** 2 / (2 * var)
        l2 = math.log(max(pi, 1e-12)) - (x - mu2) ** 2 / (2 * var)
        r = torch.sigmoid(l2 - l1)
        pi = float(r.mean())
        if pi < 1e-6 or pi > 1 - 1e-6:
            break
        mu1 = float(((1 - r) * x).sum() / (1 - r).sum())
        mu2 = float((r * x).sum() / r.sum())
        var = max(float(((1 - r) * (x - mu1) ** 2 + r * (x - mu2) ** 2).mean()), 1e-12 * var_tot)
    l1 = math.log(max(1 - pi, 1e-12)) - (x - mu1) ** 2 / (2 * var)
    l2 = math.log(max(pi, 1e-12)) - (x - mu2) ** 2 / (2 * var)
    ll2 = float(torch.logsumexp(torch.stack([l1, l2]), 0).sum()) - 0.5 * n * math.log(2 * math.pi * var)
    ll1 = -0.5 * n * (math.log(2 * math.pi * var_tot) + 1)
    bic1, bic2 = -2 * ll1 + 2 * math.log(n), -2 * ll2 + 4 * math.log(n)
    sep = abs(mu2 - mu1) / var ** 0.5
    if mu2 < mu1:
        mu1, mu2, pi = mu2, mu1, 1 - pi
    sig = bic2 < bic1 and min(pi, 1 - pi) >= MIN_SHARE and mu2 > mu1
    if sig:
        thr = (mu1 + mu2) / 2 + var * math.log(max(1 - pi, 1e-12) / max(pi, 1e-12)) / (mu2 - mu1)
    return sig, thr, pi, sep


def top_pcs(X: torch.Tensor, k: int, iters: int = 15, extra: int = 5) -> torch.Tensor:
    """k leading right singular vectors of X (rows already centred), by
    subspace iteration from a fixed start followed by a Rayleigh-Ritz step.
    Columns sorted by singular value. Deterministic given X."""
    g = torch.Generator(device="cpu").manual_seed(0)
    V = torch.randn(X.shape[1], k + extra, generator=g).to(X.device)

    def orth(W):
        G = (W.T @ W).double()
        G = G + 1e-10 * torch.diagonal(G).mean() * torch.eye(G.shape[0], device=G.device, dtype=G.dtype)
        Lc = torch.linalg.cholesky(G)
        return torch.linalg.solve_triangular(Lc, W.double().T, upper=False).T.float()

    V = orth(V)
    for _ in range(iters):
        V = orth(X.T @ (X @ V))
    B = X @ V
    _ev, Q = torch.linalg.eigh((B.T @ B).double())
    Q = Q.flip(1)[:, :k].float()
    return V @ Q


def leading_scores(X: torch.Tensor, k: int) -> torch.Tensor:
    """Scores of the rows of X (centred) on their k leading principal
    directions, exact: eigen-decomposition of the n x n Gram matrix in double
    precision. Used where top_pcs' single-precision iteration is not accurate
    enough (pair differences with one dominant direction)."""
    Xd = X.double()
    ev, U = torch.linalg.eigh(Xd @ Xd.T)
    return U.flip(1)[:, :k] * ev.flip(0)[:k].clamp_min(0).sqrt()


def _binom_cdf(a: int, m: int, q: float) -> float:
    """P[Binomial(m, q) <= a]."""
    return min(1.0, sum(math.comb(m, i) * q ** i * (1 - q) ** (m - i) for i in range(0, a + 1)))


def _binom_sf(a: int, m: int, q: float) -> float:
    """P[Binomial(m, q) >= a]."""
    return sum(math.comb(m, j) * q ** j * (1 - q) ** (m - j) for j in range(a, m + 1))


def _loglik(a: int, m: int, p: float) -> float:
    """log of p^a (1 - p)^(m - a), with 0 * log 0 = 0."""
    out = 0.0
    if a > 0:
        out += a * math.log(p) if p > 0 else -math.inf
    if m - a > 0:
        out += (m - a) * math.log(1 - p) if p < 1 else -math.inf
    return out


def group_posterior(a_list, m_list, q_list, tol, prior=PRIOR, eps=0.0, hard=False, alpha=None):
    """Posterior probability that a group of rows is clean, given how many
    anchors of each class lie in it. Per class: `a` of the class's `m`
    anchors are in the group, which holds a share `q` of the class's rows.

        group is clean : an anchor lies in it with probability q
        group is noise : an anchor lies in it only if it is itself a bad row
                         (or, for overlapping groups, by the overlap `eps`);
                         that rate r is unknown and taken at its most likely
                         value in [eps, max(tol, eps)]: r = clip(a/m, eps, max(tol, eps))
        posterior = sigmoid(logit(prior) + sum over classes of
                            log[ q^a (1-q)^(m-a) / r^a (1-r)^(m-a) ])

    tol = 0, eps = 0: a group without anchors gets (1-q)^m / ((1-q)^m + 1)
    at the neutral prior, a group with any anchor is certainly clean.

    hard  : a class with more than max(tol, eps) * m of its anchors in the
            group certifies it (tol is a limit on the count, not only on r).
    alpha : a group that holds anchors is judged noise only if a clean group
            of its size would hold this few with probability below alpha.
    Returns (posterior, [r per class])."""
    z, rs, certified, tail, any_anchor = math.log(prior / (1 - prior)), [], False, 1.0, False
    for a, m, q in zip(a_list, m_list, q_list):
        if m == 0:
            rs.append(0.0)
            continue
        q = min(max(q, 0.0), 1.0)
        hi = max(tol, eps)
        if hard and a > hi * m + 1e-9:
            certified = True
        any_anchor = any_anchor or a > 0
        tail *= _binom_cdf(a, m, q)
        r = min(max(a / m, eps), hi)
        rs.append(r)
        num, den = _loglik(a, m, q), _loglik(a, m, r)
        if num == -math.inf and den == -math.inf:
            continue
        z += num - den                      # den = -inf, num finite: +inf (anchors in it, none allowed: clean)
    if alpha is not None and any_anchor and tail >= alpha:
        certified = True
    if certified or z == math.inf:
        return 1.0, rs
    if z == -math.inf:
        return 0.0, rs
    return 1 / (1 + math.exp(-max(min(z, 700), -700))), rs


def tail_overlap(sep: float, pi_far: float) -> float:
    """Share of the near component of a fitted two-Gaussian mixture that lies
    beyond the threshold, i.e. the chance that a row of the near group is
    counted in the far group. sep = distance of the means in within-group sd."""
    pi_far = min(max(pi_far, 1e-6), 1 - 1e-6)
    z = sep / 2 + math.log((1 - pi_far) / pi_far) / max(sep, 1e-6)
    return min(max(0.5 * math.erfc(z / math.sqrt(2)), 1e-12), 0.5)


def _far_group_weight(a: int, m: int, q: float, eps: float, tol: float, prior: float):
    """Weight of a far group of pair differences that holds `a` of the `m`
    anchor pairs: the smaller of the posterior with the overlap alone and the
    one that also allows a share tol of bad anchors. Returns (weight, r)."""
    ww, (r,) = group_posterior([a], [m], [q], 0.0, prior, eps=eps)
    if tol > 0:
        ww_t, (r_t,) = group_posterior([a], [m], [q], tol, prior, eps=eps)
        if ww_t < ww:
            ww, r = ww_t, r_t
    return ww, r


def weighted_mean_diff(pos, neg, w_pos, w_neg):
    return (w_pos @ pos) / w_pos.sum() - (w_neg @ neg) / w_neg.sum()


def _long(idx, device):
    return torch.tensor(list(idx), dtype=torch.long, device=device)


# --- Route "unpaired" ---------------------------------------------------------

def tolerant_vote(pos, neg, a_pos, a_neg, tol=TOL, prior=PRIOR, rounds=4, log=None):
    """Per-row weights (w_pos, w_neg) for pools without a pairing.

    Each round: bimodal splits (split_1d) of the kept rows along the K_PCS
    leading principal directions of the class-centred pool. For both sides of
    every split, group_posterior from the anchor counts (hard limit tol,
    gate GATE_ALPHA). A side judged noise is a candidate; a split with no
    such side is certified clean structure and raises the bar: only
    candidates MORE separated than every certified split are acted on, the
    most separated first. One group is down-weighted per round, and anchors
    inside it stop being anchors."""
    dev = pos.device
    kp = torch.ones(pos.shape[0], dtype=torch.bool, device=dev)       # rows still used to look for groups
    kn = torch.ones(neg.shape[0], dtype=torch.bool, device=dev)
    wp = torch.ones(pos.shape[0], device=dev)
    wn = torch.ones(neg.shape[0], device=dev)
    ap, an = _long(a_pos, dev), _long(a_neg, dev)
    legit_sep = 0.0
    for _ in range(rounds):
        mp, mn = pos[kp].mean(0), neg[kn].mean(0)
        V = top_pcs(torch.cat([pos[kp] - mp, neg[kn] - mn], 0), K_PCS)
        splits = []
        for k in range(K_PCS):
            sp, sn = (pos - mp) @ V[:, k], (neg - mn) @ V[:, k]
            sig, thr, _pi, sep = split_1d(torch.cat([sp[kp], sn[kn]]))
            if sig:
                splits.append((k, sp > thr, sn > thr, sep))
        m_p, m_n = int(ap.numel()), int(an.numel())
        n_kp, n_kn = float(kp.sum()), float(kn.sum())
        cands = []
        for k, hp, hn, sep in splits:
            ap_hi, an_hi = int(hp[ap].sum()), int(hn[an].sum())
            qp_hi, qn_hi = float((hp & kp).sum()) / n_kp, float((hn & kn).sum()) / n_kn
            post_hi, _ = group_posterior([ap_hi, an_hi], [m_p, m_n], [qp_hi, qn_hi], tol, prior, hard=True, alpha=GATE_ALPHA)
            post_lo, _ = group_posterior([m_p - ap_hi, m_n - an_hi], [m_p, m_n], [1 - qp_hi, 1 - qn_hi], tol, prior,
                                         hard=True, alpha=GATE_ALPHA)
            if post_hi < 0.5 and post_hi <= post_lo:
                bad_p, bad_n, w = hp & kp, hn & kn, post_hi
            elif post_lo < 0.5:
                bad_p, bad_n, w = ~hp & kp, ~hn & kn, post_lo
            else:
                legit_sep = max(legit_sep, sep)     # anchors spread over both sides as clean rows would be
                continue
            cands.append((sep, k, bad_p, bad_n, w))
        cands = sorted([c for c in cands if c[0] > legit_sep], key=lambda c: -c[0])
        acted = False
        for sep, k, bad_p, bad_n, w in cands:
            q_p, q_n = float(bad_p.sum()) / n_kp, float(bad_n.sum()) / n_kn
            if q_p + q_n == 0:
                continue
            new_p, new_n = kp & ~bad_p, kn & ~bad_n
            if int(new_p.sum()) < MIN_KEEP * pos.shape[0] or int(new_n.sum()) < MIN_KEEP * neg.shape[0]:
                continue
            wp[bad_p] *= w
            wn[bad_n] *= w
            if log is not None:
                log.append(("mode", k, round(q_p, 3), round(q_n, 3), round(w, 4), round(sep, 2), round(legit_sep, 2),
                            int(bad_p[ap].sum()), int(bad_n[an].sum())))
            kp, kn, acted = new_p, new_n, True
            ap, an = ap[kp[ap]], an[kn[an]]
            break
        if not acted:
            break
    return wp, wn


# --- Is the pool paired? --------------------------------------------------------

def _similarities(pos, neg):
    """For every k in PAIR_KS: cosine similarity between every pos row and
    every neg row after removing the k leading principal directions of the
    class-centred pool (a shared nuisance factor hides the content)."""
    Pc, Nc = pos - pos.mean(0), neg - neg.mean(0)
    V = top_pcs(torch.cat([Pc, Nc], 0), max(PAIR_KS))
    for k in PAIR_KS:
        A, B = (Pc - (Pc @ V[:, :k]) @ V[:, :k].T, Nc - (Nc @ V[:, :k]) @ V[:, :k].T) if k else (Pc, Nc)
        yield k, F.normalize(A, dim=1) @ F.normalize(B, dim=1).T


def _mutual_nearest(S):
    """(I, J): pos row I[t] and neg row J[t] are each other's most similar row."""
    nn_pn, nn_np = S.argmax(1), S.argmax(0)
    I = (nn_np[nn_pn] == torch.arange(S.shape[0], device=S.device)).nonzero().flatten()
    return I, nn_pn[I]


def recover_pairs(pos, neg, a_pos, a_neg, log=None):
    """Recovers which pos row belongs to which neg row, or returns None if
    the anchors do not certify a pairing.

    A match = two rows that are each other's nearest neighbour across the
    classes. For each k in PAIR_KS, c_k = matches with both rows in the
    anchor sets; k* maximises it. The pool counts as paired if
        P[Binomial(m_pos, m_neg / n_neg) >= c_k*] <= GATE_ALPHA / len(PAIR_KS)
    (m_neg / n_neg bounds the chance that an arbitrary row's partner falls
    into the other class's anchor set) and c_k* >= MIN_FOUND * m_pos.

    Returns (I, J, anchors): pos[I[t]] belongs to neg[J[t]], `anchors` = the
    positions t that are anchor examples. Anchor rows are matched among the
    anchors of the other class only; rows without a match are left out."""
    dev = pos.device
    isp = torch.zeros(pos.shape[0], dtype=torch.bool, device=dev)
    isn = torch.zeros(neg.shape[0], dtype=torch.bool, device=dev)
    isp[_long(a_pos, dev)] = True
    isn[_long(a_neg, dev)] = True
    best = None
    for k, S in _similarities(pos, neg):
        I, J = _mutual_nearest(S)
        c = int((isp[I] & isn[J]).sum())
        e = int((isp[I] ^ isn[J]).sum())            # anchor rows matched to a row outside the anchors
        if best is None or (c, int(I.numel())) > (best[0], best[1]):
            best = (c, int(I.numel()), k, S, e)
    c, n_mut, k, S, e = best
    p = _binom_sf(c, len(a_pos), min(1.0, len(a_neg) / neg.shape[0]))
    alpha = GATE_ALPHA / len(PAIR_KS)
    paired = p <= alpha and c >= MIN_FOUND * len(a_pos) - 1e-9
    if log is not None:
        log.append(("paired?", k, c, len(a_pos), round(p, 6), n_mut, paired, e))
    if not paired:
        return None
    S = S.clone()
    blocked = isp[:, None] ^ isn[None, :]           # an anchor row may only match an anchor row
    S[blocked] = -2.0
    I, J = _mutual_nearest(S)
    ok = ~blocked[I, J]
    I, J = I[ok], J[ok]
    anchors = (isp[I] & isn[J]).nonzero().flatten().tolist()
    if log is not None:
        log.append(("matched", int(I.numel()), len(anchors)))
    return I, J, anchors


# --- Route "crossed" ------------------------------------------------------------

def crossed_split(pos, neg, a_idx, tol=TOL, log=None):
    """Looks for a crossed factor in row-aligned pools (pos[i] belongs to
    neg[i]; a_idx = anchor pairs): a bimodal split on which the two rows of
    a pair lie on OPPOSITE sides. A split that follows the pair's content
    puts both rows on the same side instead.

    Certified if, with o = anchor pairs on opposite sides out of m:
        m - o <= tol * m
        P[Binomial(m, 1/2) >= o] <= GATE_ALPHA / K_PCS
        every (class, side) cell holds more than tol * m anchors
    The last condition matters when some anchors are bad: with the same rows
    replaced in both classes the class direction itself splits each centred
    class into clean and replaced rows in opposite order, and only the bad
    anchors would show the second orientation. With the constants above this
    needs at least 7 anchor pairs.

    Returns (split or None, w_pos, w_neg): the most separated certified split
    as (high-side mask of pos rows, high-side mask of neg rows), and
    tolerant_vote's weights for the aligned pools."""
    dev = pos.device
    wp, wn = tolerant_vote(pos, neg, a_idx, a_idx, tol=tol, log=log)
    kp, kn = wp > 0.5, wn > 0.5
    a_t = _long(a_idx, dev)
    m = len(a_idx)
    mp, mn = pos[kp].mean(0), neg[kn].mean(0)
    V = top_pcs(torch.cat([pos[kp] - mp, neg[kn] - mn], 0), K_PCS)
    best = None
    for k in range(K_PCS):
        sp, sn = (pos - mp) @ V[:, k], (neg - mn) @ V[:, k]
        sig, thr, _pi, sep = split_1d(torch.cat([sp[kp], sn[kn]]))
        if not sig:
            continue
        hp, hn = sp > thr, sn > thr
        a_ph, a_nh = int(hp[a_t].sum()), int(hn[a_t].sum())
        cells = (a_ph, m - a_ph, a_nh, m - a_nh)
        o = int((hp[a_t] != hn[a_t]).sum())
        p = _binom_sf(o, m, 0.5)
        ok = p <= GATE_ALPHA / K_PCS and (m - o) <= int(tol * m + 1e-9) and min(cells) > tol * m
        if log is not None:
            log.append(("crossed?", k, round(sep, 2), o, m, round(p, 4), cells, ok))
        if ok and (best is None or sep > best[0]):
            best = (sep, hp, hn)
    return (None if best is None else best[1:]), wp, wn


def pair_strat_vote(pos, neg, a_idx, v0, hi_pos, hi_neg, tol=TOL, prior=PRIOR, log=None):
    """Direction for row-aligned pools with a crossed factor (hi_pos / hi_neg
    = each row's side of it, from crossed_split).

        D_i = pos_i - neg_i = (+/- factor direction) + target direction + noise     intact pair
                            = the same plus the difference of two unrelated texts   either row replaced
    1. Pairs whose two rows lie on the SAME side cannot be intact: one group,
       weighted by the posterior that it is clean given its anchor count.
    2. The other pairs form two strata (pos row on the high / low side).
       Inside each: score = log squared distance of D_i from the stratum's
       anchor mean (anchors scored leave-one-out). If the scores are bimodal,
       the far group gets the posterior that it is clean.
    3. Direction = mean of the two strata's weighted means of D with EQUAL
       stratum weights: the factor enters as +T in one stratum and -T in the
       other and cancels only then. (With the kept pairs' own shares, a 3%
       imbalance leaks a factor term as long as the target direction.)

    Returns (direction, pair weights). Falls back to v0 if a stratum is empty."""
    dev = pos.device
    lab_p, lab_n = hi_pos.long(), hi_neg.long()
    n = pos.shape[0]
    if int(lab_p.max()) == 0:
        return v0, torch.ones(n, device=dev)
    Dm = pos - neg
    a_t = _long(a_idx, dev)
    same = lab_p == lab_n
    lab = torch.where(same, torch.full_like(lab_p, -1), lab_p)
    w = torch.ones(n, device=dev)
    a_same = int(same[a_t].sum())
    q_same = float(same.float().mean())
    if q_same > 0:
        ws, _ = group_posterior([a_same], [len(a_idx)], [q_same], tol, prior)
        if log is not None:
            log.append(("same_side", a_same, len(a_idx), round(q_same, 3), round(ws, 4)))
        if ws < 0.5:
            w[same] = ws
    isa = torch.zeros(n, dtype=torch.bool, device=dev)
    isa[a_t] = True
    for cl in (0, 1):
        rows = (lab == cl) & ~isa
        an = a_t[lab[a_t] == cl]
        m = int(an.numel())
        if m < 2 or int(rows.sum()) < 20:
            continue
        A = Dm[an]
        c_a = A.mean(0)
        c_loo = (A.sum(0, keepdim=True) - A) / (m - 1)
        sc = torch.log(((Dm[rows] - c_a) ** 2).sum(1))
        sc_loo = torch.log(((A - c_loo) ** 2).sum(1))
        sig, thr, pi, sep = split_1d(sc)
        if not sig:
            continue
        far = sc > thr
        a_far = sc_loo > thr
        a = int(a_far.sum())
        q = min(max(float(far.float().mean()), 1e-6), 1 - 1e-6)
        eps = tail_overlap(sep, pi)
        ww, r = _far_group_weight(a, m, q, eps, tol, prior)
        if log is not None:
            log.append(("pairs", cl, a, m, round(q, 3), round(eps, 4), round(ww, 4), round(sep, 2)))
        if ww >= 0.5:
            continue
        w[rows.nonzero().flatten()[far]] = ww
        if a > 0:
            w[an[a_far]] = ww + (1 - ww) * eps / r
    parts = []
    for cl in (0, 1):
        r_ = lab == cl
        if float(w[r_].sum()) <= 0:
            return v0, w
        parts.append((w[r_] @ Dm[r_]) / w[r_].sum())
    return 0.5 * (parts[0] + parts[1]), w


# --- Route "pairs" --------------------------------------------------------------

def _refine(Z, hi, iters=10):
    """Classification EM of a two-component common-covariance mixture on the
    rows Z (n x K), started at the split `hi`: the linear score that
    separates the two groups best given their common spread. Returns (score
    weights, threshold, share of the high group, separation) of the last
    significant step, or None if the first step gives no bimodal score."""
    Z = Z.double()
    K = Z.shape[1]
    best = None
    for _ in range(iters):
        if int(hi.sum()) < 2 or int((~hi).sum()) < 2:
            break
        m1, m0 = Z[hi].mean(0), Z[~hi].mean(0)
        Zc = torch.cat([Z[hi] - m1, Z[~hi] - m0])
        C = Zc.T @ Zc / Zc.shape[0]
        C = C + 1e-6 * torch.diagonal(C).mean() * torch.eye(K, dtype=C.dtype, device=C.device)
        w = torch.linalg.solve(C, m1 - m0)
        s = Z @ w
        sig, thr, pi, sep = split_1d(s)
        if not sig:
            break
        new = s > thr
        best = (w, thr, pi, sep)
        if bool((new == hi).all()):
            break
        hi = new
    return best


def _subspace_candidate(Dm, rows):
    """The most separated two-group structure of Dm[rows] inside their K_PCS
    leading principal directions, found without the anchors: for each leading
    direction, the split along it refined by _refine; the refined split with
    the largest separation wins. Returns (separation, high-group membership
    over the rows, mixture share of the high group) or None."""
    Z = leading_scores(Dm[rows] - Dm[rows].mean(0), K_PCS)
    best = None
    for k in range(K_PCS):
        _sig, thr, _pi, _sep = split_1d(Z[:, k])
        r = _refine(Z, Z[:, k] > thr)
        if r is None:
            continue
        w_, thr2, pi, sep = r
        if best is None or sep > best[0]:
            best = (sep, (Z.double() @ w_) > thr2, pi)
    return best


def pair_rule(Dm, a_idx, tol=TOL, prior=PRIOR, rounds=3, log=None):
    """Weights for the pair differences Dm[i] = pos_i - neg_i (a_idx = anchor
    pairs). Each round, until a step removes nothing:

    Step 1 -- one direction: anchors' mean -> pool's mean. If the pool's
      scores along it are bimodal, the far group gets the posterior that it
      is clean (anchors scored leave-one-out against the same threshold).
    Step 2 -- only if step 1 removed nothing: the most separated two-group
      structure of the kept pairs in their K_PCS leading principal directions
      (_subspace_candidate; the anchors are ordinary rows there, so the number
      of anchors in a group is Binomial(m, share) if the group is clean). The
      group with too few anchors is removed only if
        (a) that count is significant: P[Binomial(m, q) <= a] < GATE_ALPHA, and
        (b) the group is more separated than the most separated structure of
            the pairs that would remain.
      Step 1 points at a contaminating group if there is one and at nothing
      otherwise; step 2 searches, and a search also finds the clean data's own
      structure -- hence the test and the ordering rule. Without (a) the
      rule removed clean groups in a large share of small-anchor draws.

    An anchor pair inside a removed group is there by overlap (a good pair)
    or because it is bad: its weight is ww + (1 - ww) * eps / r, and it stops
    being an anchor once that is below 0.5."""
    dev = Dm.device
    n = Dm.shape[0]
    keep = torch.ones(n, dtype=torch.bool, device=dev)
    w = torch.ones(n, device=dev)
    isa = torch.zeros(n, dtype=torch.bool, device=dev)
    a_t = _long(a_idx, dev)
    isa[a_t] = True

    def drop_anchors(a_rows, ww, eps, r):
        nonlocal a_t
        wa = ww + (1 - ww) * eps / r
        w[a_rows] *= wa
        if wa < 0.5:
            isa[a_rows] = False                     # no longer anchors; they are not pool rows either
            keep[a_rows] = False
            gone = torch.zeros(n, dtype=torch.bool, device=dev)
            gone[a_rows] = True
            a_t = a_t[~gone[a_t]]

    def step_direction(pool, m):
        A = Dm[a_t]
        mu_pool, c_a = Dm[pool].mean(0), A.mean(0)
        delta = mu_pool - c_a
        s = (Dm[pool] - c_a) @ (delta / delta.norm())
        sig, thr, pi, sep = split_1d(s)
        if not sig:
            return False
        c_loo = (A.sum(0, keepdim=True) - A) / (m - 1)
        s_loo = ((A - c_loo) * F.normalize(mu_pool[None] - c_loo, dim=1)).sum(1)
        a_far = s_loo > thr
        a = int(a_far.sum())
        far = s > thr
        q = min(max(float(far.float().mean()), 1e-6), 1 - 1e-6)
        eps = tail_overlap(sep, pi)
        ww, r = _far_group_weight(a, m, q, eps, tol, prior)
        rows = pool.nonzero().flatten()[far]
        if log is not None:
            log.append(("genpair", a, round(q, 3), round(eps, 4), round(ww, 4), round(sep, 2), round(r, 4), "direction"))
        if ww >= 0.5 or int(keep.sum()) - len(rows) < MIN_KEEP * n:
            return False
        w[rows] *= ww
        keep[rows] = False
        if a > 0:
            drop_anchors(a_t[a_far], ww, eps, r)
        return True

    def step_subspace(pool, m):
        R = pool | isa
        cand = _subspace_candidate(Dm, R)
        if cand is None:
            return False
        sep, hi, pi = cand
        idx = R.nonzero().flatten()
        anch = isa[idx]
        a_hi, q_hi = int(hi[anch].sum()), float(hi.float().mean())
        t_hi, t_lo = _binom_cdf(a_hi, m, q_hi), _binom_cdf(m - a_hi, m, 1 - q_hi)
        if t_hi <= t_lo:
            far, a, q, pi_far, tail = hi, a_hi, q_hi, pi, t_hi
        else:
            far, a, q, pi_far, tail = ~hi, m - a_hi, 1 - q_hi, 1 - pi, t_lo
        q = min(max(q, 1e-6), 1 - 1e-6)
        eps = tail_overlap(sep, pi_far)
        ww, r = _far_group_weight(a, m, q, eps, tol, prior)
        rows = idx[far & ~anch]
        ok = tail < GATE_ALPHA and ww < 0.5 and int(keep.sum()) - len(rows) >= MIN_KEEP * n
        sep_rest = None
        if ok:                                      # (b): must stand out from what the data keeps without it
            rest = R.clone()
            rest[idx[far]] = False
            nxt = _subspace_candidate(Dm, rest) if int(rest.sum()) >= 20 else None
            sep_rest = 0.0 if nxt is None else float(nxt[0])
            ok = sep > sep_rest
        if log is not None:
            log.append(("genpair", a, round(q, 3), round(eps, 4), round(ww, 4), round(sep, 2), round(r, 4), "subspace",
                        float(f"{tail:.2e}"), ok, None if sep_rest is None else round(sep_rest, 2)))
        if not ok:
            return False
        w[rows] *= ww
        keep[rows] = False
        if a > 0:
            drop_anchors(idx[far & anch], ww, eps, r)
        return True

    for _ in range(rounds):
        m = int(a_t.numel())
        pool = keep & ~isa
        if int(pool.sum()) < 20 or m < 2:
            break
        if not (step_direction(pool, m) or step_subspace(pool, m)):
            break
    return w


# --- Entry point ----------------------------------------------------------------

def soft_vote_dim(
    pos: torch.Tensor,
    neg: torch.Tensor,
    trusted_pos_idx: List[int],
    trusted_neg_idx: List[int],
    tol: float = TOL,
    log: Optional[list] = None,
) -> Tuple[torch.Tensor, dict]:
    """DiM direction from a possibly contaminated pos/neg pool and a small
    trusted subset of each class's row indices (see the header of this file
    for the method and its limits).

    pos, neg: (n_pos, d) and (n_neg, d) activations. trusted_*_idx: rows
    known to be clean. For paired data pass complete examples: both rows of
    the same example, in any order.

    Returns (direction, info): a unit vector and
        info["route"]  "unpaired" | "pairs" | "crossed"
        info["w_pos"], info["w_neg"]
                       per-row weights in [0, 1]. On the paired routes the
                       two rows of a pair share one weight and rows without a
                       partner have weight 0. ("crossed": the direction is the
                       equal-weight mean over the two strata, not one weighted
                       mean with these weights.)
        info["pairs"]  None, or (I, J): pos[I[t]] was matched to neg[J[t]]
    As with any reweighting here, check how many rows were kept (e.g.
    (info["w_pos"] > 0.5).sum()) before trusting the result.

    `log`: pass a list to collect one tuple per decision (which split, how
    many anchors in it, the weight it got)."""
    pos, neg = pos.float(), neg.float()
    a_pos, a_neg = [int(i) for i in trusted_pos_idx], [int(i) for i in trusted_neg_idx]

    rec = recover_pairs(pos, neg, a_pos, a_neg, log=log)
    if rec is None or len(rec[2]) < 2:
        w_pos, w_neg = tolerant_vote(pos, neg, a_pos, a_neg, tol=tol, log=log)
        v = weighted_mean_diff(pos, neg, w_pos, w_neg)
        return F.normalize(v, dim=0), {"route": "unpaired", "w_pos": w_pos, "w_neg": w_neg, "pairs": None}

    I, J, anchors = rec
    P, N = pos[I], neg[J]                           # row-aligned from here on
    split, wp, wn = crossed_split(P, N, anchors, tol=tol, log=log)
    if split is not None:
        v, w = pair_strat_vote(P, N, anchors, weighted_mean_diff(P, N, wp, wn), split[0], split[1], tol=tol, log=log)
        route = "crossed"
    else:
        Dm = P - N
        w = pair_rule(Dm, anchors, tol=tol, log=log)
        v = (w @ Dm) / w.sum()
        route = "pairs"
    w_pos = torch.zeros(pos.shape[0], device=pos.device)
    w_neg = torch.zeros(neg.shape[0], device=neg.device)
    w_pos[I], w_neg[J] = w, w
    return F.normalize(v, dim=0), {"route": route, "w_pos": w_pos, "w_neg": w_neg, "pairs": (I, J)}


if __name__ == "__main__":
    # Synthetic smoke test (no model needed): Gaussian pools in d = 512 with
    # 40% of each class replaced by rows from one shared off-domain cluster,
    # 10 trusted rows per class. Not a result -- just shows the call.
    g = torch.Generator().manual_seed(0)
    d, n, frac, m = 512, 300, 0.4, 10
    target = torch.zeros(d)
    target[0] = 4.0
    pos = torch.randn(n, d, generator=g) + target
    neg = torch.randn(n, d, generator=g)
    clean = F.normalize(pos.mean(0) - neg.mean(0), dim=0)
    kept_pos, kept_neg = torch.ones(n, dtype=torch.bool), torch.ones(n, dtype=torch.bool)
    shift = torch.randn(d, generator=g)             # the contaminating cluster, away from both classes
    n_bad = int(frac * n)
    pos[:n_bad] = torch.randn(n_bad, d, generator=g) + 6 * F.normalize(shift, dim=0)
    neg[n_bad // 2:n_bad + n_bad // 2] = torch.randn(n_bad, d, generator=g) + 6 * F.normalize(shift, dim=0)
    kept_pos[:n_bad] = False
    kept_neg[n_bad // 2:n_bad + n_bad // 2] = False
    a_pos = list(range(n - m, n))                   # untouched rows of each class
    a_neg = list(range(n - m, n))

    def angle(u):
        return float(torch.rad2deg(torch.acos((u @ clean).clamp(-1, 1))))

    plain = F.normalize(pos.mean(0) - neg.mean(0), dim=0)
    anchor_only = F.normalize(pos[a_pos].mean(0) - neg[a_neg].mean(0), dim=0)
    untouched = F.normalize(pos[kept_pos].mean(0) - neg[kept_neg].mean(0), dim=0)   # the best a filter can do
    vote, info = soft_vote_dim(pos, neg, a_pos, a_neg)
    print(f"angle to the clean direction (deg): plain {angle(plain):.1f}, anchors alone {angle(anchor_only):.1f}, "
          f"soft vote {angle(vote):.1f}, untouched rows only {angle(untouched):.1f}")
    print(f"route {info['route']}; kept {int((info['w_pos'] > 0.5).sum())} / {n} pos and "
          f"{int((info['w_neg'] > 0.5).sum())} / {n} neg rows "
          f"({int(kept_pos.sum())} / {int(kept_neg.sum())} were not replaced)")
