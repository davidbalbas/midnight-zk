use std::{
    marker::PhantomData,
    mem::size_of,
    ops::{Add, Mul},
};

use ff::{Field, PrimeField, WithSmallOrderMulGroup};
use midnight_curves::fft::compute_twiddles;
use rayon::{
    iter::{
        IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator,
        IntoParallelRefMutIterator, ParallelIterator,
    },
    slice::ParallelSliceMut,
};

use crate::{
    plonk::{ConstraintSystem, Expression},
    poly::{EvaluationDomain, LagrangeCoeff, Polynomial},
    utils::arithmetic::eval_polynomial,
};

/// Degree of `expr` as a polynomial in the *folded* variables.
///
/// Folding takes a linear combination of the witness (advice and instance
/// columns), so those have degree 1. Fixed columns and selectors belong to the
/// circuit, are identical in every folded instance, and have degree 0. This is
/// what distinguishes it from [`Expression::degree`], which measures the degree
/// in `X` and therefore counts fixed columns too.
fn witness_degree<F: Field>(expr: &Expression<F>) -> usize {
    expr.evaluate(
        &|_| 0,
        &|_| 0,
        &|_| 0,
        &|_| 1,
        &|_| 1,
        &|a| a,
        &|a, b| a.max(b),
        &|a, b| a + b,
        &|a, _| a,
    )
}

/// Degree `d` of the PLONK numerator as a polynomial in the folded variables.
///
/// The folded variables are everything [`FoldingProverTrace`] combines
/// linearly: the witness polynomials (advice, instance, permutation products,
/// lookup helpers / aggregators / multiplicities, trash polynomials) *and* the
/// challenges `beta`, `gamma`, `theta`, `trash_challenge`, `y`. Because the
/// challenges are folded as well, `d` is in general larger than
/// `cs.degree()`: every identity carries one extra factor `y_i`, and a
/// compressed lookup input `theta_i * f_i + beta` has degree 2 where
/// `cs.degree()` sees degree 1.
///
/// This is what fixes the degree of the folding polynomials: for `k` folded
/// instances `G` has degree at most `d * (k - 1)` and the quotient
/// `K = G / Z_k` has degree at most `d * (k - 1) - k`.
///
/// The cases below mirror, identity by identity, what
/// `Evaluator::evaluate_numerator_prepared` computes.
pub(crate) fn folding_degree<F: PrimeField>(cs: &ConstraintSystem<F>) -> usize {
    // Every identity is multiplied by its own challenge `y_i`.
    let with_y = |d: usize| d + 1;

    // Custom gates: y_i * gate_i.
    let gates = cs
        .gates
        .iter()
        .flat_map(|gate| gate.polynomials().iter())
        .map(|poly| with_y(witness_degree(poly)))
        .max()
        .unwrap_or(0);

    // Permutation argument.
    let n_perm_columns = cs.permutation.columns.len();
    let permutation = if n_perm_columns == 0 {
        0
    } else {
        // l_last * (z^2 - z)
        let boundary = with_y(2);
        // l_active * (z(wX) * prod_i (v_i + beta * s_i + gamma) - z(X) * prod_i (...)).
        // Each factor has degree 1, whatever the type of column `v_i`.
        let chunk_len = cs.degree() - 2;
        let product = with_y(1 + chunk_len.min(n_perm_columns));
        boundary.max(product)
    };

    // Lookups, chunked exactly as the evaluator chunks them.
    let lookups = cs
        .lookups
        .iter()
        .map(|lookup| {
            let lookup = lookup.chunk_by_degree(cs.degree());
            // A compressed expression `sum_i theta_i * e_i + beta`.
            let compressed = |exprs: &[Expression<F>]| {
                exprs.iter().map(|e| 1 + witness_degree(e)).max().unwrap_or(0).max(1)
            };

            // h * prod_j (f_j + beta) - sum_j prod_{k != j} (f_k + beta)
            let helper = lookup
                .input_expression_chunks()
                .iter()
                .map(|chunk| with_y(1 + chunk.iter().map(|e| compressed(e)).sum::<usize>()))
                .max()
                .unwrap_or(0);

            // l_active * ((Z(wX) - Z(X) - s * sum_i h_i) * (t + beta) + m)
            let selector = witness_degree(lookup.selector_expression());
            let accumulator = with_y(1 + selector + compressed(lookup.table_expressions()));

            helper.max(accumulator)
        })
        .max()
        .unwrap_or(0);

    // Trashcans: compressed - (1 - q) * trash, where `compressed` is a Horner
    // evaluation in `trash_challenge`, so the i-th of m expressions is
    // multiplied by trash_challenge^(m - 1 - i).
    let trashcans = cs
        .trashcans
        .iter()
        .map(|trash| {
            let exprs = trash.constraint_expressions();
            let m = exprs.len();
            let compressed = exprs
                .iter()
                .enumerate()
                .map(|(i, e)| witness_degree(e) + (m - 1 - i))
                .max()
                .unwrap_or(0);
            with_y(compressed.max(1))
        })
        .max()
        .unwrap_or(0);

    [gates, permutation, lookups, trashcans].into_iter().max().unwrap()
}

/// Number of points of the folding domain used to fold `nb_folded` instances
/// of the circuit `cs`: the points that determine the folding quotient, given
/// the largest degree of a constraint of the circuit in the folded variables.
///
/// It bounds the work of the folding prover per row of the circuit. Only the
/// constraints of that largest degree are evaluated on all of these points,
/// though; every other constraint is evaluated on the points its own degree
/// calls for.
pub fn folding_extended_len<F: PrimeField>(cs: &ConstraintSystem<F>, nb_folded: usize) -> usize {
    FoldingDomain::new(cs, nb_folded).extended_len()
}

/// A single logup (LogUp) trace in folding form: polys in Lagrange form.
pub(crate) struct FoldingLogupTrace<F: PrimeField> {
    pub multiplicities: Polynomial<F, LagrangeCoeff>,
    pub helper_polys: Vec<Polynomial<F, LagrangeCoeff>>,
    pub aggregator_poly: Polynomial<F, LagrangeCoeff>,
}

/// A single PLONK prover trace, as the protogalaxy folding works on it.
///
/// *Every* polynomial is kept in Lagrange (evaluation) form: folding evaluates
/// the PLONK numerator on the rows of the circuit, and that is also the form
/// in which the prover computes and commits to these polynomials, so a trace
/// is never converted.
///
/// Coefficient form is still needed for the polynomial openings, but only for
/// the single *folded* trace; see `into_prover_trace`.
pub(crate) struct FoldingProverTrace<F: PrimeField> {
    pub advice_polys: Vec<Polynomial<F, LagrangeCoeff>>,
    pub instance_polys: Vec<Polynomial<F, LagrangeCoeff>>,
    pub lookups: Vec<FoldingLogupTrace<F>>,
    pub trash_polys: Vec<Polynomial<F, LagrangeCoeff>>,
    /// Flattened permutation product polynomials (one per set).
    pub perm_polys: Vec<Polynomial<F, LagrangeCoeff>>,
    pub beta: F,
    pub gamma: F,
    pub theta: Vec<F>,
    pub trash_challenge: F,
    pub y: Vec<F>,
}

impl<F: PrimeField> FoldingProverTrace<F> {
    /// Create a zero-valued trace with the same dimensions as `other`.
    pub fn zero_like(other: &Self) -> Self {
        // All buffers share the domain size. Take it from whichever family is
        // non-empty: a trace need not have advice columns.
        let n = other.poly_values().first().map_or(0, |slot: &&[F]| slot.len());

        let zero = || Polynomial {
            values: vec![F::ZERO; n],
            _marker: PhantomData,
        };

        let lookups = other
            .lookups
            .iter()
            .map(|l| FoldingLogupTrace {
                multiplicities: zero(),
                helper_polys: l.helper_polys.iter().map(|_| zero()).collect(),
                aggregator_poly: zero(),
            })
            .collect();

        FoldingProverTrace {
            advice_polys: (0..other.advice_polys.len()).map(|_| zero()).collect(),
            instance_polys: (0..other.instance_polys.len()).map(|_| zero()).collect(),
            lookups,
            trash_polys: (0..other.trash_polys.len()).map(|_| zero()).collect(),
            perm_polys: (0..other.perm_polys.len()).map(|_| zero()).collect(),
            beta: F::ZERO,
            gamma: F::ZERO,
            theta: vec![F::ZERO; other.theta.len()],
            trash_challenge: F::ZERO,
            y: vec![F::ZERO; other.y.len()],
        }
    }

    /// Every polynomial value buffer of the trace, in a fixed canonical order.
    ///
    /// Traces of the same shape always flatten to the same sequence of buffer
    /// lengths, which is what lets the folding transform be applied
    /// coordinate-wise without knowing anything about the PLONK structure.
    pub(crate) fn poly_values(&self) -> Vec<&[F]> {
        let mut v: Vec<&[F]> = Vec::new();
        v.extend(self.advice_polys.iter().map(|p| p.values.as_slice()));
        v.extend(self.instance_polys.iter().map(|p| p.values.as_slice()));
        for l in self.lookups.iter() {
            v.push(l.multiplicities.values.as_slice());
            v.extend(l.helper_polys.iter().map(|p| p.values.as_slice()));
            v.push(l.aggregator_poly.values.as_slice());
        }
        v.extend(self.trash_polys.iter().map(|p| p.values.as_slice()));
        v.extend(self.perm_polys.iter().map(|p| p.values.as_slice()));
        v
    }

    /// Mutable counterpart of [`Self::poly_values`], in the same order.
    fn poly_values_mut(&mut self) -> Vec<&mut [F]> {
        let mut v: Vec<&mut [F]> = Vec::new();
        v.extend(self.advice_polys.iter_mut().map(|p| p.values.as_mut_slice()));
        v.extend(self.instance_polys.iter_mut().map(|p| p.values.as_mut_slice()));
        for l in self.lookups.iter_mut() {
            v.push(l.multiplicities.values.as_mut_slice());
            v.extend(l.helper_polys.iter_mut().map(|p| p.values.as_mut_slice()));
            v.push(l.aggregator_poly.values.as_mut_slice());
        }
        v.extend(self.trash_polys.iter_mut().map(|p| p.values.as_mut_slice()));
        v.extend(self.perm_polys.iter_mut().map(|p| p.values.as_mut_slice()));
        v
    }

    /// The scalar challenges of the trace, in a fixed canonical order.
    ///
    /// These fold exactly like polynomial coordinates, so the transform treats
    /// them as a handful of extra columns.
    pub(crate) fn challenges(&self) -> Vec<F> {
        let mut v = vec![self.beta, self.gamma];
        v.extend_from_slice(&self.theta);
        v.push(self.trash_challenge);
        v.extend_from_slice(&self.y);
        v
    }

    /// Inverse of [`Self::challenges`].
    fn set_challenges(&mut self, c: &[F]) {
        let n_theta = self.theta.len();
        assert_eq!(c.len(), 3 + n_theta + self.y.len());
        self.beta = c[0];
        self.gamma = c[1];
        self.theta.copy_from_slice(&c[2..2 + n_theta]);
        self.trash_challenge = c[2 + n_theta];
        self.y.copy_from_slice(&c[3 + n_theta..]);
    }
}

impl<F: PrimeField> Add<&FoldingProverTrace<F>> for FoldingProverTrace<F> {
    type Output = Self;

    fn add(mut self, rhs: &FoldingProverTrace<F>) -> Self {
        self.advice_polys
            .par_iter_mut()
            .zip(rhs.advice_polys.par_iter())
            .for_each(|(a, b)| *a = a.clone() + b);
        self.instance_polys
            .par_iter_mut()
            .zip(rhs.instance_polys.par_iter())
            .for_each(|(a, b)| *a = a.clone() + b);
        for (l, r) in self.lookups.iter_mut().zip(rhs.lookups.iter()) {
            l.multiplicities = l.multiplicities.clone() + &r.multiplicities;
            l.helper_polys
                .iter_mut()
                .zip(r.helper_polys.iter())
                .for_each(|(a, b)| *a = a.clone() + b);
            l.aggregator_poly = l.aggregator_poly.clone() + &r.aggregator_poly;
        }
        self.trash_polys
            .par_iter_mut()
            .zip(rhs.trash_polys.par_iter())
            .for_each(|(a, b)| *a = a.clone() + b);
        self.perm_polys
            .par_iter_mut()
            .zip(rhs.perm_polys.par_iter())
            .for_each(|(a, b)| *a = a.clone() + b);
        self.beta += rhs.beta;
        self.gamma += rhs.gamma;
        self.theta
            .iter_mut()
            .zip(rhs.theta.iter())
            .for_each(|(a, b)| *a += b);
        self.trash_challenge += rhs.trash_challenge;
        self.y
            .iter_mut()
            .zip(rhs.y.iter())
            .for_each(|(a, b)| *a += b);
        self
    }
}

impl<F: PrimeField> Mul<F> for FoldingProverTrace<F> {
    type Output = Self;

    fn mul(mut self, scalar: F) -> Self {
        self.advice_polys
            .par_iter_mut()
            .for_each(|p| *p = p.clone() * scalar);
        self.instance_polys
            .par_iter_mut()
            .for_each(|p| *p = p.clone() * scalar);
        for l in self.lookups.iter_mut() {
            l.multiplicities = l.multiplicities.clone() * scalar;
            l.helper_polys
                .iter_mut()
                .for_each(|p| *p = p.clone() * scalar);
            l.aggregator_poly = l.aggregator_poly.clone() * scalar;
        }
        self.trash_polys
            .par_iter_mut()
            .for_each(|p| *p = p.clone() * scalar);
        self.perm_polys
            .par_iter_mut()
            .for_each(|p| *p = p.clone() * scalar);
        self.beta *= scalar;
        self.gamma *= scalar;
        self.theta.iter_mut().for_each(|c| *c *= scalar);
        self.trash_challenge *= scalar;
        self.y.iter_mut().for_each(|c| *c *= scalar);
        self
    }
}

/// Computes all 2^|v| subset-product combinations.
///
/// `pow_vec(v)[i]` = product of `v[j]` for each bit `j` set in `i`.
pub(crate) fn pow_vec<F: Field>(vector: &[F]) -> Vec<F> {
    let mut res = vec![F::ONE];
    for x in vector {
        let extended: Vec<F> = res.iter().map(|v| *v * x).collect();
        res.extend(extended);
    }
    res
}

/// Generic linear combination `∑ scalars[i] * elements[i]` via Horner's method.
///
/// Filters out zero-scalar terms and uses in-place Horner accumulation to
/// avoid cloning the buffer multiple times.
pub(crate) fn linear_combination<F, T>(mut buffer: T, elements: &[&T], scalars: &[F]) -> T
where
    F: Field,
    T: for<'a> Add<&'a T, Output = T> + Mul<F, Output = T>,
{
    assert_eq!(elements.len(), scalars.len());

    let (elements, scalars): (Vec<&T>, Vec<&F>) = elements
        .iter()
        .zip(scalars.iter())
        .filter(|(_, s)| !s.is_zero_vartime())
        .unzip();

    let k = elements.len();
    let mut scalars_owned: Vec<F> = scalars.into_iter().cloned().collect();
    scalars_owned.push(F::ONE);

    let mut c = F::ZERO;
    for i in 0..k {
        buffer = buffer * c;
        buffer = buffer + elements[i];
        c = scalars_owned[i] * scalars_owned[i + 1].invert().unwrap();
    }
    buffer * c
}

/// Evaluates the Lagrange basis polynomials of `domain` at `beta`.
///
/// `result[i] = L_i(beta) = Z_n(beta) * ω^i / (n * (beta - ω^i))`
pub(crate) fn eval_lagrange_on_beta<F: PrimeField + WithSmallOrderMulGroup<3>>(
    domain: &EvaluationDomain<F>,
    beta: &F,
) -> Vec<F> {
    let n = domain.n as usize;
    let omega = domain.get_omega();
    let n_fe = F::from(n as u64);
    let fixed = (beta.pow([n as u64]) - F::ONE) * n_fe.invert().unwrap();

    let mut omegas = Vec::with_capacity(n);
    omegas.push(F::ONE);
    for _ in 1..n {
        let last = *omegas.last().unwrap();
        omegas.push(last * omega);
    }

    omegas
        .into_par_iter()
        .map(|wi| fixed * wi * (*beta - wi).invert().unwrap())
        .collect()
}

// ─────────────────────────────────────────────────────────────────────────────
// Folding domain and column-wise folding transform
//
// The k input traces are interpolated over H = ⟨ω⟩, |H| = k, into
//
//     W(x) = ∑_i L_i(x)·wᵢ,
//
// and the prover needs G(x) = ⟨β, nu(W(x))⟩ at enough points to recover the
// quotient K = G / Z_H. Its degree is at most d·(k-1) - k, with d the
// `folding_degree`, so `deg K + 1` points are necessary and sufficient. Every
// point costs one evaluation of the whole PLONK numerator and one copy of the
// trace, so the number of points is what the prover pays for.
//
// The points are s cosets α_0·H, …, α_{s-1}·H of H, with s = ⌈(deg K + 1)/k⌉
// the smallest number of cosets that determines K. Nothing requires s to be a
// power of two: both directions below only ever use FFTs of size k, *inside* a
// coset, and treat the s cosets by plain linear algebra. (An extended domain
// ⟨ω_e⟩ ⊃ H of size 2^e, as used for the PLONK quotient, would force s up to
// the next power of two — e.g. 8 cosets where 5 are enough.)
//
// Batching. Writing the inputs as a k × M matrix A (row i = trace i), the
// output is the matrix product
//
//     B[t][m] = ∑_i L_i(x_t) · A[i][m]
//
// so B[·][m] depends only on A[·][m]: the computation is M independent
// applications of the *same* linear map
//
//     T = (evaluate on the cosets) ∘ (interpolate over H) : F^k → F^{s·k}.
//
// `batch_traces` applies T to the k basis vectors eᵢ and then re-expands by
// linearity, which flattens a structured map into a dense s·k × k matrix —
// costing s·k²·M multiply-adds and re-reading every input trace s·k times.
//
// Applying T directly to the M data columns is quasilinear: evaluating a
// degree-<k polynomial on α_r·H is a coefficient twist plus a size-k DFT,
//
//     W_m(α_r ω^j) = ∑_i (c_i α_r^i) ω^{ij}.
//
// Per column: one size-k inverse DFT and s size-k forward DFTs, i.e.
// O(s·k·log k) instead of O(s·k²).
//
// Quotient. Z_H is constant on a coset, Z_H(α_r ω^j) = α_r^k - 1, so the
// evaluations of K come from those of G by one division per coset. To
// interpolate K, split it by residue of the exponent modulo k:
//
//     K(X) = ∑_{i<k} X^i · K_i(X^k),        deg K_i < s.
//
// On the coset α_r·H the inner argument is the constant u_r = α_r^k, hence
//
//     K(α_r ω^j) = ∑_i (α_r^i K_i(u_r)) ω^{ij},
//
// and a size-k inverse DFT of the coset's values, untwisted by α_r^{-i}, yields
// K_i(u_r) for every i. Each K_i is then interpolated from its s values at the
// (pairwise distinct) points u_0, …, u_{s-1}.
// ─────────────────────────────────────────────────────────────────────────────

/// Target working-set size for one coordinate block, in bytes.
///
/// A block of `B` coordinates touches `E·B` output scalars; keeping that
/// resident while the block is processed turns the scatter into sequential
/// writes per output row.
const BLOCK_TARGET_BYTES: usize = 256 * 1024;

/// Serial radix-2 DIT FFT of size `2^log_n`, using precomputed twiddles.
///
/// Deliberately serial: this runs inside an already-parallel loop over
/// coordinate blocks, and the transforms are tiny (size `k`). Mirrors
/// `best_fft_with_twiddles` butterfly-for-butterfly so the convention matches
/// `EvaluationDomain` exactly.
fn fft_serial<F: Field>(a: &mut [F], twiddles: &[F], log_n: u32) {
    if log_n == 0 {
        return;
    }
    let n = a.len();
    debug_assert_eq!(n, 1 << log_n);

    for i in 0..n {
        let ri = i.reverse_bits() >> (usize::BITS - log_n);
        if i < ri {
            a.swap(ri, i);
        }
    }

    let mut chunk = 2usize;
    let mut twiddle_chunk = n / 2;
    for _ in 0..log_n {
        for coeffs in a.chunks_mut(chunk) {
            let (left, right) = coeffs.split_at_mut(chunk / 2);

            // Case when the twiddle factor is one.
            let (x0, left) = left.split_at_mut(1);
            let (y0, right) = right.split_at_mut(1);
            let t = y0[0];
            y0[0] = x0[0];
            x0[0] += t;
            y0[0] -= t;

            for (i, (x, y)) in left.iter_mut().zip(right.iter_mut()).enumerate() {
                let mut t = *y;
                t *= twiddles[(i + 1) * twiddle_chunk];
                *y = *x;
                *x += t;
                *y -= t;
            }
        }
        chunk *= 2;
        twiddle_chunk /= 2;
    }
}

/// The points the folding prover works on, for `k` folded instances: the
/// domain `H` of size `k` over which the instances are interpolated, and the
/// `s` cosets `α_r·H` of it on which the numerator is evaluated.
///
/// Point `t = r·k + j` of the domain is `α_r·ω^j`; see [`Self::points`].
pub(crate) struct FoldingDomain<F> {
    log_k: u32,
    k: usize,
    /// Number of cosets of `H`.
    s: usize,
    /// Generator of `H`.
    omega: F,
    omega_tw: Vec<F>,
    omega_inv_tw: Vec<F>,
    k_inv: F,
    /// `shifts[r] = α_r`
    shifts: Vec<F>,
    /// `twist[r][i] = α_r^i`
    twist: Vec<Vec<F>>,
    /// `z_h[r] = α_r^k - 1`, the value of `Z_H` on the whole coset `α_r·H`.
    z_h: Vec<F>,
    /// `coset_basis[r]` holds the `s` coefficients of the Lagrange basis
    /// polynomial `ℓ_r` over the points `u_q = α_q^k`, i.e. `ℓ_r(u_q) = δ_rq`.
    coset_basis: Vec<Vec<F>>,
}

impl<F: PrimeField> FoldingDomain<F> {
    /// The domain to fold `nb_folded` instances of the circuit `cs`.
    ///
    /// It has the fewest cosets that determine the quotient `K = G / Z_H`, of
    /// degree at most `d·(nb_folded - 1) - nb_folded` with `d` the
    /// [`folding_degree`].
    ///
    /// With fewer points the interpolated polynomial is only an alias of `K`:
    /// it agrees with `K` on the evaluation points and nowhere else, so it does
    /// not satisfy the folding identity `E(beta) = Z_H(gamma) * K(gamma)` and
    /// its commitment cannot be opened to the right value at `gamma`.
    pub(crate) fn new(cs: &ConstraintSystem<F>, nb_folded: usize) -> Self {
        assert!(nb_folded.is_power_of_two());
        let d = folding_degree(cs);

        // Number of coefficients of K.
        let k_len = (d * (nb_folded - 1) + 1).saturating_sub(nb_folded);
        Self::with_cosets(nb_folded.trailing_zeros(), k_len.div_ceil(nb_folded).max(1))
    }

    /// The domain with `|H| = 2^log_k` and `s` cosets. The first cosets of a
    /// domain are the cosets of every domain with fewer of them.
    pub(crate) fn with_cosets(log_k: u32, s: usize) -> Self {
        assert!(log_k <= F::S);
        assert!(s >= 1);
        let k = 1usize << log_k;

        // ω = ROOT_OF_UNITY^(2^(S - log_k)), of order k. Same generator as
        // `EvaluationDomain` uses for a domain of that size.
        let mut omega = F::ROOT_OF_UNITY;
        for _ in log_k..F::S {
            omega = omega.square();
        }
        let (omega_tw, omega_inv_tw) = if log_k == 0 {
            (Vec::new(), Vec::new())
        } else {
            (
                compute_twiddles(&omega, log_k),
                compute_twiddles(&omega.invert().unwrap(), log_k),
            )
        };

        // α_r = g^(r+1), with g a generator of F*. Then u_r = α_r^k =
        // g^(k·(r+1)) and, as k·s is far below the order of g, the u_r are
        // pairwise distinct and different from 1: the cosets α_r·H are pairwise
        // disjoint, and disjoint from H (where Z_H vanishes).
        let g = F::MULTIPLICATIVE_GENERATOR;
        let mut shifts = Vec::with_capacity(s);
        let mut alpha = g;
        for _ in 0..s {
            shifts.push(alpha);
            alpha *= g;
        }

        let twist: Vec<Vec<F>> = shifts
            .iter()
            .map(|alpha| {
                let mut pows = Vec::with_capacity(k);
                let mut p = F::ONE;
                for _ in 0..k {
                    pows.push(p);
                    p *= alpha;
                }
                pows
            })
            .collect();

        let u: Vec<F> = shifts.iter().map(|alpha| alpha.pow_vartime([k as u64])).collect();
        let z_h: Vec<F> = u.iter().map(|u_r| *u_r - F::ONE).collect();

        // ℓ_r(U) = ∏_{q≠r} (U - u_q) / (u_r - u_q)
        let coset_basis = (0..s)
            .map(|r| {
                let mut poly = vec![F::ONE];
                let mut denom = F::ONE;
                for q in (0..s).filter(|&q| q != r) {
                    // poly ← poly · (U - u_q)
                    poly.push(F::ZERO);
                    for i in (0..poly.len()).rev() {
                        let lower = if i > 0 { poly[i - 1] } else { F::ZERO };
                        poly[i] = lower - poly[i] * u[q];
                    }
                    denom *= u[r] - u[q];
                }
                let denom_inv = denom.invert().expect("the cosets are pairwise distinct");
                poly.iter_mut().for_each(|c| *c *= denom_inv);
                poly
            })
            .collect();

        FoldingDomain {
            log_k,
            k,
            s,
            omega,
            omega_tw,
            omega_inv_tw,
            k_inv: F::from(k as u64).invert().unwrap(),
            shifts,
            twist,
            z_h,
            coset_basis,
        }
    }

    /// Number of evaluation points, `s·k`.
    pub(crate) fn extended_len(&self) -> usize {
        self.s * self.k
    }

    /// Size `k` of the base domain `H`.
    pub(crate) fn size(&self) -> usize {
        self.k
    }

    /// `log2` of the size of `H`.
    pub(crate) fn log_size(&self) -> u32 {
        self.log_k
    }

    /// Number `s` of cosets of `H`.
    pub(crate) fn cosets(&self) -> usize {
        self.s
    }

    /// The evaluation points, in order: `points()[r·k + j] = α_r·ω^j`.
    #[allow(dead_code)]
    pub(crate) fn points(&self) -> Vec<F> {
        let mut points = Vec::with_capacity(self.extended_len());
        for alpha in self.shifts.iter() {
            let mut x = *alpha;
            for _ in 0..self.k {
                points.push(x);
                x *= self.omega;
            }
        }
        points
    }

    /// `Z_H(x) = x^k - 1`.
    pub(crate) fn vanishing_at(&self, x: F) -> F {
        x.pow_vartime([self.k as u64]) - F::ONE
    }

    /// The Lagrange basis of `H` at `x`: `result[i] = L_i(x)`, where
    /// `L_i(ω^j) = δ_ij`. Defined for every `x`, including `x ∈ H`.
    pub(crate) fn lagrange_at(&self, x: F) -> Vec<F> {
        let mut column = vec![F::ZERO; self.k];
        (0..self.k)
            .map(|i| {
                column.fill(F::ZERO);
                column[i] = F::ONE;
                self.interpolate(&mut column);
                eval_polynomial(&column, x)
            })
            .collect()
    }

    /// Coefficients of the quotient `K = G / Z_H`, given the evaluations of `G`
    /// on the domain (`g_evals[t] = G(points()[t])`).
    ///
    /// The result has `s·k` coefficients and is exact as long as
    /// `deg K < s·k`.
    pub(crate) fn quotient_coeffs(&self, mut g_evals: Vec<F>) -> Vec<F> {
        assert_eq!(g_evals.len(), self.extended_len());

        // Coset by coset, turn the values of G into `K_i(u_r)` for i < k.
        for (r, coset) in g_evals.chunks_mut(self.k).enumerate() {
            // ifft: G(α_r ω^j) ↦ α_r^i · Z_H(α_r·H) · K_i(u_r)
            self.interpolate(coset);
            let alpha_inv = self.shifts[r].invert().unwrap();
            let mut scale = self.z_h[r].invert().expect("the cosets are disjoint from H");
            for c in coset.iter_mut() {
                *c *= scale;
                scale *= alpha_inv;
            }
        }

        // Interpolate each K_i from its values at u_0, …, u_{s-1}. Its m-th
        // coefficient is the coefficient of X^(i + m·k) in K.
        let mut coeffs = vec![F::ZERO; self.extended_len()];
        for (r, basis) in self.coset_basis.iter().enumerate() {
            for i in 0..self.k {
                let value = g_evals[r * self.k + i];
                for (m, b) in basis.iter().enumerate() {
                    coeffs[i + m * self.k] += value * b;
                }
            }
        }
        coeffs
    }

    /// Interpolates `column` (the `k` input values of one coordinate) over `H`,
    /// leaving its coefficients in `column`.
    #[inline]
    pub(crate) fn interpolate(&self, column: &mut [F]) {
        fft_serial(column, &self.omega_inv_tw, self.log_k);
        for x in column.iter_mut() {
            *x *= self.k_inv;
        }
    }

    /// Evaluates the interpolant whose coefficients are in `coeffs` on coset
    /// `r`: `out[j] = W(α_r ω^j)`.
    #[inline]
    pub(crate) fn evaluate_coset(&self, r: usize, coeffs: &[F], out: &mut [F]) {
        for ((o, c), tw) in out.iter_mut().zip(coeffs.iter()).zip(self.twist[r].iter()) {
            *o = *c * tw;
        }
        fft_serial(out, &self.omega_tw, self.log_k);
    }

    /// Evaluates the interpolant whose coefficients are in `coeffs` on the
    /// whole domain, writing `out[r·k + j] = W(α_r ω^j)`.
    ///
    /// `buf` is scratch of length `k`.
    #[inline]
    fn evaluate_all(&self, coeffs: &[F], buf: &mut [F], out: &mut [F]) {
        for (r, out) in out.chunks_mut(self.k).enumerate() {
            let tw = &self.twist[r];
            for i in 0..self.k {
                buf[i] = coeffs[i] * tw[i];
            }
            fft_serial(buf, &self.omega_tw, self.log_k);
            out.copy_from_slice(buf);
        }
    }

    /// As [`Self::evaluate_all`], but scattering straight into the output rows
    /// at coordinate `m` — avoids a per-coordinate staging buffer.
    #[inline]
    fn evaluate_all_into_rows(&self, coeffs: &[F], buf: &mut [F], rows: &mut [&mut [F]], m: usize) {
        for (r, rows) in rows.chunks_mut(self.k).enumerate() {
            let tw = &self.twist[r];
            for i in 0..self.k {
                buf[i] = coeffs[i] * tw[i];
            }
            fft_serial(buf, &self.omega_tw, self.log_k);
            for (row, v) in rows.iter_mut().zip(buf.iter()) {
                row[m] = *v;
            }
        }
    }
}

/// Splits `rows` (the `E` output buffers of one polynomial slot) into
/// per-coordinate-block views, so that blocks can be processed in parallel
/// while each thread holds an exclusive `&mut` into every row.
fn split_into_blocks<'a, F>(
    rows: Vec<&'a mut [F]>,
    len: usize,
    block: usize,
) -> Vec<(usize, Vec<&'a mut [F]>)> {
    let mut blocks = Vec::with_capacity(len.div_ceil(block));
    let mut rest = rows;
    let mut off = 0;
    while off < len {
        let take = block.min(len - off);
        let mut here = Vec::with_capacity(rest.len());
        let mut next = Vec::with_capacity(rest.len());
        for r in rest {
            let (a, b) = r.split_at_mut(take);
            here.push(a);
            next.push(b);
        }
        blocks.push((off, here));
        rest = next;
        off += take;
    }
    blocks
}

/// Number of coordinates per block, given `ext_len` output rows.
fn block_size<F>(ext_len: usize) -> usize {
    (BLOCK_TARGET_BYTES / (ext_len * size_of::<F>())).max(1)
}

/// Re-groups the polynomial buffers of the output traces by slot:
/// `result[p][t]` is the buffer of slot `p` in output trace `t`.
fn regroup_by_slot<F: PrimeField>(
    out_traces: &mut [FoldingProverTrace<F>],
    n_slots: usize,
) -> Vec<Vec<&mut [F]>> {
    let mut per_slot: Vec<Vec<&mut [F]>> =
        (0..n_slots).map(|_| Vec::with_capacity(out_traces.len())).collect();
    for trace in out_traces.iter_mut() {
        let slots = trace.poly_values_mut();
        assert_eq!(slots.len(), n_slots);
        for (p, slice) in slots.into_iter().enumerate() {
            per_slot[p].push(slice);
        }
    }
    per_slot
}

/// Folds the scalar challenges of the traces through the column transform.
///
/// There are only a handful of these, so they get the straightforward
/// staged-buffer treatment.
fn fold_challenges<F: PrimeField>(
    domain: &FoldingDomain<F>,
    traces: &[&FoldingProverTrace<F>],
    out_traces: &mut [FoldingProverTrace<F>],
) {
    let ext_len = domain.extended_len();
    let per_trace: Vec<Vec<F>> = traces.iter().map(|t| t.challenges()).collect();
    let n_ch = per_trace[0].len();

    let mut column = vec![F::ZERO; domain.k];
    let mut buf = vec![F::ZERO; domain.k];
    let mut out = vec![F::ZERO; ext_len];
    let mut folded: Vec<Vec<F>> = (0..ext_len).map(|_| vec![F::ZERO; n_ch]).collect();

    for c in 0..n_ch {
        for (i, x) in column.iter_mut().enumerate() {
            *x = per_trace[i][c];
        }
        domain.interpolate(&mut column);
        domain.evaluate_all(&column, &mut buf, &mut out);
        for (t, v) in out.iter().enumerate() {
            folded[t][c] = *v;
        }
    }

    for (trace, ch) in out_traces.iter_mut().zip(folded.iter()) {
        trace.set_challenges(ch);
    }
}

/// Interpolates `k` traces over `H`, returning one `FoldingProverTrace` per
/// point of the folding domain, in the order of [`FoldingDomain::points`].
///
/// Same contract as [`batch_traces`], but transposes the loop nest: each input
/// scalar is read once instead of once per point, and the per-coordinate
/// combination is done with FFTs rather than densely — `Θ(s·k·M·log k)`
/// instead of `Θ(s·k²·M)`.
///
/// The prover itself no longer materialises the traces at the points of the
/// domain (see `evaluator.rs`); this is what `PG_CHECK_STEP6=1` checks it
/// against.
pub(crate) fn batch_traces_fft<F: PrimeField>(
    domain: &FoldingDomain<F>,
    traces: &[&FoldingProverTrace<F>],
) -> Vec<FoldingProverTrace<F>> {
    let ext_len = domain.extended_len();
    assert_eq!(
        traces.len(),
        domain.k,
        "batch_traces_fft expects exactly as many traces as the size of H"
    );

    let inputs: Vec<Vec<&[F]>> = traces.iter().map(|t| t.poly_values()).collect();
    let n_slots = inputs[0].len();
    let block = block_size::<F>(ext_len);

    let mut out_traces: Vec<FoldingProverTrace<F>> =
        (0..ext_len).map(|_| FoldingProverTrace::zero_like(traces[0])).collect();

    for (p, rows) in regroup_by_slot(&mut out_traces, n_slots).into_iter().enumerate() {
        let slot_inputs: Vec<&[F]> = inputs.iter().map(|t| t[p]).collect();
        let len = slot_inputs[0].len();
        assert!(
            slot_inputs.iter().all(|s| s.len() == len),
            "input traces disagree on the length of polynomial slot {p}"
        );
        assert!(
            rows.iter().all(|r| r.len() == len),
            "output buffer length mismatch on polynomial slot {p}"
        );

        split_into_blocks(rows, len, block).into_par_iter().for_each(|(off, mut rows)| {
            let mut column = vec![F::ZERO; domain.k];
            let mut buf = vec![F::ZERO; domain.k];
            let n_local = rows[0].len();
            for m in 0..n_local {
                for (i, c) in column.iter_mut().enumerate() {
                    *c = slot_inputs[i][off + m];
                }
                domain.interpolate(&mut column);
                domain.evaluate_all_into_rows(&column, &mut buf, &mut rows, m);
            }
        });
    }

    fold_challenges(domain, traces, &mut out_traces);
    out_traces
}

/// Interpolates `k` traces over `H`, returning one `FoldingProverTrace` per
/// point of the folding domain.
///
/// At point `x_t`, the returned trace is `∑_i L_i(x_t) * traces[i]`.
///
/// Superseded by [`batch_traces_fft`], which computes the same thing in
/// `Θ(s·k·M·log k)` instead of `Θ(s·k²·M)`. Kept as the reference statement of
/// what the transform is, and as an equivalence oracle: it shares no code with
/// the fast path, the Lagrange basis being evaluated in closed form,
/// `L_i(x) = ω^i·(x^k - 1) / (k·(x - ω^i))`.
#[allow(dead_code)]
pub(crate) fn batch_traces<F: PrimeField>(
    domain: &FoldingDomain<F>,
    traces: &[&FoldingProverTrace<F>],
) -> Vec<FoldingProverTrace<F>> {
    domain
        .points()
        .into_iter()
        .map(|x| {
            let common = domain.vanishing_at(x) * domain.k_inv;
            let mut omega_i = F::ONE;
            let coeffs: Vec<F> = (0..traces.len())
                .map(|_| {
                    let l = common * omega_i * (x - omega_i).invert().unwrap();
                    omega_i *= domain.omega;
                    l
                })
                .collect();
            let buf = FoldingProverTrace::zero_like(traces[0]);
            linear_combination(buf, traces, &coeffs)
        })
        .collect()
}

/// Folds `traces` into a single trace at `gamma` via Lagrange interpolation:
/// `∑_i L_i(gamma) · traces[i]`.
pub(crate) fn fold_traces<F: PrimeField>(
    domain: &FoldingDomain<F>,
    traces: &[&FoldingProverTrace<F>],
    gamma: &F,
) -> FoldingProverTrace<F> {
    assert_eq!(traces.len(), domain.k);
    let weights = domain.lagrange_at(*gamma);
    let inputs: Vec<Vec<&[F]>> = traces.iter().map(|t| t.poly_values()).collect();

    let mut folded = FoldingProverTrace::zero_like(traces[0]);
    // Rows per task: small enough for the output chunk to stay in cache while
    // the traces are streamed through it one after the other.
    const CHUNK: usize = 1 << 12;
    folded.poly_values_mut().into_par_iter().enumerate().for_each(|(c, out)| {
        out.par_chunks_mut(CHUNK).enumerate().for_each(|(chunk, out)| {
            let start = chunk * CHUNK;
            for (cols, weight) in inputs.iter().zip(weights.iter()) {
                let input = &cols[c][start..start + out.len()];
                for (o, v) in out.iter_mut().zip(input.iter()) {
                    *o += *v * weight;
                }
            }
        });
    });

    let n_challenges = traces[0].challenges().len();
    let mut challenges = vec![F::ZERO; n_challenges];
    for (trace, weight) in traces.iter().zip(weights.iter()) {
        for (c, v) in challenges.iter_mut().zip(trace.challenges().iter()) {
            *c += *v * weight;
        }
    }
    folded.set_challenges(&challenges);
    folded
}

#[cfg(test)]
mod tests {
    use midnight_curves::Fq;

    use super::*;

    /// Dimensions of a synthetic [`FoldingProverTrace`].
    #[derive(Clone, Copy)]
    struct Shape {
        n: usize,
        advice: usize,
        instance: usize,
        lookups: usize,
        helpers_per_lookup: usize,
        trash: usize,
        perm_sets: usize,
        n_theta: usize,
        n_y: usize,
    }

    /// A trace of the given shape filled with pseudorandom values.
    ///
    /// Values come from an in-field linear recurrence rather than `Fq::random`
    /// so the test stays cheap. They are dense (neither zero nor one), so none
    /// of the zero/one fast paths in the polynomial operators are hit, and the
    /// zero-scalar filter in [`linear_combination`] never fires.
    fn pseudorandom(shape: &Shape, seed: u64) -> FoldingProverTrace<Fq> {
        let mut state = Fq::from(seed).square() + Fq::from(0x9e37_79b9_7f4a_7c15);
        let mult = Fq::from(0x5851_f42d_4c95_7f2d);
        let incr = Fq::from(0x1405_7b7e_f767_814f);
        let mut vals = move |len: usize| {
            (0..len)
                .map(|_| {
                    state = state * mult + incr;
                    state
                })
                .collect::<Vec<Fq>>()
        };
        macro_rules! poly {
            () => {
                Polynomial {
                    values: vals(shape.n),
                    _marker: PhantomData,
                }
            };
        }

        FoldingProverTrace {
            advice_polys: (0..shape.advice).map(|_| poly!()).collect(),
            instance_polys: (0..shape.instance).map(|_| poly!()).collect(),
            lookups: (0..shape.lookups)
                .map(|_| FoldingLogupTrace {
                    multiplicities: poly!(),
                    helper_polys: (0..shape.helpers_per_lookup).map(|_| poly!()).collect(),
                    aggregator_poly: poly!(),
                })
                .collect(),
            trash_polys: (0..shape.trash).map(|_| poly!()).collect(),
            perm_polys: (0..shape.perm_sets).map(|_| poly!()).collect(),
            beta: vals(1)[0],
            gamma: vals(1)[0],
            theta: vals(shape.n_theta),
            trash_challenge: vals(1)[0],
            y: vals(shape.n_y),
        }
    }

    /// Assert two traces are equal coordinate by coordinate.
    fn assert_traces_eq(a: &FoldingProverTrace<Fq>, b: &FoldingProverTrace<Fq>, ctx: &str) {
        let (pa, pb) = (a.poly_values(), b.poly_values());
        assert_eq!(pa.len(), pb.len(), "{ctx}: number of polynomials differs");
        for (p, (sa, sb)) in pa.iter().zip(pb.iter()).enumerate() {
            assert_eq!(
                sa.len(),
                sb.len(),
                "{ctx}: length of polynomial {p} differs"
            );
            for (m, (x, y)) in sa.iter().zip(sb.iter()).enumerate() {
                assert!(x == y, "{ctx}: polynomial {p} differs at coordinate {m}");
            }
        }
        let (ca, cb) = (a.challenges(), b.challenges());
        assert_eq!(ca.len(), cb.len(), "{ctx}: number of challenges differs");
        for (c, (x, y)) in ca.iter().zip(cb.iter()).enumerate() {
            assert!(x == y, "{ctx}: challenge {c} differs");
        }
    }

    /// Pseudorandom field elements, from the same kind of in-field recurrence
    /// as [`pseudorandom`].
    fn pseudorandom_scalars(len: usize, seed: u64) -> Vec<Fq> {
        let mut state = Fq::from(seed).square() + Fq::from(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|_| {
                state = state * Fq::from(0x5851_f42d_4c95_7f2d) + Fq::from(0x1405_7b7e_f767_814f);
                state
            })
            .collect()
    }

    /// Numbers of cosets the tests sweep: powers of two and not, since nothing
    /// in the folding domain may depend on the count being a power of two.
    const COSET_COUNTS: [usize; 6] = [1, 2, 3, 5, 7, 8];

    /// [`batch_traces_fft`] must agree with the dense [`batch_traces`] exactly.
    ///
    /// Both compute the same linear map, so this is a strict equality check, not
    /// an approximate one. The two share no code: the dense path evaluates the
    /// Lagrange basis in closed form at each point, so this also pins down the
    /// order of the points and the FFT conventions of the fast path.
    #[test]
    fn batch_traces_fft_matches_batch_traces() {
        let shapes = [
            // A shape in the spirit of a real PLONK trace.
            Shape {
                n: 32,
                advice: 4,
                instance: 2,
                lookups: 2,
                helpers_per_lookup: 3,
                trash: 1,
                perm_sets: 3,
                n_theta: 4,
                n_y: 24,
            },
            // No lookups, no trashcans, and empty challenge vectors — exercises
            // the empty-slice paths through `challenges`/`set_challenges`.
            Shape {
                n: 16,
                advice: 3,
                instance: 1,
                lookups: 0,
                helpers_per_lookup: 0,
                trash: 0,
                perm_sets: 1,
                n_theta: 0,
                n_y: 0,
            },
        ];

        for (si, shape) in shapes.iter().enumerate() {
            for s in COSET_COUNTS {
                for log_k in 1u32..=4 {
                    let k = 1usize << log_k;
                    let domain = FoldingDomain::<Fq>::with_cosets(log_k, s);
                    let ext_len = domain.extended_len();
                    assert_eq!(ext_len, s * k);

                    let traces: Vec<FoldingProverTrace<Fq>> =
                        (0..k).map(|i| pseudorandom(shape, 1 + i as u64)).collect();
                    let refs: Vec<&FoldingProverTrace<Fq>> = traces.iter().collect();

                    let dense = batch_traces(&domain, &refs);
                    let fast = batch_traces_fft(&domain, &refs);

                    assert_eq!(dense.len(), ext_len, "dense returned the wrong count");
                    assert_eq!(fast.len(), ext_len, "fft returned the wrong count");

                    for (t, (d, f)) in dense.iter().zip(fast.iter()).enumerate() {
                        let ctx = format!("shape {si}, k {k}, s {s}, point {t}");
                        assert_traces_eq(d, f, &ctx);
                    }
                }
            }
        }
    }

    /// [`FoldingDomain::quotient_coeffs`] must recover `K` from the evaluations
    /// of `G = K · Z_H`, for every `K` of degree below the number of points.
    #[test]
    fn quotient_coeffs_recovers_the_quotient() {
        for s in COSET_COUNTS {
            for log_k in 0u32..=5 {
                let k = 1usize << log_k;
                let domain = FoldingDomain::<Fq>::with_cosets(log_k, s);

                // A full-degree K, so that every coefficient slot is exercised.
                let k_poly = pseudorandom_scalars(s * k, 7 + (s * k) as u64);
                let g_evals: Vec<Fq> = domain
                    .points()
                    .into_iter()
                    .map(|x| eval_polynomial(&k_poly, x) * domain.vanishing_at(x))
                    .collect();

                let recovered = domain.quotient_coeffs(g_evals);
                assert_eq!(recovered.len(), k_poly.len());
                for (i, (a, b)) in recovered.iter().zip(k_poly.iter()).enumerate() {
                    assert!(a == b, "k {k}, s {s}: coefficient {i} differs");
                }
            }
        }
    }

    /// The evaluation points must be pairwise distinct and outside `H`:
    /// otherwise they would not determine the quotient, or `Z_H` would vanish
    /// on them.
    #[test]
    fn points_are_distinct_and_outside_h() {
        for s in COSET_COUNTS {
            for log_k in 0u32..=5 {
                let domain = FoldingDomain::<Fq>::with_cosets(log_k, s);
                let mut points = domain.points();
                assert_eq!(points.len(), domain.extended_len());
                assert!(points.iter().all(|x| domain.vanishing_at(*x) != Fq::ZERO));
                points.sort();
                assert!(points.windows(2).all(|w| w[0] != w[1]));
            }
        }
    }

    /// [`FoldingDomain::lagrange_at`] must be the Lagrange basis of `H`.
    #[test]
    fn lagrange_at_is_the_lagrange_basis_of_h() {
        for log_k in 0u32..=5 {
            let k = 1usize << log_k;
            let domain = FoldingDomain::<Fq>::with_cosets(log_k, 1);

            // L_i(ω^j) = δ_ij
            let mut x = Fq::ONE;
            for j in 0..k {
                let basis = domain.lagrange_at(x);
                for (i, l) in basis.iter().enumerate() {
                    let expected = if i == j { Fq::ONE } else { Fq::ZERO };
                    assert!(*l == expected, "k {k}: L_{i}(w^{j}) is wrong");
                }
                x *= domain.omega;
            }

            // Outside H: interpolating a polynomial of degree < k from its
            // values on H and evaluating at x gives the polynomial at x.
            let poly = pseudorandom_scalars(k, 11 + k as u64);
            let x = pseudorandom_scalars(1, 13)[0];
            let mut omega_i = Fq::ONE;
            let mut acc = Fq::ZERO;
            for l in domain.lagrange_at(x) {
                acc += l * eval_polynomial(&poly, omega_i);
                omega_i *= domain.omega;
            }
            assert!(acc == eval_polynomial(&poly, x), "k {k}: interpolation is wrong");
        }
    }
}
