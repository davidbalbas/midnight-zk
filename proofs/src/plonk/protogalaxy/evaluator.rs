//! Evaluation of the PLONK numerator for folding.
//!
//! The folding prover needs `G(x) = ∑_j β_j · nu_j(W(x))` at the points of the
//! [`FoldingDomain`], where `W(x) = ∑_i L_i(x)·wᵢ` interpolates the `k` traces
//! and `nu_j` is the PLONK numerator at row `j`. The generic evaluator of
//! `plonk::evaluation` can do this one point at a time, on a fully
//! materialised trace `W(x)`, but that is the wrong shape for the job: it was
//! built for the PLONK quotient, which lives on an extended coset where no
//! structure of the circuit survives. Folding evaluates on the *rows* of the
//! circuit, and three things are true there that this module is built around.
//!
//! **Fixed columns are not folded.** They are the same in every instance, so
//! `W(x)` has the circuit's own fixed values at every `x`. A gate whose
//! selector is zero on a row contributes nothing on that row, at any point.
//! Each constraint graph is therefore specialised, once, for every pattern of
//! zero fixed cells that actually occurs ([`SparseGraph`]); a row then runs
//! only the operations of the gates that are active on it.
//!
//! **Every constraint vanishes on `H` separately.** `G` is a sum of
//! constraints, each of which is zero at every instance, so the quotient
//! `K = G / Z_H` is the sum of the quotients of its parts — and a part of
//! folding degree `d' < d` is determined by fewer cosets than the whole. Each
//! (row, constraint) is assigned the number of cosets its own degree calls for
//! (its *class*), is evaluated on those only, and is accumulated with the
//! parts of the same class; [`FoldingEvaluator::quotient`] interpolates one
//! quotient per class and adds them up.
//!
//! **`G` is a sum over rows.** Nothing needs a whole lifted trace at once. The
//! rows are processed in blocks small enough for the lifted values of a block
//! to stay in cache: gather the `k` traces, interpolate, and then, one coset
//! at a time, evaluate the interpolants and the constraints. The `s·k` lifted
//! traces are never materialised, which is what the memory of the prover used
//! to be made of.

use std::collections::HashMap;

use ff::{PrimeField, WithSmallOrderMulGroup};
use rayon::prelude::*;

use super::utils::{FoldingDomain, FoldingProverTrace};
use crate::{
    plonk::{
        evaluation::{FlatGraphEvaluator, FlatOp, FlatOpKind, COL_TYPE_ADVICE, COL_TYPE_FIXED},
        Any, ProvingKey,
    },
    poly::{commitment::PolynomialCommitmentScheme, LagrangeCoeff, Polynomial},
};

/// Upper bound on the number of specialised programs of one constraint graph.
///
/// Patterns are specialised in decreasing order of the number of rows they
/// cover; the rows of any pattern beyond this bound run the unspecialised
/// program, which is valid on every row.
const MAX_PROGRAMS: usize = 1024;

/// Target size, in bytes, of the lifted values of one block of rows (for one
/// coset). Chosen to sit comfortably in a core's L2 cache.
const BLOCK_TARGET_BYTES: usize = 1 << 20;

/// A read of a column cell into the values buffer of a program.
#[derive(Clone, Copy, Debug)]
struct Read {
    /// `true` for a fixed column (read from the proving key at the row's
    /// absolute index), `false` for a folded column (read from the block).
    fixed: bool,
    /// Column index: among the fixed columns, or in the [`Layout`].
    col: u32,
    rot: i32,
    dst: u32,
}

/// A constraint graph specialised for the rows on which a given set of fixed
/// cells is zero: the operations that are left once those zeros have been
/// propagated and the dead code removed.
#[derive(Debug)]
struct Program {
    reads: Vec<Read>,
    ops: Vec<FlatOp>,
    /// Buffer index of every output. An output that is identically zero points
    /// at index 0, which holds the constant zero.
    outputs: Vec<u32>,
    /// Upper bound on the degree of every output in the folded variables.
    degrees: Vec<usize>,
}

impl Program {
    /// Specialises `flat` for the rows on which `zero_read(i)` holds for the
    /// `i`-th column read.
    fn specialise<F: PrimeField>(
        flat: &FlatGraphEvaluator<F>,
        outputs: &[u32],
        zero_read: &dyn Fn(usize) -> bool,
        n_advice: usize,
    ) -> Self {
        let len = flat.values_len;
        // `zero[i]`: slot `i` is known to be zero. `alias[i]`: the slot that
        // holds the value of slot `i` (itself, unless the operation writing it
        // was simplified away). Aliases always point at a canonical slot.
        let mut zero = vec![false; len];
        let mut alias: Vec<u32> = (0..len as u32).collect();
        let mut degree = vec![0usize; len];
        // `one[i]`: slot `i` is the constant 1 (only ever true of constants;
        // a copy of one is an alias of it).
        let mut one = vec![false; len];

        assert!(flat.constants[0] == F::ZERO, "slot 0 must be the constant 0");
        for (i, c) in flat.constants.iter().enumerate() {
            zero[i] = bool::from(c.is_zero());
            one[i] = *c == F::ONE;
        }
        // The running sum of the gates starts from `previous_value`, which is
        // zero when a single proof is processed.
        zero[flat.previous_value_idx as usize] = true;

        // Challenges are folded: degree 1.
        degree[flat.beta_idx as usize] = 1;
        degree[flat.trash_challenge_idx as usize] = 1;
        for i in 0..flat.n_theta {
            degree[flat.theta_idx as usize + i] = 1;
        }
        for i in 0..flat.n_y {
            degree[flat.y_idx as usize + i] = 1;
        }
        // Fixed columns are not folded (degree 0); the witness is (degree 1).
        for (i, cr) in flat.column_reads.iter().enumerate() {
            if cr.col_type == COL_TYPE_FIXED {
                zero[cr.dst as usize] = zero_read(i);
            } else {
                degree[cr.dst as usize] = 1;
            }
        }

        let mut ops: Vec<FlatOp> = Vec::with_capacity(flat.ops.len());
        for op in &flat.ops {
            let d = op.dst as usize;
            let a = alias[op.a as usize];
            let za = zero[a as usize];
            let (da, mut set_zero, mut set_alias) = (degree[a as usize], false, None);
            match op.kind {
                FlatOpKind::Add | FlatOpKind::Sub | FlatOpKind::Mul => {
                    let b = alias[op.b as usize];
                    let zb = zero[b as usize];
                    let db = degree[b as usize];
                    match op.kind {
                        FlatOpKind::Add if za && zb => set_zero = true,
                        FlatOpKind::Add if za => set_alias = Some(b),
                        FlatOpKind::Add if zb => set_alias = Some(a),
                        FlatOpKind::Sub if za && zb => set_zero = true,
                        FlatOpKind::Sub if zb => set_alias = Some(a),
                        FlatOpKind::Sub if za => {
                            ops.push(FlatOp {
                                kind: FlatOpKind::Negate,
                                dst: op.dst,
                                a: b,
                                b: 0,
                            });
                            degree[d] = db;
                        }
                        FlatOpKind::Mul if za || zb => set_zero = true,
                        FlatOpKind::Mul if one[a as usize] => set_alias = Some(b),
                        FlatOpKind::Mul if one[b as usize] => set_alias = Some(a),
                        kind => {
                            ops.push(FlatOp {
                                kind,
                                dst: op.dst,
                                a,
                                b,
                            });
                            degree[d] = match kind {
                                FlatOpKind::Mul => da + db,
                                _ => da.max(db),
                            };
                        }
                    }
                }
                kind if za => {
                    let _ = kind;
                    set_zero = true;
                }
                kind => {
                    ops.push(FlatOp {
                        kind,
                        dst: op.dst,
                        a,
                        b: 0,
                    });
                    degree[d] = match kind {
                        FlatOpKind::Square => 2 * da,
                        _ => da,
                    };
                }
            }
            if set_zero {
                zero[d] = true;
                alias[d] = 0;
                degree[d] = 0;
            } else if let Some(target) = set_alias {
                alias[d] = target;
                degree[d] = degree[target as usize];
            }
        }

        // Dead-code elimination, from the outputs backwards.
        let outputs: Vec<u32> = outputs.iter().map(|&o| alias[o as usize]).collect();
        let degrees: Vec<usize> = outputs.iter().map(|&o| degree[o as usize]).collect();
        let mut needed = vec![false; len];
        for &o in &outputs {
            needed[o as usize] = true;
        }
        let mut kept = Vec::with_capacity(ops.len());
        for op in ops.into_iter().rev() {
            if needed[op.dst as usize] {
                needed[op.a as usize] = true;
                if matches!(
                    op.kind,
                    FlatOpKind::Add | FlatOpKind::Sub | FlatOpKind::Mul
                ) {
                    needed[op.b as usize] = true;
                }
                kept.push(op);
            }
        }
        kept.reverse();

        let reads = flat
            .column_reads
            .iter()
            .filter(|cr| needed[cr.dst as usize])
            .map(|cr| {
                let fixed = cr.col_type == COL_TYPE_FIXED;
                // Folded columns are addressed by their position in the
                // `Layout`: advice first, then instance.
                let col = match cr.col_type {
                    COL_TYPE_FIXED | COL_TYPE_ADVICE => cr.col_idx as usize,
                    _ => n_advice + cr.col_idx as usize,
                };
                Read {
                    fixed,
                    col: col as u32,
                    rot: flat.rotations[cr.rot_idx as usize],
                    dst: cr.dst,
                }
            })
            .collect();

        Program {
            reads,
            ops: kept,
            outputs,
            degrees,
        }
    }

    /// Runs the program on one row.
    ///
    /// `cols` holds the folded columns of the block, column `c` at
    /// `cols[c·w_len..][..w_len]`; `w` is the row's position in the block and
    /// `g` its absolute index.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn run<F: PrimeField>(
        &self,
        vals: &mut [F],
        fixed: &[Polynomial<F, LagrangeCoeff>],
        cols: &[F],
        w_len: usize,
        w: usize,
        g: usize,
        mask: usize,
    ) {
        for rd in &self.reads {
            vals[rd.dst as usize] = if rd.fixed {
                fixed[rd.col as usize][g.wrapping_add(rd.rot as isize as usize) & mask]
            } else {
                cols[rd.col as usize * w_len + (w as isize + rd.rot as isize) as usize]
            };
        }
        for op in &self.ops {
            let (a, b) = (op.a as usize, op.b as usize);
            vals[op.dst as usize] = match op.kind {
                FlatOpKind::Add => vals[a] + vals[b],
                FlatOpKind::Sub => vals[a] - vals[b],
                FlatOpKind::Mul => vals[a] * vals[b],
                FlatOpKind::Square => vals[a].square(),
                FlatOpKind::Double => vals[a].double(),
                FlatOpKind::Negate => -vals[a],
            };
        }
    }
}

/// A constraint graph together with its specialisations and, for every row,
/// which of them applies.
#[derive(Debug)]
struct SparseGraph<F> {
    /// A values buffer with the constants in place.
    template: Vec<F>,
    beta_idx: usize,
    theta_idx: usize,
    n_theta: usize,
    trash_idx: usize,
    y_idx: usize,
    n_y: usize,
    programs: Vec<Program>,
    /// `programs[row_program[row]]` is the program of `row`.
    row_program: Vec<u32>,
    /// Smallest and largest rotation at which a folded column is read.
    min_rot: i32,
    max_rot: i32,
}

impl<F: PrimeField> SparseGraph<F> {
    fn new(
        flat: &FlatGraphEvaluator<F>,
        outputs: &[u32],
        fixed: &[Polynomial<F, LagrangeCoeff>],
        n: usize,
        n_advice: usize,
    ) -> Self {
        let mask = n - 1;
        // The fixed cells this graph reads: (index of the read, column, rot).
        let fixed_reads: Vec<(usize, usize, i32)> = flat
            .column_reads
            .iter()
            .enumerate()
            .filter(|(_, cr)| cr.col_type == COL_TYPE_FIXED)
            .map(|(i, cr)| {
                (
                    i,
                    cr.col_idx as usize,
                    flat.rotations[cr.rot_idx as usize],
                )
            })
            .collect();

        // The pattern of a row: one bit per fixed read, set if the cell is 0.
        let words = fixed_reads.len().div_ceil(64).max(1);
        let mut keys = vec![0u64; n * words];
        keys.par_chunks_mut(words).enumerate().for_each(|(row, key)| {
            for (bit, &(_, col, rot)) in fixed_reads.iter().enumerate() {
                let idx = row.wrapping_add(rot as isize as usize) & mask;
                if bool::from(fixed[col][idx].is_zero()) {
                    key[bit / 64] |= 1 << (bit % 64);
                }
            }
        });

        let mut counts: HashMap<&[u64], usize> = HashMap::new();
        for key in keys.chunks(words) {
            *counts.entry(key).or_insert(0) += 1;
        }
        let mut patterns: Vec<(&[u64], usize)> = counts.into_iter().collect();
        // Most frequent first; ties broken by key so the order is deterministic.
        patterns.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        patterns.truncate(MAX_PROGRAMS - 1);

        // Program 0 assumes nothing and is valid on every row.
        let mut programs = vec![Program::specialise(flat, outputs, &|_| false, n_advice)];
        let mut ids: HashMap<&[u64], u32> = HashMap::new();
        let bit_of: HashMap<usize, usize> =
            fixed_reads.iter().enumerate().map(|(bit, &(i, _, _))| (i, bit)).collect();
        for (key, _) in patterns {
            let zero_read = |i: usize| {
                bit_of.get(&i).is_some_and(|&bit| key[bit / 64] >> (bit % 64) & 1 == 1)
            };
            ids.insert(key, programs.len() as u32);
            programs.push(Program::specialise(flat, outputs, &zero_read, n_advice));
        }
        let row_program: Vec<u32> =
            keys.par_chunks(words).map(|key| ids.get(key).copied().unwrap_or(0)).collect();

        let folded_rots = || {
            programs
                .iter()
                .flat_map(|p| p.reads.iter())
                .filter(|rd| !rd.fixed)
                .map(|rd| rd.rot)
        };
        let min_rot = folded_rots().min().unwrap_or(0).min(0);
        let max_rot = folded_rots().max().unwrap_or(0).max(0);

        let mut template = vec![F::ZERO; flat.values_len];
        template[..flat.constants.len()].copy_from_slice(&flat.constants);

        SparseGraph {
            template,
            beta_idx: flat.beta_idx as usize,
            theta_idx: flat.theta_idx as usize,
            n_theta: flat.n_theta,
            trash_idx: flat.trash_challenge_idx as usize,
            y_idx: flat.y_idx as usize,
            n_y: flat.n_y,
            programs,
            row_program,
            min_rot,
            max_rot,
        }
    }

    /// Writes the challenges of a point into a values buffer of this graph.
    #[inline]
    fn set_challenges(&self, vals: &mut [F], pt: &Point<F>) {
        vals[self.beta_idx] = pt.beta;
        vals[self.theta_idx..self.theta_idx + self.n_theta]
            .copy_from_slice(&pt.theta[..self.n_theta]);
        vals[self.trash_idx] = pt.trash;
        vals[self.y_idx..self.y_idx + self.n_y].copy_from_slice(&pt.y[..self.n_y]);
    }

    #[inline(always)]
    fn program(&self, row: usize) -> (usize, &Program) {
        let p = self.row_program[row] as usize;
        (p, &self.programs[p])
    }
}

/// Position of every folded column of a trace, in the order of
/// [`FoldingProverTrace::poly_values`].
#[derive(Debug)]
struct Layout {
    n_advice: usize,
    /// Per lookup: (multiplicities, first helper, number of helpers,
    /// aggregator).
    lookups: Vec<(usize, usize, usize, usize)>,
    trash: usize,
    perm: usize,
    n_perm: usize,
    /// Total number of columns.
    m: usize,
}

impl Layout {
    fn of<F: PrimeField>(trace: &FoldingProverTrace<F>) -> Self {
        let n_advice = trace.advice_polys.len();
        let mut m = n_advice + trace.instance_polys.len();
        let lookups = trace
            .lookups
            .iter()
            .map(|l| {
                let entry = (m, m + 1, l.helper_polys.len(), m + 1 + l.helper_polys.len());
                m += 2 + l.helper_polys.len();
                entry
            })
            .collect();
        let trash = m;
        m += trace.trash_polys.len();
        let perm = m;
        let n_perm = trace.perm_polys.len();
        m += n_perm;
        Layout {
            n_advice,
            lookups,
            trash,
            perm,
            n_perm,
            m,
        }
    }
}

/// The challenges of the trace at one point.
#[derive(Debug)]
struct Point<F> {
    beta: F,
    gamma: F,
    theta: Vec<F>,
    trash: F,
    y: Vec<F>,
    /// `beta · δ^j` for every column `j` of the permutation argument.
    beta_delta: Vec<F>,
}

impl<F: PrimeField> Point<F> {
    /// From the challenges in the order of [`FoldingProverTrace::challenges`].
    fn new(challenges: &[F], n_theta: usize, delta_pows: &[F]) -> Self {
        let beta = challenges[0];
        Point {
            beta,
            gamma: challenges[1],
            theta: challenges[2..2 + n_theta].to_vec(),
            trash: challenges[2 + n_theta],
            y: challenges[3 + n_theta..].to_vec(),
            beta_delta: delta_pows.iter().map(|d| beta * d).collect(),
        }
    }
}

/// A column of the permutation argument.
#[derive(Clone, Copy, Debug)]
enum PermColumn {
    /// A folded column, by its index in the [`Layout`].
    Folded(usize),
    /// A fixed column.
    Fixed(usize),
}

/// The class of every (row, constraint): the number of cosets on which it is
/// evaluated. Rows share the class of their program, so the tables are indexed
/// by program.
#[derive(Debug)]
struct Classes {
    gates: Vec<u8>,
    /// Per permutation set.
    perm: Vec<u8>,
    /// `helper[lookup][chunk][program]`
    helper: Vec<Vec<Vec<u8>>>,
    /// `accumulator[lookup][program of chunk 0]`
    accumulator: Vec<Vec<u8>>,
    /// `trash[trashcan][program]`
    trash: Vec<Vec<u8>>,
    /// The largest class of all.
    max: u8,
    /// Per row: the largest class of the constraints of that row.
    rows: Vec<u8>,
    /// Per row: on how many cosets the row's cells are read (by itself or by
    /// a neighbour, through a rotation).
    lift: Vec<u8>,
    /// Per folded column: the largest class of the constraints that read it.
    /// A cell is lifted on the smaller of its row's and its column's count.
    columns: Vec<u8>,
}

/// Scratch space of one thread.
struct Scratch<F> {
    gates: Vec<F>,
    lookups: Vec<Vec<Vec<F>>>,
    trash: Vec<Vec<F>>,
    /// Per class, the value of the constraints of the current row.
    sums: Vec<F>,
    /// The inputs of a lookup chunk on the current row.
    inputs: Vec<F>,
}

/// `(∏ⱼ fⱼ, ∑ⱼ ∏_{k≠j} fₖ)`: the product of the `fⱼ` and its "derivative", the
/// two quantities of the helper constraint `h·∏ⱼfⱼ = ∑ⱼ∏_{k≠j}fₖ` of a lookup.
///
/// Computed by halving, `(P₁P₂, D₁P₂ + P₁D₂)`, which takes `2n - 3`
/// multiplications for `n` inputs where forming every partial product
/// separately takes about `n²`.
fn product_and_derivative<F: PrimeField>(f: &[F]) -> (F, F) {
    match f.len() {
        0 => (F::ONE, F::ZERO),
        1 => (f[0], F::ONE),
        2 => (f[0] * f[1], f[0] + f[1]),
        n => {
            let (left, right) = f.split_at(n / 2);
            let (p1, d1) = product_and_derivative(left);
            let (p2, d2) = product_and_derivative(right);
            // The derivative of a single input is 1.
            let d1_p2 = if left.len() == 1 { p2 } else { d1 * p2 };
            (p1 * p2, d1_p2 + p1 * d2)
        }
    }
}

/// See the module documentation.
pub(crate) struct FoldingEvaluator<'a, F: PrimeField> {
    fixed: &'a [Polynomial<F, LagrangeCoeff>],
    /// The permutations `σ_j`, in Lagrange form.
    sigma: &'a [Polynomial<F, LagrangeCoeff>],
    n: usize,
    layout: Layout,
    n_theta: usize,
    gates: SparseGraph<F>,
    /// Per lookup, per chunk. The outputs are the compressed inputs `fⱼ + β`
    /// of the chunk, followed for chunk 0 by `[table, selector]`.
    lookups: Vec<Vec<SparseGraph<F>>>,
    /// Number of inputs of every chunk of every lookup.
    lookup_inputs: Vec<Vec<usize>>,
    trash: Vec<SparseGraph<F>>,
    /// Selector column of every trashcan.
    trash_selector: Vec<usize>,
    /// The columns of every permutation set, each with its position among all
    /// the columns of the argument.
    perm_sets: Vec<Vec<(usize, PermColumn)>>,
    /// `ω^row` for every row.
    omega_pows: Vec<F>,
    /// `δ^j` for every column `j` of the permutation argument.
    delta_pows: Vec<F>,
    /// Index of the first `y` of the permutation argument, of every lookup,
    /// and of the trashcans.
    y_perm: usize,
    y_lookups: Vec<usize>,
    y_trash: usize,
    /// The row where `l_last` is 1; `l_active` is 1 on the rows before it.
    last_row: usize,
    /// Rotation from a row to the last row of the previous permutation set.
    last_rotation: i32,
    /// Rows read before and after a row, through rotations.
    halo_neg: usize,
    halo_pos: usize,
}

impl<'a, F: WithSmallOrderMulGroup<3>> FoldingEvaluator<'a, F> {
    /// Prepares the evaluator of the circuit of `pk`, for traces of the shape
    /// of `shape`.
    pub(crate) fn new<CS: PolynomialCommitmentScheme<F>>(
        pk: &'a ProvingKey<F, CS>,
        shape: &FoldingProverTrace<F>,
    ) -> Self {
        let cs = &pk.vk.cs;
        let domain = pk.vk.get_domain();
        let n = domain.n as usize;
        let fixed: &[Polynomial<F, LagrangeCoeff>] = &pk.fixed_values;
        let layout = Layout::of(shape);
        let n_advice = layout.n_advice;

        let gates_flat = &pk.ev.custom_gates_flat;
        let gates = SparseGraph::new(gates_flat, &[gates_flat.result_idx], fixed, n, n_advice);

        let lookups: Vec<Vec<SparseGraph<F>>> = pk
            .ev
            .lookups
            .iter()
            .zip(pk.ev.lookups_flat.iter())
            .map(|(batch, flat_batch)| {
                batch
                    .iter()
                    .zip(flat_batch.iter())
                    .enumerate()
                    .map(|(fi, (le, flat))| {
                        // The helper constraint is evaluated from the inputs
                        // themselves (see `product_and_derivative`), not from
                        // the graph's own product and sum of partial products.
                        let mut outputs: Vec<u32> =
                            le.inputs.iter().map(|&vs| flat.resolve_idx(vs) as u32).collect();
                        // The table and the selector are those of chunk 0.
                        if fi == 0 {
                            outputs.push(flat.resolve_idx(le.table) as u32);
                            outputs.push(flat.resolve_idx(le.selector) as u32);
                        }
                        SparseGraph::new(flat, &outputs, fixed, n, n_advice)
                    })
                    .collect()
            })
            .collect();

        let lookup_inputs: Vec<Vec<usize>> =
            pk.ev.lookups.iter().map(|batch| batch.iter().map(|le| le.inputs.len()).collect()).collect();

        let trash: Vec<SparseGraph<F>> = pk
            .ev
            .trashcans_flat
            .iter()
            .map(|flat| SparseGraph::new(flat, &[flat.result_idx], fixed, n, n_advice))
            .collect();
        let trash_selector = cs
            .trashcans
            .iter()
            .map(|arg| match arg.selector() {
                crate::plonk::Expression::Fixed(query) => query.column_index(),
                _ => unreachable!("the selector of a trashcan is a fixed column"),
            })
            .collect();

        // Permutation argument: the columns, chunked into sets.
        let chunk_len = cs.degree() - 2;
        let perm_columns: Vec<(usize, PermColumn)> = cs
            .permutation
            .columns
            .iter()
            .enumerate()
            .map(|(j, column)| {
                let column = match column.column_type() {
                    Any::Advice => PermColumn::Folded(column.index()),
                    Any::Instance => PermColumn::Folded(n_advice + column.index()),
                    Any::Fixed => PermColumn::Fixed(column.index()),
                };
                (j, column)
            })
            .collect();
        let perm_sets: Vec<Vec<(usize, PermColumn)>> = if perm_columns.is_empty() {
            Vec::new()
        } else {
            perm_columns.chunks(chunk_len).map(|c| c.to_vec()).collect()
        };
        assert_eq!(perm_sets.len(), layout.n_perm);

        let mut delta_pows = Vec::with_capacity(perm_columns.len());
        let mut d = F::ONE;
        for _ in 0..perm_columns.len() {
            delta_pows.push(d);
            d *= F::DELTA;
        }
        let omega = domain.get_omega();
        let mut omega_pows = Vec::with_capacity(n);
        let mut w = F::ONE;
        for _ in 0..n {
            omega_pows.push(w);
            w *= omega;
        }

        // Indices of the `y` challenges, as laid out by the generic evaluator:
        // the gates, the permutation argument, the lookups, the trashcans.
        let n_gate_polys: usize = cs.gates.iter().map(|g| g.polynomials().len()).sum();
        let n_sets = perm_sets.len();
        let y_perm = n_gate_polys;
        let mut next = y_perm + if n_sets == 0 { 0 } else { 2 * n_sets + 1 };
        let y_lookups = lookups
            .iter()
            .map(|batch| {
                let start = next;
                next += 2 + batch.len();
                start
            })
            .collect();
        let y_trash = next;

        let blinding_factors = cs.blinding_factors();
        let graphs = || std::iter::once(&gates).chain(lookups.iter().flatten()).chain(trash.iter());
        // The permutation and lookup arguments read the next row.
        let halo_neg = (-graphs().map(|g| g.min_rot).min().unwrap()) as usize;
        let halo_pos = graphs().map(|g| g.max_rot).max().unwrap().max(1) as usize;

        FoldingEvaluator {
            fixed,
            sigma: &pk.permutation.permutations,
            n,
            n_theta: shape.theta.len(),
            gates,
            lookups,
            lookup_inputs,
            trash,
            trash_selector,
            perm_sets,
            omega_pows,
            delta_pows,
            y_perm,
            y_lookups,
            y_trash,
            last_row: n - blinding_factors - 1,
            last_rotation: -((blinding_factors + 1) as i32),
            halo_neg,
            halo_pos,
            layout,
        }
    }

    /// The classes of all constraints, given the number of cosets a constraint
    /// of a given folding degree must be evaluated on.
    fn classes(&self, cosets_for: &dyn Fn(usize) -> u8) -> Classes {
        let with_y = |d: usize| d + 1;

        let gates: Vec<u8> =
            self.gates.programs.iter().map(|p| cosets_for(p.degrees[0])).collect();

        // y · (z(ωX)·∏(v + β·σ + γ) - z(X)·∏(v + β·δ·X + γ)): every factor has
        // degree 1.
        let perm: Vec<u8> =
            self.perm_sets.iter().map(|set| cosets_for(with_y(1 + set.len()))).collect();

        // y · (h·∏(f+β) - ∑∏(f+β))
        let helper: Vec<Vec<Vec<u8>>> = self
            .lookups
            .iter()
            .zip(self.lookup_inputs.iter())
            .map(|(batch, n_inputs)| {
                batch
                    .iter()
                    .zip(n_inputs.iter())
                    .map(|(graph, &n_inputs)| {
                        graph
                            .programs
                            .iter()
                            .map(|p| {
                                let product: usize = p.degrees[..n_inputs].iter().sum();
                                cosets_for(with_y(1 + product))
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();

        // y · ((Z(ωX) - Z(X) - s·∑h)·(t+β) + m)
        let accumulator: Vec<Vec<u8>> = self
            .lookups
            .iter()
            .zip(self.lookup_inputs.iter())
            .map(|(batch, n_inputs)| {
                batch[0]
                    .programs
                    .iter()
                    .map(|p| {
                        let (table, selector) = (p.degrees[n_inputs[0]], p.degrees[n_inputs[0] + 1]);
                        cosets_for(with_y((1 + selector + table).max(1)))
                    })
                    .collect()
            })
            .collect();

        // y · (compressed - (1-q)·trash)
        let trash: Vec<Vec<u8>> = self
            .trash
            .iter()
            .map(|graph| {
                graph.programs.iter().map(|p| cosets_for(with_y(p.degrees[0].max(1)))).collect()
            })
            .collect();

        let rows: Vec<u8> = (0..self.n)
            .into_par_iter()
            .map(|g| {
                let active = g < self.last_row;
                let mut c = gates[self.gates.row_program[g] as usize];
                if active {
                    c = c.max(perm.iter().copied().max().unwrap_or(0));
                }
                for (n, batch) in self.lookups.iter().enumerate() {
                    for (fi, graph) in batch.iter().enumerate() {
                        c = c.max(helper[n][fi][graph.row_program[g] as usize]);
                    }
                    if active {
                        c = c.max(accumulator[n][batch[0].row_program[g] as usize]);
                    }
                }
                for (n, graph) in self.trash.iter().enumerate() {
                    c = c.max(trash[n][graph.row_program[g] as usize]);
                }
                c
            })
            .collect();

        // Row `w` is read by the rows `w - halo_pos ..= w + halo_neg`.
        let mask = self.n - 1;
        let lift: Vec<u8> = (0..self.n)
            .into_par_iter()
            .map(|w| {
                (0..=self.halo_neg + self.halo_pos)
                    .map(|i| rows[(w + self.n + i - self.halo_pos) & mask])
                    .max()
                    .unwrap()
            })
            .collect();

        // The columns every constraint reads.
        let lay = &self.layout;
        let mut columns = vec![0u8; lay.m];
        let reads = |columns: &mut Vec<u8>, program: &Program, class: u8| {
            for rd in program.reads.iter().filter(|rd| !rd.fixed) {
                columns[rd.col as usize] = columns[rd.col as usize].max(class);
            }
        };
        for (program, &class) in self.gates.programs.iter().zip(gates.iter()) {
            reads(&mut columns, program, class);
        }
        for (ci, set) in self.perm_sets.iter().enumerate() {
            columns[lay.perm + ci] = columns[lay.perm + ci].max(perm[ci]);
            for &(_, column) in set {
                if let PermColumn::Folded(c) = column {
                    columns[c] = columns[c].max(perm[ci]);
                }
            }
        }
        for (n, batch) in self.lookups.iter().enumerate() {
            let (mult, helpers, n_helpers, agg) = lay.lookups[n];
            for (fi, graph) in batch.iter().enumerate() {
                for (program, &class) in graph.programs.iter().zip(helper[n][fi].iter()) {
                    reads(&mut columns, program, class);
                    columns[helpers + fi] = columns[helpers + fi].max(class);
                }
            }
            for (program, &class) in batch[0].programs.iter().zip(accumulator[n].iter()) {
                reads(&mut columns, program, class);
                for c in (helpers..helpers + n_helpers).chain([mult, agg]) {
                    columns[c] = columns[c].max(class);
                }
            }
        }
        for (n, graph) in self.trash.iter().enumerate() {
            for (program, &class) in graph.programs.iter().zip(trash[n].iter()) {
                reads(&mut columns, program, class);
                columns[lay.trash + n] = columns[lay.trash + n].max(class);
            }
        }

        let max = rows.par_iter().copied().max().unwrap_or(0);
        Classes {
            gates,
            perm,
            helper,
            accumulator,
            trash,
            max,
            rows,
            lift,
            columns,
        }
    }

    fn scratch(&self, n_classes: usize) -> Scratch<F> {
        Scratch {
            gates: self.gates.template.clone(),
            lookups: self
                .lookups
                .iter()
                .map(|batch| batch.iter().map(|g| g.template.clone()).collect())
                .collect(),
            trash: self.trash.iter().map(|g| g.template.clone()).collect(),
            sums: vec![F::ZERO; n_classes.max(1)],
            inputs: Vec::new(),
        }
    }

    /// Evaluates the constraints of the rows `b0 .. b0 + len` at one point,
    /// except those attached to `l_0` and `l_last` (see [`Self::boundary`]).
    ///
    /// `cols` holds the folded columns at that point, on the rows
    /// `b0 - halo_neg .. b0 + len + halo_pos`: column `c` is
    /// `cols[c·w_len..][..w_len]`.
    ///
    /// Only the constraints of class above `coset` are evaluated. For each row
    /// that has any, `sink(row, sums)` is called with, in `sums[class - 1]`,
    /// the sum of its constraints of every class.
    #[allow(clippy::too_many_arguments)]
    fn eval_point(
        &self,
        scratch: &mut Scratch<F>,
        classes: &Classes,
        cols: &[F],
        w_len: usize,
        pt: &Point<F>,
        b0: usize,
        len: usize,
        coset: usize,
        mut sink: impl FnMut(usize, &[F]),
    ) {
        let mask = self.n - 1;
        let lay = &self.layout;
        let on = |class: u8| class as usize > coset;

        self.gates.set_challenges(&mut scratch.gates, pt);
        for (graphs, bufs) in self.lookups.iter().zip(scratch.lookups.iter_mut()) {
            for (graph, buf) in graphs.iter().zip(bufs.iter_mut()) {
                graph.set_challenges(buf, pt);
            }
        }
        for (graph, buf) in self.trash.iter().zip(scratch.trash.iter_mut()) {
            graph.set_challenges(buf, pt);
        }

        for i in 0..len {
            let g = b0 + i;
            if !on(classes.rows[g]) {
                continue;
            }
            let w = self.halo_neg + i;
            let active = g < self.last_row;
            scratch.sums.fill(F::ZERO);

            // --- Custom gates ---
            let (p, program) = self.gates.program(g);
            let class = classes.gates[p];
            if on(class) {
                program.run(&mut scratch.gates, self.fixed, cols, w_len, w, g, mask);
                scratch.sums[class as usize - 1] += scratch.gates[program.outputs[0] as usize];
            }

            // --- Permutation argument ---
            if active {
                let omega = self.omega_pows[g];
                for (ci, set) in self.perm_sets.iter().enumerate() {
                    let class = classes.perm[ci];
                    if !on(class) {
                        continue;
                    }
                    let z = (lay.perm + ci) * w_len + w;
                    let mut left = cols[z + 1];
                    let mut right = cols[z];
                    for &(j, column) in set {
                        let v = match column {
                            PermColumn::Folded(c) => cols[c * w_len + w],
                            PermColumn::Fixed(c) => self.fixed[c][g],
                        } + pt.gamma;
                        left *= v + pt.beta * self.sigma[j][g];
                        right *= v + pt.beta_delta[j] * omega;
                    }
                    let n_sets = self.perm_sets.len();
                    scratch.sums[class as usize - 1] +=
                        pt.y[self.y_perm + 1 + n_sets + ci] * (left - right);
                }
            }

            // --- Lookups ---
            for (n, graphs) in self.lookups.iter().enumerate() {
                let (mult, helpers, _, agg) = lay.lookups[n];
                let iy = self.y_lookups[n];
                let (p0, _) = graphs[0].program(g);
                let acc_class = if active { classes.accumulator[n][p0] } else { 0 };

                for (fi, graph) in graphs.iter().enumerate() {
                    let (p, program) = graph.program(g);
                    let class = classes.helper[n][fi][p];
                    if !(on(class) || (fi == 0 && on(acc_class))) {
                        continue;
                    }
                    let vals = &mut scratch.lookups[n][fi];
                    program.run(vals, self.fixed, cols, w_len, w, g, mask);
                    if on(class) {
                        let n_inputs = self.lookup_inputs[n][fi];
                        scratch.inputs.clear();
                        scratch
                            .inputs
                            .extend(program.outputs[..n_inputs].iter().map(|&o| vals[o as usize]));
                        let (product, spp) = product_and_derivative(&scratch.inputs);
                        let h = cols[(helpers + fi) * w_len + w];
                        scratch.sums[class as usize - 1] += pt.y[iy + 1 + fi] * (h * product - spp);
                    }
                }

                if on(acc_class) {
                    let program = &graphs[0].programs[p0];
                    let vals = &scratch.lookups[n][0];
                    let n_inputs = self.lookup_inputs[n][0];
                    let table = vals[program.outputs[n_inputs] as usize];
                    let selector = vals[program.outputs[n_inputs + 1] as usize];
                    let sum_helpers: F =
                        (0..graphs.len()).map(|fi| cols[(helpers + fi) * w_len + w]).sum();
                    let z = agg * w_len + w;
                    scratch.sums[acc_class as usize - 1] += pt.y[iy + 1 + graphs.len()]
                        * ((cols[z + 1] - cols[z] - selector * sum_helpers) * table
                            + cols[mult * w_len + w]);
                }
            }

            // --- Trashcans ---
            for (n, graph) in self.trash.iter().enumerate() {
                let (p, program) = graph.program(g);
                let class = classes.trash[n][p];
                if !on(class) {
                    continue;
                }
                let vals = &mut scratch.trash[n];
                program.run(vals, self.fixed, cols, w_len, w, g, mask);
                let compressed = vals[program.outputs[0] as usize];
                let q = self.fixed[self.trash_selector[n]][g];
                scratch.sums[class as usize - 1] += pt.y[self.y_trash + n]
                    * (compressed - (F::ONE - q) * cols[(lay.trash + n) * w_len + w]);
            }

            sink(g, &scratch.sums);
        }
    }

    /// The rows on which a constraint attached to `l_0` or `l_last` is live.
    fn boundary_rows(&self) -> Vec<usize> {
        if self.last_row == 0 {
            vec![0]
        } else {
            vec![0, self.last_row]
        }
    }

    /// The folded cells read by the boundary constraints of row `g`.
    fn boundary_cells(&self, g: usize) -> Vec<(usize, usize)> {
        let mask = self.n - 1;
        let previous = g.wrapping_add(self.last_rotation as isize as usize) & mask;
        let lay = &self.layout;
        let mut cells = Vec::new();
        for ci in 0..lay.n_perm {
            cells.push((lay.perm + ci, g));
            cells.push((lay.perm + ci, previous));
        }
        for &(_, _, _, agg) in &lay.lookups {
            cells.push((agg, g));
        }
        cells
    }

    /// The constraints of row `g` that are attached to `l_0` and `l_last`,
    /// which are 1 on row 0 and on `last_row` respectively and 0 elsewhere.
    /// `cell(column, row)` returns a folded cell.
    fn boundary(&self, g: usize, pt: &Point<F>, cell: &dyn Fn(usize, usize) -> F) -> F {
        let mask = self.n - 1;
        let lay = &self.layout;
        let n_sets = lay.n_perm;
        let (first, last) = (g == 0, g == self.last_row);
        let mut value = F::ZERO;

        if n_sets > 0 {
            if first {
                // l_0 · (1 - z_0)
                value += pt.y[self.y_perm] * (F::ONE - cell(lay.perm, g));
                // l_0 · (z_i - z_{i-1}(ω^last ·))
                let previous = g.wrapping_add(self.last_rotation as isize as usize) & mask;
                for ci in 1..n_sets {
                    value += pt.y[self.y_perm + 1 + ci]
                        * (cell(lay.perm + ci, g) - cell(lay.perm + ci - 1, previous));
                }
            }
            if last {
                // l_last · (z_l² - z_l)
                let z = cell(lay.perm + n_sets - 1, g);
                value += pt.y[self.y_perm + 1] * (z.square() - z);
            }
        }
        // (l_0 + l_last) · Z
        for (n, &(_, _, _, agg)) in lay.lookups.iter().enumerate() {
            let weight = if first && last { F::from(2) } else { F::ONE };
            value += pt.y[self.y_lookups[n]] * cell(agg, g) * weight;
        }
        value
    }

    /// The numerator of a single trace on every row: `result[j] = nu_j(trace)`.
    pub(crate) fn numerator(&self, trace: &FoldingProverTrace<F>) -> Vec<F> {
        let n = self.n;
        let mask = n - 1;
        let m = self.layout.m;
        let cols_in = trace.poly_values();
        assert_eq!(cols_in.len(), m);
        let pt = Point::new(&trace.challenges(), self.n_theta, &self.delta_pows);
        // A single point: every constraint is evaluated, on "coset" 0.
        let classes = self.classes(&|_| 1);

        let block = 256.min(n);
        let w_len = block + self.halo_neg + self.halo_pos;
        let mut out = vec![F::ZERO; n];
        out.par_chunks_mut(block).enumerate().for_each_init(
            || (self.scratch(1), vec![F::ZERO; m * w_len]),
            |(scratch, cols), (bi, out)| {
                let b0 = bi * block;
                for (c, col) in cols_in.iter().enumerate() {
                    for (w, cell) in cols[c * w_len..(c + 1) * w_len].iter_mut().enumerate() {
                        *cell = col[(b0 + n + w - self.halo_neg) & mask];
                    }
                }
                let len = out.len();
                self.eval_point(scratch, &classes, cols, w_len, &pt, b0, len, 0, |g, sums| {
                    out[g - b0] = sums[0]
                });
            },
        );

        for g in self.boundary_rows() {
            out[g] += self.boundary(g, &pt, &|c, row| cols_in[c][row]);
        }
        out
    }

    /// The coefficients of the folding quotient `K = G / Z_H`, where
    /// `G(x) = ∑_j beta[j] · nu_j(W(x))` and `W` interpolates `traces` over
    /// the base domain `H` of `domain`.
    pub(crate) fn quotient(
        &self,
        domain: &FoldingDomain<F>,
        traces: &[&FoldingProverTrace<F>],
        beta: &[F],
    ) -> Vec<F> {
        let n = self.n;
        let mask = n - 1;
        let m = self.layout.m;
        let k = domain.size();
        let s = domain.cosets();
        let ext_len = s * k;
        assert_eq!(traces.len(), k);
        assert_eq!(beta.len(), n);

        let inputs: Vec<Vec<&[F]>> = traces.iter().map(|t| t.poly_values()).collect();
        assert!(inputs.iter().all(|cols| cols.len() == m));

        // The challenges are folded like any other coordinate.
        let per_trace: Vec<Vec<F>> = traces.iter().map(|t| t.challenges()).collect();
        let n_challenges = per_trace[0].len();
        let mut lifted_challenges = vec![vec![F::ZERO; n_challenges]; ext_len];
        let mut column = vec![F::ZERO; k];
        let mut buf = vec![F::ZERO; k];
        for c in 0..n_challenges {
            for (i, x) in column.iter_mut().enumerate() {
                *x = per_trace[i][c];
            }
            domain.interpolate(&mut column);
            for r in 0..s {
                domain.evaluate_coset(r, &column, &mut buf);
                for (j, v) in buf.iter().enumerate() {
                    lifted_challenges[r * k + j][c] = *v;
                }
            }
        }
        let points: Vec<Point<F>> = lifted_challenges
            .iter()
            .map(|ch| Point::new(ch, self.n_theta, &self.delta_pows))
            .collect();

        // A constraint of degree d in the folded variables contributes to G a
        // polynomial of degree at most d·(k-1) that vanishes on H: its
        // quotient has at most d·(k-1) + 1 - k coefficients.
        let cosets_for = |d: usize| {
            let cosets = (d * (k - 1) + 1).saturating_sub(k).div_ceil(k);
            assert!(
                cosets <= s,
                "a constraint of folding degree {d} does not fit the folding domain"
            );
            cosets as u8
        };
        let classes = self.classes(&cosets_for);
        let n_classes = s;

        let block = (BLOCK_TARGET_BYTES / (k * m * size_of::<F>())).clamp(16, 1024).min(n);
        let w_len = block + self.halo_neg + self.halo_pos;
        let n_blocks = n.div_ceil(block);

        struct State<F> {
            scratch: Scratch<F>,
            /// Coefficients over H of every cell of the block:
            /// `coeffs[(c·w_len + w)·k..][..k]`.
            coeffs: Vec<F>,
            /// Whether the cell is the same in all traces (the interpolant is
            /// then that constant, kept in the first coefficient).
            constant: Vec<bool>,
            /// The block at the `k` points of one coset:
            /// `lifted[j·m·w_len..][..m·w_len]` is point `j`.
            lifted: Vec<F>,
            buf: Vec<F>,
            /// `acc[(class - 1)·ext_len + t]`
            acc: Vec<F>,
        }

        let acc = (0..n_blocks)
            .into_par_iter()
            .fold(
                || State {
                    scratch: self.scratch(n_classes),
                    coeffs: vec![F::ZERO; m * w_len * k],
                    constant: vec![false; m * w_len],
                    lifted: vec![F::ZERO; k * m * w_len],
                    buf: vec![F::ZERO; k],
                    acc: vec![F::ZERO; n_classes * ext_len],
                },
                |mut st, bi| {
                    let b0 = bi * block;
                    let len = block.min(n - b0);
                    let w_used = len + self.halo_neg + self.halo_pos;
                    let row_of = |w: usize| (b0 + n + w - self.halo_neg) & mask;
                    let block_cosets =
                        (0..w_used).map(|w| classes.lift[row_of(w)]).max().unwrap() as usize;
                    if block_cosets == 0 {
                        return st;
                    }

                    // Interpolate every cell of the block over H.
                    for c in 0..m {
                        if classes.columns[c] == 0 {
                            continue;
                        }
                        for w in 0..w_used {
                            let g = row_of(w);
                            if classes.lift[g] == 0 {
                                continue;
                            }
                            let cell = c * w_len + w;
                            let coeffs = &mut st.coeffs[cell * k..(cell + 1) * k];
                            for (x, cols) in coeffs.iter_mut().zip(inputs.iter()) {
                                *x = cols[c][g];
                            }
                            let constant = coeffs[1..].iter().all(|x| *x == coeffs[0]);
                            st.constant[cell] = constant;
                            if !constant {
                                domain.interpolate(coeffs);
                            }
                        }
                    }

                    for r in 0..block_cosets {
                        // Evaluate the interpolants on coset r.
                        for c in 0..m {
                            if classes.columns[c] as usize <= r {
                                continue;
                            }
                            for w in 0..w_used {
                                if classes.lift[row_of(w)] as usize <= r {
                                    continue;
                                }
                                let cell = c * w_len + w;
                                let coeffs = &st.coeffs[cell * k..(cell + 1) * k];
                                if st.constant[cell] {
                                    for j in 0..k {
                                        st.lifted[j * m * w_len + cell] = coeffs[0];
                                    }
                                } else {
                                    domain.evaluate_coset(r, coeffs, &mut st.buf);
                                    for (j, v) in st.buf.iter().enumerate() {
                                        st.lifted[j * m * w_len + cell] = *v;
                                    }
                                }
                            }
                        }

                        // Evaluate the constraints at the k points of coset r.
                        for j in 0..k {
                            let t = r * k + j;
                            let cols = &st.lifted[j * m * w_len..(j + 1) * m * w_len];
                            let acc = &mut st.acc;
                            self.eval_point(
                                &mut st.scratch,
                                &classes,
                                cols,
                                w_len,
                                &points[t],
                                b0,
                                len,
                                r,
                                |g, sums| {
                                    for (class, sum) in sums.iter().enumerate().skip(r) {
                                        if !bool::from(sum.is_zero()) {
                                            acc[class * ext_len + t] += beta[g] * sum;
                                        }
                                    }
                                },
                            );
                        }
                    }
                    st
                },
            )
            .map(|st| st.acc)
            .reduce(
                || vec![F::ZERO; n_classes * ext_len],
                |mut a, b| {
                    a.iter_mut().zip(b.iter()).for_each(|(a, b)| *a += b);
                    a
                },
            );
        let mut acc = acc;

        // The constraints attached to l_0 and l_last: live on two rows, of
        // degree at most 3. They go with the largest class.
        for g in self.boundary_rows() {
            let lifted: HashMap<(usize, usize), Vec<F>> = self
                .boundary_cells(g)
                .into_iter()
                .map(|(c, row)| {
                    let mut coeffs: Vec<F> = inputs.iter().map(|cols| cols[c][row]).collect();
                    domain.interpolate(&mut coeffs);
                    let mut values = vec![F::ZERO; ext_len];
                    for r in 0..s {
                        domain.evaluate_coset(r, &coeffs, &mut values[r * k..(r + 1) * k]);
                    }
                    ((c, row), values)
                })
                .collect();
            for (t, pt) in points.iter().enumerate() {
                let value = self.boundary(g, pt, &|c, row| lifted[&(c, row)][t]);
                acc[(s - 1) * ext_len + t] += beta[g] * value;
            }
        }

        // One quotient per class, from the cosets of that class.
        let mut quotient = vec![F::ZERO; ext_len];
        let top = (classes.max as usize).max(1);
        for class in 1..=s {
            if class > top && class != s {
                continue;
            }
            let evals = acc[(class - 1) * ext_len..(class - 1) * ext_len + class * k].to_vec();
            if evals.iter().all(|e| bool::from(e.is_zero())) {
                continue;
            }
            let part = FoldingDomain::<F>::with_cosets(domain.log_size(), class)
                .quotient_coeffs(evals);
            quotient.iter_mut().zip(part.iter()).for_each(|(q, p)| *q += p);
        }
        quotient
    }

    /// A one-line description of how sparse the circuit is, for the prover's
    /// timing output.
    pub(crate) fn stats(&self, domain: &FoldingDomain<F>) -> String {
        let k = domain.size();
        let s = domain.cosets();
        let cosets_for = |d: usize| ((d * (k - 1) + 1).saturating_sub(k).div_ceil(k)).min(s) as u8;
        let classes = self.classes(&cosets_for);
        let gate_ops: usize =
            (0..self.n).map(|g| self.gates.programs[self.gates.row_program[g] as usize].ops.len()).sum();
        let mut rows_per_class = vec![0usize; s + 1];
        for &c in &classes.rows {
            rows_per_class[c as usize] += 1;
        }
        format!(
            "{} gate programs, {:.1} gate ops/row (dense: {}), rows by number of cosets {:?}",
            self.gates.programs.len(),
            gate_ops as f64 / self.n as f64,
            self.gates.programs[0].ops.len(),
            rows_per_class,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::marker::PhantomData;

    use ff::Field;
    use midnight_curves::Fq;

    use super::*;
    use crate::plonk::evaluation::{ColumnRead, COL_TYPE_INSTANCE};

    /// Pseudorandom generator for the tests: values from an in-field linear
    /// recurrence, indices from their low bits.
    struct Gen(Fq);

    impl Gen {
        fn new(seed: u64) -> Self {
            Gen(Fq::from(seed).square() + Fq::from(0x9e37_79b9_7f4a_7c15))
        }

        fn scalar(&mut self) -> Fq {
            self.0 = self.0 * Fq::from(0x5851_f42d_4c95_7f2d) + Fq::from(0x1405_7b7e_f767_814f);
            self.0
        }

        fn below(&mut self, bound: usize) -> usize {
            let bytes = self.scalar().to_repr();
            u64::from_le_bytes(bytes.as_ref()[..8].try_into().unwrap()) as usize % bound
        }
    }

    const N_FIXED: usize = 4;
    const N_ADVICE: usize = 3;
    const N_INSTANCE: usize = 1;
    const ROTATIONS: [i32; 3] = [0, 1, -1];
    /// Largest degree the generated graphs are allowed to reach.
    const MAX_DEGREE: usize = 6;

    /// A random constraint graph with `n_ops` operations, and three of its
    /// values as outputs.
    ///
    /// The operands of every operation are drawn from everything computed so
    /// far, so the graph has shared subexpressions, dead code, and operations
    /// on constants, like the graphs of real circuits.
    fn random_graph(gen: &mut Gen, n_ops: usize) -> (FlatGraphEvaluator<Fq>, Vec<u32>) {
        let constants = vec![Fq::ZERO, Fq::ONE, Fq::from(2), gen.scalar()];
        let (n_theta, n_y) = (2, 3);
        let beta_idx = constants.len();
        let theta_idx = beta_idx + 1;
        let trash_challenge_idx = theta_idx + n_theta;
        let y_idx = trash_challenge_idx + 1;
        let previous_value_idx = y_idx + n_y;
        let reads_offset = previous_value_idx + 1;

        let mut column_reads = Vec::new();
        // Degree of every slot in the folded variables, to keep it bounded.
        let mut degree = vec![0usize; reads_offset];
        degree[beta_idx..previous_value_idx].fill(1);
        let columns = [
            (COL_TYPE_FIXED, N_FIXED),
            (COL_TYPE_ADVICE, N_ADVICE),
            (COL_TYPE_INSTANCE, N_INSTANCE),
        ];
        for (col_type, count) in columns {
            for col_idx in 0..count {
                for rot_idx in 0..ROTATIONS.len() {
                    column_reads.push(ColumnRead {
                        col_type,
                        col_idx: col_idx as u16,
                        rot_idx: rot_idx as u8,
                        dst: (reads_offset + column_reads.len()) as u32,
                    });
                    degree.push(usize::from(col_type != COL_TYPE_FIXED));
                }
            }
        }

        let mut ops = Vec::with_capacity(n_ops);
        while ops.len() < n_ops {
            let dst = degree.len();
            let (a, b) = (gen.below(dst), gen.below(dst));
            let (kind, d) = match gen.below(8) {
                0 | 1 => (FlatOpKind::Add, degree[a].max(degree[b])),
                2 => (FlatOpKind::Sub, degree[a].max(degree[b])),
                3 | 4 | 5 => (FlatOpKind::Mul, degree[a] + degree[b]),
                6 => (FlatOpKind::Square, 2 * degree[a]),
                _ if gen.below(2) == 0 => (FlatOpKind::Double, degree[a]),
                _ => (FlatOpKind::Negate, degree[a]),
            };
            if d > MAX_DEGREE {
                continue;
            }
            ops.push(FlatOp {
                kind,
                dst: dst as u32,
                a: a as u32,
                b: b as u32,
            });
            degree.push(d);
        }

        let values_len = degree.len();
        let outputs = vec![
            (values_len - 1) as u32,
            (values_len - 1 - n_ops / 3) as u32,
            (values_len - 1 - n_ops / 2) as u32,
        ];
        let flat = FlatGraphEvaluator {
            constants,
            rotations: ROTATIONS.to_vec(),
            column_reads,
            ops,
            values_len,
            beta_idx: beta_idx as u32,
            theta_idx: theta_idx as u32,
            n_theta,
            trash_challenge_idx: trash_challenge_idx as u32,
            y_idx: y_idx as u32,
            n_y,
            previous_value_idx: previous_value_idx as u32,
            result_idx: (values_len - 1) as u32,
        };
        (flat, outputs)
    }

    fn poly(values: Vec<Fq>) -> Polynomial<Fq, LagrangeCoeff> {
        Polynomial {
            values,
            _marker: PhantomData,
        }
    }

    /// Fixed columns in which most cells are zero, as selectors are.
    fn sparse_columns(gen: &mut Gen, count: usize, n: usize) -> Vec<Polynomial<Fq, LagrangeCoeff>> {
        (0..count)
            .map(|_| {
                poly(
                    (0..n)
                        .map(|_| match gen.below(5) {
                            0 => gen.scalar(),
                            1 => Fq::ONE,
                            _ => Fq::ZERO,
                        })
                        .collect(),
                )
            })
            .collect()
    }

    fn dense_columns(gen: &mut Gen, count: usize, n: usize) -> Vec<Polynomial<Fq, LagrangeCoeff>> {
        (0..count).map(|_| poly((0..n).map(|_| gen.scalar()).collect())).collect()
    }

    /// The folded columns (advice, then instance), scaled by `scale`, laid out
    /// as a block that covers every row with a halo of one row on each side.
    fn block(
        advice: &[Polynomial<Fq, LagrangeCoeff>],
        instance: &[Polynomial<Fq, LagrangeCoeff>],
        scale: Fq,
    ) -> (Vec<Fq>, usize) {
        let n = advice[0].len();
        let w_len = n + 2;
        let mut cols = Vec::with_capacity((advice.len() + instance.len()) * w_len);
        for column in advice.iter().chain(instance.iter()) {
            cols.extend((0..w_len).map(|w| column[(w + n - 1) % n] * scale));
        }
        (cols, w_len)
    }

    fn point(gen: &mut Gen) -> Point<Fq> {
        Point {
            beta: gen.scalar(),
            gamma: gen.scalar(),
            theta: vec![gen.scalar(), gen.scalar()],
            trash: gen.scalar(),
            y: vec![gen.scalar(), gen.scalar(), gen.scalar()],
            beta_delta: Vec::new(),
        }
    }

    /// On every row, the specialised program of that row must compute what the
    /// unspecialised graph computes.
    #[test]
    fn specialised_programs_match_the_graph() {
        let n = 64;
        for seed in 0..20 {
            let mut gen = Gen::new(seed);
            let (flat, outputs) = random_graph(&mut gen, 60);
            let fixed = sparse_columns(&mut gen, N_FIXED, n);
            let advice = dense_columns(&mut gen, N_ADVICE, n);
            let instance = dense_columns(&mut gen, N_INSTANCE, n);
            let pt = point(&mut gen);

            let graph = SparseGraph::new(&flat, &outputs, &fixed, n, N_ADVICE);
            assert!(graph.programs.len() > 1, "seed {seed}: nothing was specialised");
            let (cols, w_len) = block(&advice, &instance, Fq::ONE);

            let mut vals = graph.template.clone();
            graph.set_challenges(&mut vals, &pt);
            let mut reference = flat.new_values_buffer(&pt.beta, &pt.theta, &pt.trash, &pt.y);

            for row in 0..n {
                let rotations: Vec<usize> = ROTATIONS
                    .iter()
                    .map(|&rot| (row as i32 + rot).rem_euclid(n as i32) as usize)
                    .collect();
                flat.evaluate(&mut reference, &fixed, &advice, &instance, &rotations, &Fq::ZERO);

                let (_, program) = graph.program(row);
                program.run(&mut vals, &fixed, &cols, w_len, row + 1, row, n - 1);
                for (o, (&out, &out_ref)) in program.outputs.iter().zip(outputs.iter()).enumerate() {
                    assert!(
                        vals[out as usize] == reference[out_ref as usize],
                        "seed {seed}: output {o} differs on row {row}"
                    );
                }
            }
        }
    }

    /// The degree a program reports for an output must bound the degree of
    /// that output in the folded variables (the witness and the challenges).
    ///
    /// Scaling every folded variable by `λ` makes an output of degree `d` a
    /// polynomial of degree `d` in `λ`, whose finite difference of order
    /// `d + 1` vanishes.
    #[test]
    fn reported_degrees_bound_the_outputs() {
        let n = 16;
        for seed in 0..20 {
            let mut gen = Gen::new(100 + seed);
            let (flat, outputs) = random_graph(&mut gen, 60);
            let fixed = sparse_columns(&mut gen, N_FIXED, n);
            let advice = dense_columns(&mut gen, N_ADVICE, n);
            let instance = dense_columns(&mut gen, N_INSTANCE, n);
            let pt = point(&mut gen);
            let graph = SparseGraph::new(&flat, &outputs, &fixed, n, N_ADVICE);

            // values[λ][row][output]
            let values: Vec<Vec<Vec<Fq>>> = (0..=MAX_DEGREE as u64 + 1)
                .map(|lambda| {
                    let lambda = Fq::from(lambda);
                    let scaled = Point {
                        beta: pt.beta * lambda,
                        gamma: pt.gamma * lambda,
                        theta: pt.theta.iter().map(|t| *t * lambda).collect(),
                        trash: pt.trash * lambda,
                        y: pt.y.iter().map(|y| *y * lambda).collect(),
                        beta_delta: Vec::new(),
                    };
                    let (cols, w_len) = block(&advice, &instance, lambda);
                    let mut vals = graph.template.clone();
                    graph.set_challenges(&mut vals, &scaled);
                    (0..n)
                        .map(|row| {
                            let (_, program) = graph.program(row);
                            program.run(&mut vals, &fixed, &cols, w_len, row + 1, row, n - 1);
                            program.outputs.iter().map(|&o| vals[o as usize]).collect()
                        })
                        .collect()
                })
                .collect();

            for row in 0..n {
                let (_, program) = graph.program(row);
                for (o, &d) in program.degrees.iter().enumerate() {
                    assert!(d <= MAX_DEGREE);
                    // ∑_i (-1)^i · C(d+1, i) · f(i) = 0 for deg f <= d.
                    let mut binomial = Fq::ONE;
                    let mut difference = Fq::ZERO;
                    for i in 0..=d + 1 {
                        let term = binomial * values[i][row][o];
                        difference += if i % 2 == 0 { term } else { -term };
                        binomial *= Fq::from((d + 1 - i) as u64)
                            * Fq::from(i as u64 + 1).invert().unwrap();
                    }
                    assert!(
                        difference == Fq::ZERO,
                        "seed {seed}: output {o} on row {row} exceeds degree {d}"
                    );
                }
            }
        }
    }

    #[test]
    fn product_and_derivative_matches_the_definition() {
        let mut gen = Gen::new(7);
        for n in 0..9 {
            let f: Vec<Fq> = (0..n).map(|_| gen.scalar()).collect();
            let product: Fq = f.iter().product();
            let derivative: Fq = (0..n)
                .map(|j| (0..n).filter(|&k| k != j).map(|k| f[k]).product::<Fq>())
                .sum();
            assert!(product_and_derivative(&f) == (product, derivative), "{n} inputs");
        }
    }
}
