use std::{hash::Hash, marker::PhantomData, time::Instant};

use ff::{FromUniformBytes, PrimeField, WithSmallOrderMulGroup};
use rand_core::{CryptoRng, RngCore};

use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

use crate::{
    plonk::{
        compute_h_poly, compute_nu_poly, compute_queries, evaluation::LookupAux, logup,
        partially_evaluate_identities, permutation, trash, write_evals_to_transcript, Circuit,
        Error, ProvingKey,
    },
    plonk::{
        linearization::prover::compute_linearization_poly,
        protogalaxy::evaluator::FoldingEvaluator,
        protogalaxy::utils::{
            batch_traces_fft, eval_lagrange_on_beta, fold_traces, FoldingDomain,
            FoldingLogupTrace, FoldingProverTrace,
        },
        prover::{compute_raw_trace_from_witness, synthesize_advice},
        traces::ProverTrace,
    },
    poly::{
        commitment::PolynomialCommitmentScheme, Coeff, EvaluationDomain, LagrangeCoeff,
        Polynomial, PolynomialLabel, ProverQuery,
    },
    transcript::{Hashable, Sampleable, Transcript},
    utils::arithmetic::eval_polynomial,
};

/// Protogalaxy prover: folds `NB_FOLDED` instances into a single accumulator.
#[derive(Debug)]
pub struct ProtogalaxyProver<
    F: WithSmallOrderMulGroup<3>,
    CS: PolynomialCommitmentScheme<F>,
    const NB_FOLDED: usize,
> {
    _phantom: PhantomData<(F, CS)>,
}

impl<F: WithSmallOrderMulGroup<3>, CS: PolynomialCommitmentScheme<F>, const NB_FOLDED: usize>
    ProtogalaxyProver<F, CS, NB_FOLDED>
{
    /// Fold `NB_FOLDED` circuit instances into one accumulator.
    ///
    /// The PLONK trace of each circuit in `circuits` is computed with
    /// `compute_raw_trace` and then all traces are folded via the protogalaxy
    /// protocol.
    ///
    /// # Proof and transcripts
    ///
    /// The proof has `NB_FOLDED + 1` parts:
    ///
    /// - one *trace proof* per instance, returned by this function. It holds
    ///   the commitments of that instance's PLONK trace, and is produced on a
    ///   transcript of its own, initialised with `T::init()`: the challenges of
    ///   an instance are derived from the verifying key, its public inputs and
    ///   its commitments only, as in a standalone PLONK proof.
    /// - the *folding proof*, written to `transcript`: the folding messages and
    ///   the final corrected PLONK proof of the folded instance.
    ///
    /// The folding transcript absorbs the verifying key and then one digest per
    /// trace transcript (a challenge squeezed once that trace is complete), in
    /// order, before any folding challenge is drawn. The folding challenges
    /// therefore depend on every instance and every trace commitment.
    ///
    /// Keeping the traces on independent transcripts is what lets the verifier
    /// read them in parallel: on a single transcript, hashing the commitments
    /// of all instances is one sequential chain.
    pub fn fold<C, T, R>(
        params: &CS::Parameters,
        pk: ProvingKey<F, CS>,
        circuits: Vec<C>,
        instances: &[&[&[F]]],
        mut rng: R,
        transcript: &mut T,
    ) -> Result<Vec<Vec<u8>>, Error>
    where
        C: Circuit<F>,
        T: Transcript + Send,
        R: CryptoRng + RngCore + Send,
        CS::Parameters: Sync,
        CS::Commitment: Hashable<T::Hash>,
        F: WithSmallOrderMulGroup<3>
            + Sampleable<T::Hash>
            + Hashable<T::Hash>
            + Hash
            + Ord
            + FromUniformBytes<64>,
    {
        assert_eq!(circuits.len(), NB_FOLDED);
        assert_eq!(instances.len(), NB_FOLDED);
        assert!(NB_FOLDED.is_power_of_two());

        let domain = pk.vk.get_domain();

        // ── Step 1: compute k standard PLONK traces ───────────────────────────
        // Each on its own transcript; see the documentation of this function.
        //
        // A trace has two halves. Synthesizing the circuit uses one thread and
        // depends on nothing but the circuit; the rest (commitments, permutation
        // and lookup arguments) is parallel within itself. The two are
        // pipelined: while the thread pool completes the trace of one instance,
        // this thread synthesizes the circuit of the next. (The circuits stay on
        // this thread, so they need not be `Send`.) `PG_NO_PIPELINE=1` runs the
        // two halves one after the other instead, for comparison.
        let t0 = Instant::now();
        let pipeline = std::env::var("PG_NO_PIPELINE").is_err();
        let mut trace_proofs: Vec<Vec<u8>> = Vec::with_capacity(NB_FOLDED);
        let mut trace_digests: Vec<F> = Vec::with_capacity(NB_FOLDED);
        let mut folding_traces: Vec<FoldingProverTrace<F>> = Vec::with_capacity(NB_FOLDED);

        let mut next_witness = match circuits.first() {
            Some(circuit) => Some(synthesize_advice(&pk, circuit, instances[0])?),
            None => None,
        };
        for i in 0..NB_FOLDED {
            let witness = next_witness.take().expect("one witness per instance");
            let mut trace_transcript = T::init();
            let complete_trace = |transcript: &mut T, rng: &mut R| {
                compute_raw_trace_from_witness(
                    params,
                    &pk,
                    witness,
                    #[cfg(feature = "committed-instances")] 0,
                    instances[i],
                    transcript,
                    rng,
                )
            };
            let synthesize_next = || {
                circuits.get(i + 1).map(|circuit| synthesize_advice(&pk, circuit, instances[i + 1]))
            };
            let (raw, next) = if pipeline {
                let (transcript, rng) = (&mut trace_transcript, &mut rng);
                std::thread::scope(|scope| {
                    let trace = scope.spawn(move || complete_trace(transcript, rng));
                    let next = synthesize_next();
                    (trace.join().expect("the trace computation panicked"), next)
                })
            } else {
                let raw = complete_trace(&mut trace_transcript, &mut rng);
                (raw, synthesize_next())
            };
            let raw = raw?;
            next_witness = next.transpose()?;

            trace_digests.push(trace_transcript.squeeze_challenge());
            trace_proofs.push(trace_transcript.finalize());
            // The raw trace is in Lagrange form, which is the form the folding
            // works in: nothing to convert.
            folding_traces.push(FoldingProverTrace {
                advice_polys: raw.advice_lagrange,
                instance_polys: raw.instance_values,
                lookups: raw
                    .lookups
                    .into_iter()
                    .map(|l| FoldingLogupTrace {
                        multiplicities: l.multiplicities,
                        helper_polys: l.helper_polys,
                        aggregator_poly: l.aggregator_poly,
                    })
                    .collect(),
                trash_polys: raw
                    .trashcans
                    .into_iter()
                    .map(|t| domain.coeff_to_lagrange(t.trash_poly))
                    .collect(),
                perm_polys: raw.permutations,
                beta: raw.beta,
                gamma: raw.gamma,
                theta: raw.theta,
                trash_challenge: raw.trash_challenge,
                y: raw.y,
            });
        }

        let traces_refs: Vec<&FoldingProverTrace<F>> = folding_traces.iter().collect();
        eprintln!("[protogalaxy] step1 compute_traces:     {:>8.2?}", t0.elapsed());

        // ── Step 2: protogalaxy challenges ────────────────────────────────────
        // Bind the folding transcript to the circuit and to the k traces.
        pk.vk.hash_into(transcript)?;
        for digest in trace_digests.iter() {
            transcript.common(digest)?;
        }
        let beta_pg: F = transcript.squeeze_challenge();

        // ── Step 3: Lagrange basis at beta ────────────────────────────────────
        let beta_coeffs = eval_lagrange_on_beta(domain, &beta_pg);

        // ── Step 4: set up the dk-domain ──────────────────────────────────────
        // The instances are interpolated over a domain H of size NB_FOLDED, and
        // G is evaluated on just enough cosets of H to recover the quotient K
        // exactly.
        let dk_domain = FoldingDomain::new(&pk.vk.cs, NB_FOLDED);

        // ── Steps 5-6: the quotient K = G / Z_dk ──────────────────────────────
        // G(x) = ⟨nu(W(x)), beta_coeffs⟩, with W the interpolant of the traces.
        // The evaluator works row block by row block and never materialises
        // W(x); see `evaluator.rs`.
        let t2 = Instant::now();
        let evaluator = FoldingEvaluator::new(&pk, traces_refs[0]);
        eprintln!(
            "[protogalaxy] step5 prepare_evaluator:  {:>8.2?}  ({})",
            t2.elapsed(),
            evaluator.stats(&dk_domain)
        );
        let t2 = Instant::now();
        let k_coeffs = evaluator.quotient(&dk_domain, &traces_refs, &beta_coeffs);
        eprintln!("[protogalaxy] step6 eval_G_poly:         {:>8.2?}", t2.elapsed());

        // `PG_CHECK_STEP6=1` recomputes K, and below the error terms, with the
        // generic evaluator on fully materialised traces, and asserts that the
        // results are identical.
        let reference = std::env::var("PG_CHECK_STEP6").is_ok().then(|| {
            let perm_pk_lag: Vec<Polynomial<F, LagrangeCoeff>> = pk
                .permutation
                .polys
                .iter()
                .map(|p| domain.coeff_to_lagrange(p.clone()))
                .collect();
            (
                domain.extended_to_lagrange(pk.l0.clone()),
                domain.extended_to_lagrange(pk.l_last.clone()),
                domain.extended_to_lagrange(pk.l_active_row.clone()),
                perm_pk_lag,
            )
        });
        let nu_ctx = reference.as_ref().map(|(l0, l_last, l_active, perm_pk)| NuContext {
            pk: &pk,
            domain,
            l0,
            l_last,
            l_active,
            perm_pk,
        });
        if let Some(nu_ctx) = &nu_ctx {
            let t = Instant::now();
            let lifted = batch_traces_fft(&dk_domain, &traces_refs);
            let g_poly: Vec<F> = lifted
                .par_iter()
                .map(|trace_t| {
                    let nu_t = nu_ctx.numerator(trace_t);
                    nu_t.values.iter().zip(beta_coeffs.iter()).map(|(v, b)| *v * b).sum()
                })
                .collect();
            let k_reference = dk_domain.quotient_coeffs(g_poly);
            assert_eq!(k_coeffs.len(), k_reference.len(), "step6: K length differs");
            for (i, (fast, refv)) in k_coeffs.iter().zip(k_reference.iter()).enumerate() {
                assert!(
                    fast == refv,
                    "step6: K differs from reference at coefficient {i}"
                );
            }
            eprintln!(
                "[protogalaxy] step6 REFERENCE (check): {:>8.2?}  -- K identical",
                t.elapsed()
            );
        }

        // ── Step 7: compute K = G / Z_dk and commit ───────────────────────────
        let t3 = Instant::now();
        let k_poly: Polynomial<F, Coeff> = Polynomial {
            values: k_coeffs,
            _marker: PhantomData,
        };

        let k_commitment = CS::commit(params, &k_poly, PolynomialLabel::Custom("protogalaxy_K".into()));
        transcript.write(&k_commitment)?;

        let gamma: F = transcript.squeeze_challenge();
        eprintln!("[protogalaxy] step7 K_commit:            {:>8.2?}", t3.elapsed());

        // ── Step 8-9: fold traces at gamma, compute nu(folded) ────────────────
        // E[j] = nu(folded)(ω^j) by the Protogalaxy identity.
        let t4 = Instant::now();
        let folded = fold_traces(&dk_domain, &traces_refs, &gamma);

        let error_terms = evaluator.numerator(&folded);

        if let Some(nu_ctx) = &nu_ctx {
            for reference in [nu_ctx.numerator(&folded), nu_ctx.numerator_reference(&folded)] {
                assert_eq!(error_terms.len(), reference.values.len());
                for (i, (fast, refv)) in error_terms.iter().zip(reference.values.iter()).enumerate()
                {
                    assert!(
                        fast == refv,
                        "step8-9: error_terms differ from reference at row {i}"
                    );
                }
            }
            eprintln!("[protogalaxy] step8-9 REFERENCE (check): error_terms identical");
        }
        eprintln!("[protogalaxy] step8-9 fold+nu_folded:   {:>8.2?}", t4.elapsed());

        // K(gamma) is the evaluation of the *committed* polynomial: it is opened
        // at gamma in the final multi-open, so the verifier checks this value
        // against the commitment sent in step 7.
        let k_at_gamma = eval_polynomial(&k_poly.values, gamma);

        // Sanity check of the folding identity E(beta_pg) = G(gamma) =
        // Z_dk(gamma) * K(gamma), which the verifier enforces. It can only fail
        // if the committed K is not the true quotient G / Z_dk, i.e. if the
        // dk-domain has too few points for its degree.
        let z_dk_at_gamma = dk_domain.vanishing_at(gamma);
        let e_at_beta_pg: F = error_terms.iter().zip(beta_coeffs.iter()).map(|(e, b)| *e * b).sum();
        assert!(
            e_at_beta_pg == z_dk_at_gamma * k_at_gamma,
            "protogalaxy: E(beta) != Z(gamma) * K(gamma); the committed K is aliased"
        );
        transcript.write(&k_at_gamma)?;

        // ── Step 10: commit to error polynomial ───────────────────────────────
        let t5 = Instant::now();
        let error_lagrange: Polynomial<F, LagrangeCoeff> = Polynomial {
            values: error_terms,
            _marker: PhantomData,
        };
        let error_coeff = domain.lagrange_to_coeff(error_lagrange.clone());
        let error_commitment =
            CS::commit(params, &error_lagrange, PolynomialLabel::Custom("protogalaxy_error".into()));
        transcript.write(&error_commitment)?;
        eprintln!("[protogalaxy] step10 error_commit:      {:>8.2?}", t5.elapsed());

        // ── Step 11: finalise proof with error correction ─────────────────────
        let t6 = Instant::now();
        let folded_trace = into_prover_trace(domain, folded);
        let result = finalise_folded_proof(
            params, &pk, folded_trace, beta_pg, error_coeff, gamma, k_poly, transcript,
        );
        eprintln!("[protogalaxy] step11 finalise_proof:    {:>8.2?}", t6.elapsed());
        result.map(|()| trace_proofs)
    }
}



/// The generic PLONK evaluator, applied to a fully materialised trace.
///
/// The prover does not use it: it evaluates the numerator with
/// `FoldingEvaluator`. This is the reference that `PG_CHECK_STEP6=1` checks
/// that evaluator against, in two variants.
struct NuContext<'a, F: WithSmallOrderMulGroup<3>, CS: PolynomialCommitmentScheme<F>> {
    pk: &'a ProvingKey<F, CS>,
    domain: &'a EvaluationDomain<F>,
    l0: &'a Polynomial<F, LagrangeCoeff>,
    l_last: &'a Polynomial<F, LagrangeCoeff>,
    l_active: &'a Polynomial<F, LagrangeCoeff>,
    perm_pk: &'a [Polynomial<F, LagrangeCoeff>],
}

impl<F: WithSmallOrderMulGroup<3>, CS: PolynomialCommitmentScheme<F>> NuContext<'_, F, CS> {
    /// The generic evaluator on the trace as it is, in Lagrange form.
    fn numerator(&self, trace: &FoldingProverTrace<F>) -> Polynomial<F, LagrangeCoeff> {
        let lookup_aux: Vec<LookupAux<'_, F, LagrangeCoeff>> = trace
            .lookups
            .iter()
            .map(|l| LookupAux {
                helpers: &l.helper_polys,
                aggregator: &l.aggregator_poly,
                multiplicities: &l.multiplicities,
            })
            .collect();

        self.pk.ev.evaluate_numerator_prepared(
            self.domain,
            &self.pk.vk.cs,
            &trace.advice_polys,
            &trace.instance_polys,
            &self.pk.fixed_values,
            &trace.y,
            trace.beta,
            trace.gamma,
            &trace.theta,
            trace.trash_challenge,
            &lookup_aux,
            &trace.trash_polys,
            &trace.perm_polys,
            self.l0,
            self.l_last,
            self.l_active,
            self.perm_pk,
        )
    }

    /// The generic evaluator through its coefficient-form entry point, the one
    /// the PLONK prover itself uses: the auxiliary polynomials are converted
    /// to coefficient form and back.
    fn numerator_reference(&self, trace: &FoldingProverTrace<F>) -> Polynomial<F, LagrangeCoeff> {
        let to_coeff = |q: &Polynomial<F, LagrangeCoeff>| self.domain.lagrange_to_coeff(q.clone());

        let lookups: Vec<logup::prover::Committed<F>> = trace
            .lookups
            .iter()
            .map(|l| logup::prover::Committed {
                multiplicities: to_coeff(&l.multiplicities),
                helper_polys: l.helper_polys.iter().map(&to_coeff).collect(),
                aggregator_poly: to_coeff(&l.aggregator_poly),
            })
            .collect();
        let trashcans: Vec<trash::prover::Committed<F>> = trace
            .trash_polys
            .iter()
            .map(|q| trash::prover::Committed {
                trash_poly: to_coeff(q),
            })
            .collect();
        let permutations = permutation::prover::Committed {
            sets: trace
                .perm_polys
                .iter()
                .map(|q| permutation::prover::CommittedSet {
                    permutation_product_poly: to_coeff(q),
                })
                .collect(),
        };

        self.pk.ev.evaluate_numerator(
            self.domain,
            &self.pk.vk.cs,
            &trace.advice_polys,
            &trace.instance_polys,
            &self.pk.fixed_values,
            &trace.y,
            trace.beta,
            trace.gamma,
            &trace.theta,
            trace.trash_challenge,
            &lookups,
            &trashcans,
            &permutations,
            self.l0,
            self.l_last,
            self.l_active,
            self.perm_pk,
        )
    }
}

/// Convert a `FoldingProverTrace` back to a `ProverTrace`.
fn into_prover_trace<F: PrimeField + WithSmallOrderMulGroup<3>>(
    domain: &EvaluationDomain<F>,
    folded: FoldingProverTrace<F>,
) -> ProverTrace<F> {
    let advice_polys: Vec<Polynomial<F, Coeff>> = folded
        .advice_polys
        .iter()
        .map(|p| domain.lagrange_to_coeff(p.clone()))
        .collect();

    let instance_values = folded.instance_polys.clone();
    let instance_polys: Vec<Polynomial<F, Coeff>> = folded
        .instance_polys
        .into_iter()
        .map(|p| domain.lagrange_to_coeff(p))
        .collect();

    // The folding trace is entirely in Lagrange form; the openings and
    // `compute_nu_poly` need coefficient form. This is the only place the
    // conversion is paid, and only for the single folded trace.
    let to_coeff = |p: Polynomial<F, LagrangeCoeff>| domain.lagrange_to_coeff(p);

    let lookups = folded
        .lookups
        .into_iter()
        .map(|l| logup::prover::Committed {
            multiplicities: to_coeff(l.multiplicities),
            helper_polys: l.helper_polys.into_iter().map(to_coeff).collect(),
            aggregator_poly: to_coeff(l.aggregator_poly),
        })
        .collect();

    let trashcans = folded
        .trash_polys
        .into_iter()
        .map(|p| trash::prover::Committed {
            trash_poly: to_coeff(p),
        })
        .collect();

    let permutations = permutation::prover::Committed {
        sets: folded
            .perm_polys
            .into_iter()
            .map(|p| permutation::prover::CommittedSet {
                permutation_product_poly: to_coeff(p),
            })
            .collect(),
    };

    ProverTrace {
        advice_polys,
        instance_polys,
        instance_values,
        lookups,
        trashcans,
        permutations,
        beta: folded.beta,
        gamma: folded.gamma,
        theta: folded.theta,
        trash_challenge: folded.trash_challenge,
        y: folded.y,
    }
}

/// Finalise the protogalaxy proof: same as `finalise_proof` but subtracts the
/// error polynomial from `nu` before dividing, and adds extra PCS queries: the
/// error polynomial at `x` and `beta_pg`, and the folding quotient `K` at
/// `folding_gamma`.
#[allow(clippy::too_many_arguments)]
fn finalise_folded_proof<F, CS, T>(
    params: &CS::Parameters,
    pk: &ProvingKey<F, CS>,
    trace: ProverTrace<F>,
    beta_pg: F,
    error_coeff: Polynomial<F, Coeff>,
    folding_gamma: F,
    k_poly: Polynomial<F, Coeff>,
    transcript: &mut T,
) -> Result<(), Error>
where
    F: WithSmallOrderMulGroup<3>
        + Sampleable<T::Hash>
        + Hashable<T::Hash>
        + Hash
        + Ord
        + FromUniformBytes<64>,
    CS: PolynomialCommitmentScheme<F>,
    T: Transcript,
    CS::Commitment: Hashable<T::Hash>,
{
    let domain = pk.vk.get_domain();

    // Compute nu(folded_witness) and subtract error correction.
    let nu = compute_nu_poly(pk, &trace);
    let error_ext = domain.coeff_to_extended(error_coeff.clone());
    let nu_corrected = nu - &error_ext;

    // Commit to corrected quotient h = (nu - E) / Z_n.
    let quotient_limbs = compute_h_poly::<F, CS, T>(params, domain, nu_corrected, transcript)?;

    let ProverTrace {
        advice_polys,
        instance_polys,
        lookups,
        trashcans,
        permutations,
        beta,
        gamma,
        theta,
        trash_challenge,
        y,
        ..
    } = trace;

    let x: F = transcript.squeeze_challenge();

    let crate::plonk::prover::Evals {
        fixed_evals,
        instance_evals,
        advice_evals,
        ..
    } = write_evals_to_transcript(pk, 0, &instance_polys, &advice_polys, x, transcript)?;

    // Write the error polynomial evaluation at x.
    let error_at_x = eval_polynomial(&error_coeff.values, x);
    transcript.write(&error_at_x)?;

    let permutations_common = pk.permutation.evaluate(x, transcript)?;
    let permutations_eval = permutations.evaluate(pk, x, transcript)?;
    let lookups_eval: Vec<logup::prover::Evaluated<F>> = lookups
        .into_iter()
        .map(|p| p.evaluate(pk, x, transcript))
        .collect::<Result<Vec<_>, _>>()?;
    let trashcans_eval: Vec<trash::prover::Evaluated<F>> = trashcans
        .into_iter()
        .map(|p| p.evaluate(x, transcript))
        .collect::<Result<Vec<_>, _>>()?;

    let splitting_factor = x.pow_vartime([pk.vk.n() - 1]);
    let xn = splitting_factor * x;

    let expressions = partially_evaluate_identities(
        &pk.vk,
        &fixed_evals,
        &instance_evals,
        &advice_evals,
        &permutations_eval.evaluated,
        lookups_eval.iter().map(|inner| &inner.evaluated),
        trashcans_eval.iter().map(|inner| &inner.evaluated),
        &permutations_common,
        x,
        xn,
        beta,
        gamma,
        &theta,
        trash_challenge,
    );

    let (lin_poly_non_constant_part, _) =
        compute_linearization_poly(expressions, pk, &y, xn, splitting_factor, quotient_limbs);

    let mut queries = compute_queries(
        pk,
        0,
        &instance_polys,
        &advice_polys,
        &permutations_eval,
        &lookups_eval,
        &trashcans_eval,
        x,
        &lin_poly_non_constant_part,
    );

    // Extra queries for the error polynomial.
    queries.push(ProverQuery::new(x, &error_coeff));
    queries.push(ProverQuery::new(beta_pg, &error_coeff));
    // Opening of the folding quotient K at the folding challenge.
    queries.push(ProverQuery::new(folding_gamma, &k_poly));

    CS::multi_open(params, &queries, transcript).map_err(|_| Error::ConstraintSystemFailure)
}
