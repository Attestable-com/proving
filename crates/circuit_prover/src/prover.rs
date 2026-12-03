use circuit_common::Qm31OpsTraceGenerator;
use circuit_common::preprocessed::PreprocessedCircuit;
use circuit_verifier::circuit_claim::{CircuitInteractionElements, lookup_sum};
pub use circuit_verifier::circuit_proof::CircuitProof;
use circuit_verifier::statement::{INTERACTION_POW_BITS, all_circuit_components};
use circuit_verifier::verify::CircuitPublicData;
use circuits_stark_verifier::proof::{Proof, ProofConfig};
use circuits_stark_verifier::proof_from_stark_proof::{nonce_value, proof_from_stark_proof};
use num_traits::Zero;
use stwo::core::channel::{Channel, MerkleChannel};
use stwo::core::fields::m31::BaseField;
use stwo::core::fields::qm31::QM31;
use stwo::core::pcs::PcsConfig;
use stwo::core::poly::circle::CanonicCoset;
use stwo::core::proof::ExtendedStarkProof;
use stwo::core::utils::MaybeOwned;
use stwo::core::vcs_lifted::blake2_merkle::{Blake2sM31MerkleChannel, Blake2sMerkleHasher};
use stwo::prover::backend::BackendForChannel;
pub use stwo::prover::backend::simd::SimdBackend;
pub use stwo::prover::mempool::BaseColumnPool;
use stwo::prover::poly::BitReversedOrder;
use stwo::prover::poly::circle::CircleEvaluation;
use stwo::prover::poly::twiddles::TwiddleTree;
use stwo::prover::{
    CommitmentSchemeProver, CommitmentTreeProver, ComponentProver, ProvingError, prove_ex,
};
use stwo_constraint_framework::PREPROCESSED_TRACE_IDX;

use crate::backend::CircuitBackend;
use crate::batching_grind::{BatchingGrindMerkleChannel, GrindBits, GrindNonces};
use crate::circuit_air::circuit_components::CircuitComponents;
use crate::circuit_hash::compute_circuit_hash;
use crate::witness::trace::{
    TraceGenerator, write_backend_interaction_trace, write_interaction_trace, write_trace,
};

const COMPOSITION_POLYNOMIAL_LOG_DEGREE_BOUND: u32 = 1;

#[cfg(test)]
#[path = "prover_test.rs"]
pub mod test;

pub fn prove_circuit_assignment<B>(
    values: &[QM31],
    preprocessed_circuit: &PreprocessedCircuit,
    base_column_pool: &BaseColumnPool<B>,
    pcs_config: PcsConfig,
) -> Result<CircuitProof<Blake2sMerkleHasher>, ProvingError>
where
    B: CircuitBackend + BackendForChannel<Blake2sM31MerkleChannel>,
{
    prove_circuit_assignment_with_channel::<Blake2sM31MerkleChannel, B>(
        values,
        preprocessed_circuit,
        base_column_pool,
        pcs_config,
    )
}

/// [`prove_circuit_assignment`] with a proof of work of `batching_pow_bits` between the sampled
/// values and the batching coefficient of the opened columns ([`crate::batching_grind`]); its
/// nonce is [`CircuitProof::batching_pow_nonce`]. A verifier checks it with
/// `ProofConfig::n_batching_pow_bits` set to the same bits.
pub fn prove_circuit_assignment_with_batching_pow<B>(
    values: &[QM31],
    preprocessed_circuit: &PreprocessedCircuit,
    base_column_pool: &BaseColumnPool<B>,
    pcs_config: PcsConfig,
    batching_pow_bits: u32,
) -> Result<CircuitProof<Blake2sMerkleHasher>, ProvingError>
where
    B: CircuitBackend + BackendForChannel<BatchingGrindMerkleChannel<Blake2sM31MerkleChannel>>,
{
    prove_circuit_assignment_with_grinds(
        values,
        preprocessed_circuit,
        base_column_pool,
        pcs_config,
        GrindBits::batching(batching_pow_bits),
    )
}

/// [`prove_circuit_assignment`] with the proofs of work of `grinds` inside the STARK proof
/// ([`crate::batching_grind`]): before the OODS point, before the batching coefficient and
/// before every FRI folding coefficient, each where configured. Their nonces are
/// [`CircuitProof::oods_pow_nonce`], [`CircuitProof::batching_pow_nonce`] and
/// [`CircuitProof::fold_pow_nonces`]; a verifier checks them with `ProofConfig::n_oods_pow_bits`,
/// `n_batching_pow_bits` and `n_fold_pow_bits` set to the same bits.
pub fn prove_circuit_assignment_with_grinds<B>(
    values: &[QM31],
    preprocessed_circuit: &PreprocessedCircuit,
    base_column_pool: &BaseColumnPool<B>,
    pcs_config: PcsConfig,
    grinds: GrindBits,
) -> Result<CircuitProof<Blake2sMerkleHasher>, ProvingError>
where
    B: CircuitBackend + BackendForChannel<BatchingGrindMerkleChannel<Blake2sM31MerkleChannel>>,
{
    let commitment = commit_preprocessed::<BatchingGrindMerkleChannel<Blake2sM31MerkleChannel>, B>(
        preprocessed_circuit,
        base_column_pool,
        pcs_config,
    );
    prove_circuit_with_commitment_and_grinds::<Blake2sM31MerkleChannel, B>(
        values,
        preprocessed_circuit,
        &commitment,
        base_column_pool,
        pcs_config,
        grinds,
    )
}

/// [`prove_circuit_assignment_with_grinds`] against a preprocessed commitment made by
/// [`commit_preprocessed`] for this circuit, `base_column_pool` and `pcs_config`: the
/// commitment is the same for every assignment of the circuit, so a caller proving several may
/// make it once.
pub fn prove_circuit_with_commitment_and_grinds<MC, B>(
    values: &[QM31],
    preprocessed_circuit: &PreprocessedCircuit,
    commitment: &PreprocessedCommitment<B, BatchingGrindMerkleChannel<MC>>,
    base_column_pool: &BaseColumnPool<B>,
    pcs_config: PcsConfig,
    grinds: GrindBits,
) -> Result<CircuitProof<MC::H>, ProvingError>
where
    MC: MerkleChannel,
    SimdBackend: BackendForChannel<MC>,
    B: CircuitBackend + BackendForChannel<BatchingGrindMerkleChannel<MC>>,
{
    prove_circuit_on_channel::<BatchingGrindMerkleChannel<MC>, B>(
        base_column_pool,
        &commitment.twiddles,
        preprocessed_circuit,
        MaybeOwned::Borrowed(&commitment.tree),
        Some(&commitment.evaluations),
        values,
        pcs_config,
        |components, channel, commitment_scheme| {
            prove_with_grinds(components, channel, commitment_scheme, grinds)
        },
    )
}

pub fn prove_circuit_assignment_with_channel<MC, B>(
    values: &[QM31],
    preprocessed_circuit: &PreprocessedCircuit,
    base_column_pool: &BaseColumnPool<B>,
    pcs_config: PcsConfig,
) -> Result<CircuitProof<MC::H>, ProvingError>
where
    MC: MerkleChannel,
    B: CircuitBackend + BackendForChannel<MC>,
{
    let PreprocessedCommitment { twiddles, tree, evaluations } =
        commit_preprocessed::<MC, B>(preprocessed_circuit, base_column_pool, pcs_config);
    prove_circuit_on_channel::<MC, B>(
        base_column_pool,
        &twiddles,
        preprocessed_circuit,
        MaybeOwned::Owned(tree),
        Some(&evaluations),
        values,
        pcs_config,
        |components, channel, commitment_scheme| {
            Ok((
                prove_ex::<B, MC>(components, channel, commitment_scheme, true)?,
                GrindNonces::default(),
            ))
        },
    )
}

/// What a circuit's proofs share: the twiddles, the committed preprocessed tree and, when the
/// backend makes the interaction traces ([`CircuitBackend::INTERACTION_TRACE`]), the
/// preprocessed trace's evaluations (otherwise empty).
pub struct PreprocessedCommitment<B: BackendForChannel<MC>, MC: MerkleChannel> {
    pub twiddles: TwiddleTree<B>,
    pub tree: CommitmentTreeProver<B, MC>,
    pub evaluations: Vec<CircleEvaluation<B, BaseField, BitReversedOrder>>,
}

/// The [`PreprocessedCommitment`] of `preprocessed_circuit`.
pub fn commit_preprocessed<MC, B>(
    preprocessed_circuit: &PreprocessedCircuit,
    base_column_pool: &BaseColumnPool<B>,
    pcs_config: PcsConfig,
) -> PreprocessedCommitment<B, MC>
where
    MC: MerkleChannel,
    B: CircuitBackend + BackendForChannel<MC>,
{
    // Precompute twiddles.
    // Account for blowup factor and for composition polynomial calculation (taking the max since
    // the composition polynomial is split prior to LDE).
    let twiddles = B::precompute_twiddles(
        CanonicCoset::new(
            preprocessed_circuit.trace_log_size
                + std::cmp::max(
                    pcs_config.fri_config.log_blowup_factor,
                    COMPOSITION_POLYNOMIAL_LOG_DEGREE_BOUND,
                ),
        )
        .circle_domain()
        .half_coset,
    );

    let preprocessed_trace = preprocessed_circuit.preprocessed_trace.get_trace::<B>();
    let evaluations = if B::INTERACTION_TRACE { preprocessed_trace.clone() } else { Vec::new() };
    let preprocessed_trace_polys = B::interpolate_columns(preprocessed_trace, &twiddles);

    let store_polynomials_coefficients = B::STORE_COEFFICIENTS;
    let preprocessed_tree = CommitmentTreeProver::<B, MC>::new(
        preprocessed_trace_polys,
        pcs_config.fri_config.log_blowup_factor,
        &twiddles,
        store_polynomials_coefficients,
        pcs_config.preprocessed_lifting_log_size,
        base_column_pool,
    );
    PreprocessedCommitment { twiddles, tree: preprocessed_tree, evaluations }
}

pub fn prove_circuit_with_precompute<'a, MC, B>(
    base_column_pool: &BaseColumnPool<B>,
    twiddles: &TwiddleTree<B>,
    preprocessed_circuit: &PreprocessedCircuit,
    preprocessed_tree: MaybeOwned<'a, CommitmentTreeProver<B, MC>>,
    values: &[QM31],
    pcs_config: PcsConfig,
) -> Result<CircuitProof<MC::H>, ProvingError>
where
    MC: MerkleChannel,
    B: CircuitBackend + BackendForChannel<MC>,
{
    prove_circuit_on_channel::<MC, B>(
        base_column_pool,
        twiddles,
        preprocessed_circuit,
        preprocessed_tree,
        None,
        values,
        pcs_config,
        |components, channel, commitment_scheme| {
            Ok((
                prove_ex::<B, MC>(components, channel, commitment_scheme, true)?,
                GrindNonces::default(),
            ))
        },
    )
}

/// [`prove_circuit_with_precompute`] on `MC`'s channel wrapped in
/// [`crate::batching_grind::BatchingGrindChannel`], armed for a proof of work of
/// `batching_pow_bits` before the batching coefficient.
pub fn prove_circuit_with_precompute_and_batching_pow<'a, MC, B>(
    base_column_pool: &BaseColumnPool<B>,
    twiddles: &TwiddleTree<B>,
    preprocessed_circuit: &PreprocessedCircuit,
    preprocessed_tree: MaybeOwned<'a, CommitmentTreeProver<B, BatchingGrindMerkleChannel<MC>>>,
    values: &[QM31],
    pcs_config: PcsConfig,
    batching_pow_bits: u32,
) -> Result<CircuitProof<MC::H>, ProvingError>
where
    MC: MerkleChannel,
    SimdBackend: BackendForChannel<MC>,
    B: CircuitBackend + BackendForChannel<BatchingGrindMerkleChannel<MC>>,
{
    prove_circuit_with_precompute_and_grinds::<MC, B>(
        base_column_pool,
        twiddles,
        preprocessed_circuit,
        preprocessed_tree,
        values,
        pcs_config,
        GrindBits::batching(batching_pow_bits),
    )
}

/// [`prove_circuit_with_precompute`] on `MC`'s channel wrapped in
/// [`crate::batching_grind::BatchingGrindChannel`], armed for the proofs of work of `grinds`.
pub fn prove_circuit_with_precompute_and_grinds<'a, MC, B>(
    base_column_pool: &BaseColumnPool<B>,
    twiddles: &TwiddleTree<B>,
    preprocessed_circuit: &PreprocessedCircuit,
    preprocessed_tree: MaybeOwned<'a, CommitmentTreeProver<B, BatchingGrindMerkleChannel<MC>>>,
    values: &[QM31],
    pcs_config: PcsConfig,
    grinds: GrindBits,
) -> Result<CircuitProof<MC::H>, ProvingError>
where
    MC: MerkleChannel,
    SimdBackend: BackendForChannel<MC>,
    B: CircuitBackend + BackendForChannel<BatchingGrindMerkleChannel<MC>>,
{
    prove_circuit_on_channel::<BatchingGrindMerkleChannel<MC>, B>(
        base_column_pool,
        twiddles,
        preprocessed_circuit,
        preprocessed_tree,
        None,
        values,
        pcs_config,
        |components, channel, commitment_scheme| {
            prove_with_grinds(components, channel, commitment_scheme, grinds)
        },
    )
}

/// The STARK prover on `MC`'s channel wrapped in
/// [`crate::batching_grind::BatchingGrindChannel`], armed for the proofs of work of `grinds`.
fn prove_with_grinds<MC, B>(
    components: &[&dyn ComponentProver<B>],
    channel: &mut <BatchingGrindMerkleChannel<MC> as MerkleChannel>::C,
    commitment_scheme: CommitmentSchemeProver<'_, B, BatchingGrindMerkleChannel<MC>>,
    grinds: GrindBits,
) -> Result<(ExtendedStarkProof<MC::H>, GrindNonces), ProvingError>
where
    MC: MerkleChannel,
    SimdBackend: BackendForChannel<MC>,
    B: CircuitBackend + BackendForChannel<BatchingGrindMerkleChannel<MC>>,
{
    channel.arm_grinds(grinds, None);
    let proof = prove_ex::<B, BatchingGrindMerkleChannel<MC>>(
        components,
        channel,
        commitment_scheme,
        true,
    )?;
    match channel.disarm_grinds() {
        Ok(outcome) => Ok((proof, outcome.nonces)),
        Err(e) => panic!("the grinds did not run as the prover's: {e}"),
    }
}

/// The circuit prover on `MC`'s channel; `prove` runs the STARK prover on the components and
/// returns the proof with the nonces of its grinds, if any. `preprocessed_evaluations` are the
/// preprocessed trace's evaluations when the backend makes the interaction traces (made here
/// when not given).
#[allow(clippy::too_many_arguments)]
fn prove_circuit_on_channel<'a, MC, B>(
    base_column_pool: &BaseColumnPool<B>,
    twiddles: &TwiddleTree<B>,
    preprocessed_circuit: &PreprocessedCircuit,
    preprocessed_tree: MaybeOwned<'a, CommitmentTreeProver<B, MC>>,
    preprocessed_evaluations: Option<&[CircleEvaluation<B, BaseField, BitReversedOrder>]>,
    values: &[QM31],
    pcs_config: PcsConfig,
    prove: impl FnOnce(
        &[&dyn ComponentProver<B>],
        &mut MC::C,
        CommitmentSchemeProver<'_, B, MC>,
    ) -> Result<(ExtendedStarkProof<MC::H>, GrindNonces), ProvingError>,
) -> Result<CircuitProof<MC::H>, ProvingError>
where
    MC: MerkleChannel,
    B: CircuitBackend + BackendForChannel<MC>,
{
    let PreprocessedCircuit {
        preprocessed_trace,
        first_permutation_row,
        n_outputs,
        trace_log_size: _,
    } = preprocessed_circuit;
    let trace_generator = TraceGenerator {
        qm31_ops_trace_generator: Qm31OpsTraceGenerator {
            first_permutation_row: *first_permutation_row,
        },
    };

    // Setup protocol.
    let channel = &mut MC::C::default();

    // Mix channel salt. Note that we first reduce it modulo `M31::P`, then cast it as QM31.
    let channel_salt = 0_u32;
    channel.mix_felts(&[channel_salt.into()]);
    pcs_config.mix_into(channel);
    let mut commitment_scheme =
        CommitmentSchemeProver::<B, MC>::with_memory_pool(pcs_config, twiddles, base_column_pool);

    if B::STORE_COEFFICIENTS {
        commitment_scheme.set_store_polynomials_coefficients();
    }

    // Grab the preprocessed root for the circuit hash before it is consumed by `commit_tree` below.
    let preprocessed_root = preprocessed_tree.commitment.root();

    // Preprocessed trace.
    commitment_scheme.commit_tree(preprocessed_tree, channel);

    // The preprocessed trace's evaluations on the backend, when it makes the interaction traces.
    let made;
    let preprocessed_evaluations = match preprocessed_evaluations {
        Some(evaluations) => evaluations,
        None if B::INTERACTION_TRACE => {
            made = preprocessed_trace.get_trace::<B>();
            &made
        }
        None => &[],
    };

    // Base trace.
    let mut tree_builder = commitment_scheme.tree_builder();
    let witness_span = tracing::info_span!("Circuit witness").entered();
    let (claim, component_log_sizes, interaction_generator, trace_evaluations) = write_trace(
        values,
        preprocessed_trace.clone(),
        preprocessed_evaluations,
        *n_outputs,
        &mut tree_builder,
        &trace_generator,
        twiddles,
    );
    drop(witness_span);

    let circuit_hash = compute_circuit_hash::<MC::H>(
        &component_log_sizes,
        pcs_config.fri_config.log_blowup_factor,
        preprocessed_root,
    );
    MC::mix_hash(channel, circuit_hash);
    claim.mix_into(channel);
    tree_builder.commit(channel);

    // Draw interaction elements.
    let interaction_pow_nonce = B::grind(channel, INTERACTION_POW_BITS);
    channel.mix_u64(interaction_pow_nonce);
    let interaction_elements = CircuitInteractionElements::draw(channel);

    // Interaction trace.
    let mut tree_builder = commitment_scheme.tree_builder();
    let interaction_span = tracing::info_span!("Circuit interaction").entered();
    let interaction_claim = if B::INTERACTION_TRACE {
        drop(interaction_generator);
        write_backend_interaction_trace(
            &component_log_sizes,
            &preprocessed_trace.ids(),
            preprocessed_evaluations,
            trace_evaluations,
            &mut tree_builder,
            &interaction_elements,
            twiddles,
        )
    } else {
        write_interaction_trace(
            &component_log_sizes,
            interaction_generator,
            &mut tree_builder,
            &interaction_elements,
            twiddles,
        )
    };
    drop(interaction_span);

    // Validate lookup argument.
    assert_eq!(lookup_sum(&claim, &interaction_claim, &interaction_elements), QM31::zero());

    interaction_claim.mix_into(channel);
    tree_builder.commit(channel);
    // Component provers.
    let circuit_components = CircuitComponents::<B>::on(
        &interaction_elements,
        &interaction_claim,
        &component_log_sizes,
        &preprocessed_trace.ids(),
    );
    let components = circuit_components.component_provers();

    // Prove stark.
    let (stark_proof, grinds) = prove(&components, channel, commitment_scheme)?;
    Ok(CircuitProof {
        pcs_config,
        claim,
        interaction_pow_nonce,
        oods_pow_nonce: grinds.oods,
        batching_pow_nonce: grinds.batching,
        fold_pow_nonces: grinds.folds,
        interaction_claim,
        stark_proof,
        channel_salt,
        circuit_hash,
    })
}

pub fn prepare_circuit_proof_for_circuit_verifier(
    circuit_proof: CircuitProof<Blake2sMerkleHasher>,
) -> (Proof<QM31>, CircuitPublicData) {
    let CircuitProof {
        pcs_config,
        claim,
        interaction_pow_nonce,
        oods_pow_nonce,
        batching_pow_nonce,
        fold_pow_nonces,
        interaction_claim,
        stark_proof,
        channel_salt,
        circuit_hash: _,
    } = circuit_proof;

    let public_data = CircuitPublicData { output_values: claim.output_values.clone() };

    let proof_config = ProofConfig::new(
        &all_circuit_components::<QM31>(),
        stark_proof.proof.sampled_values[PREPROCESSED_TRACE_IDX].len(),
        &pcs_config,
        INTERACTION_POW_BITS,
    );

    let mut proof = proof_from_stark_proof(
        &stark_proof,
        &proof_config,
        interaction_claim.claimed_sums.into_array().to_vec(),
        interaction_pow_nonce,
        channel_salt,
    );
    // The nonces of the grinds inside the STARK proof, where the proof has them; the bits they
    // are checked against are the verifier's own (`ProofConfig::n_oods_pow_bits`,
    // `n_batching_pow_bits`, `n_fold_pow_bits`).
    proof.oods_pow_nonce = oods_pow_nonce.map(nonce_value);
    proof.batching_pow_nonce = batching_pow_nonce.map(nonce_value);
    proof.fold_pow_nonces = fold_pow_nonces.into_iter().map(nonce_value).collect();
    (proof, public_data)
}
