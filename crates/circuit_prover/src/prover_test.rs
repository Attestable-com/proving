use circuit_common::finalize::pad_context;
use circuit_common::preprocessed::PreprocessedCircuit;
use circuit_verifier::circuit_claim::{
    CircuitInteractionElements, column_log_sizes_per_tree, lookup_sum,
};
use circuit_verifier::statement::{
    INTERACTION_POW_BITS, all_circuit_components, circuit_component_log_sizes,
};
use circuit_verifier::verify::{
    CircuitConfig, verify_circuit, verify_circuit_with_batching_pow, verify_circuit_with_inner_pows,
};
use circuits::blake::{blake_g_gate, blake2s_m31, m31_to_u32, triple_xor};
use circuits::context::{Context, Var};
use circuits::eval;
use circuits::ivalue::{IValue, NoValue, qm31_from_u32s};
use circuits::ops::{guess, permute};
use circuits::utils::le_u32s_from_bytes;
use circuits_stark_verifier::proof::InnerPowBits;
use circuits_stark_verifier::proof_from_stark_proof::nonce_value;
use expect_test::expect;
use num_traits::{One, Zero};
use stwo::core::channel::{Channel, MerkleChannel};
use stwo::core::fields::qm31::QM31;
use stwo::core::pcs::CommitmentSchemeVerifier;
use stwo::core::vcs::blake2_hash::Blake2sHash;
use stwo::core::vcs_lifted::blake2_merkle::{Blake2sM31MerkleChannel, Blake2sMerkleHasher};
use stwo::core::vcs_lifted::poseidon252_merkle::Poseidon252MerkleChannel;
use stwo::prover::backend::BackendForChannel;

use crate::batching_grind::{
    BatchingGrindChannel, BatchingGrindMerkleChannel, GrindBits, GrindNonces,
};
use crate::circuit_air::circuit_components::CircuitComponents;
use crate::circuit_hash::compute_circuit_hash;
use crate::prover::{
    BaseColumnPool, CircuitProof, SimdBackend, prepare_circuit_proof_for_circuit_verifier,
    prove_circuit_assignment, prove_circuit_assignment_with_batching_pow,
    prove_circuit_assignment_with_channel, prove_circuit_assignment_with_grinds,
};
use crate::test_utils::default_circuit_pcs_config;
// Not a power of 2 so that we can test component padding.
const N: usize = 1030;

pub fn build_fibonacci_context() -> Context<QM31> {
    let mut context = Context::<QM31>::new(1);

    let (mut a, mut b) = (guess(&mut context, QM31::zero()), guess(&mut context, QM31::one()));
    for _ in 2..N {
        (a, b) = (b, eval!(&mut context, (a) + (b)));
    }

    expect![[r#"
        (809871181 + 0i) + (0 + 0i)u
    "#]]
    .assert_debug_eq(&context.get(b));
    context.set_outputs(&[b]);

    context
}

pub fn build_permutation_context() -> Context<QM31> {
    let mut context = Context::<QM31>::default();

    let a = guess(&mut context, qm31_from_u32s(0, 2, 0, 2));
    let b = guess(&mut context, qm31_from_u32s(1, 1, 1, 1));

    let outputs = permute(&mut context, &[a, b], IValue::sort_by_u_coordinate);
    let _outputs = permute(&mut context, &outputs, IValue::sort_by_u_coordinate);

    context
}

pub fn build_blake_context() -> Context<QM31> {
    let mut context = Context::<QM31>::default();
    context.enable_assert_eq_on_eval();

    let mut inputs: Vec<Var> = vec![];
    let n_inputs = 9;
    let n_bytes = n_inputs * 16;
    let n_blakes = 15;
    for i in 0..n_inputs {
        inputs.push(guess(
            &mut context,
            qm31_from_u32s(4 * i + 82, 4 * i + 83, 4 * i + 84, 4 * i + 85),
        ));
    }
    for _ in 0..n_blakes {
        let output = blake2s_m31(&mut context, &inputs, n_bytes as usize);
        eval!(&mut context, (output.0) + (output.1));
    }

    context
}

pub fn build_triple_xor_context() -> Context<QM31> {
    let mut context = Context::<QM31>::default();

    // Inputs are u32 values packed as (low_16, high_16, 0, 0).
    // 42 ^ 17 ^ 55 = 12
    let a = guess(&mut context, qm31_from_u32s(42, 0, 0, 0));
    let b = guess(&mut context, qm31_from_u32s(17, 0, 0, 0));
    let c = guess(&mut context, qm31_from_u32s(55, 0, 0, 0));
    let out = triple_xor(&mut context, a, b, c);
    expect![[r#"
        (12 + 0i) + (0 + 0i)u
    "#]]
    .assert_debug_eq(&context.get(out));

    // 0x10000 ^ 0x20000 ^ 0x30001 = 1
    let a = guess(&mut context, qm31_from_u32s(0, 1, 0, 0));
    let b = guess(&mut context, qm31_from_u32s(0, 2, 0, 0));
    let c = guess(&mut context, qm31_from_u32s(1, 3, 0, 0));
    let out = triple_xor(&mut context, a, b, c);
    expect![[r#"
        (1 + 0i) + (0 + 0i)u
    "#]]
    .assert_debug_eq(&context.get(out));

    // 0x30005 ^ 0x10007 ^ 0x4000b = 0x60009
    let a = guess(&mut context, qm31_from_u32s(5, 3, 0, 0));
    let b = guess(&mut context, qm31_from_u32s(7, 1, 0, 0));
    let c = guess(&mut context, qm31_from_u32s(11, 4, 0, 0));
    let out = triple_xor(&mut context, a, b, c);
    expect![[r#"
        (9 + 6i) + (0 + 0i)u
    "#]]
    .assert_debug_eq(&context.get(out));

    context
}

pub fn build_m31_to_u32_context() -> Context<QM31> {
    let mut context = Context::<QM31>::default();

    let a = guess(&mut context, QM31::from(42));
    let out_a = m31_to_u32(&mut context, a);
    expect![[r#"
        (42 + 0i) + (0 + 0i)u
    "#]]
    .assert_debug_eq(&context.get(out_a));

    let b = guess(&mut context, QM31::from(100_000));
    let out_b = m31_to_u32(&mut context, b);
    expect![[r#"
        (34464 + 1i) + (0 + 0i)u
    "#]]
    .assert_debug_eq(&context.get(out_b));

    let c = guess(&mut context, QM31::from(2_000_042));
    let out_c = m31_to_u32(&mut context, c);
    expect![[r#"
        (33962 + 30i) + (0 + 0i)u
    "#]]
    .assert_debug_eq(&context.get(out_c));

    context
}

pub fn build_blake_g_gate_context() -> Context<QM31> {
    let mut context = Context::<QM31>::default();

    // Inputs are u32 values packed as (low_16, high_16, 0, 0).
    // G(305419896, 4294967295, 2147483647, 123456789, 987654321, 468798)
    //   => (2827666065, 4146123195, 3407348176, 3638212488)
    let a = guess(&mut context, qm31_from_u32s(22136, 4660, 0, 0));
    let b = guess(&mut context, qm31_from_u32s(65535, 65535, 0, 0));
    let c = guess(&mut context, qm31_from_u32s(65535, 32767, 0, 0));
    let d = guess(&mut context, qm31_from_u32s(52501, 1883, 0, 0));
    let f0 = guess(&mut context, qm31_from_u32s(26801, 15070, 0, 0));
    let f1 = guess(&mut context, qm31_from_u32s(10046, 7, 0, 0));

    let (out_a, out_b, out_c, out_d) = blake_g_gate(&mut context, a, b, c, d, f0, f1);
    expect![[r#"
        (49809 + 43146i) + (0 + 0i)u
    "#]]
    .assert_debug_eq(&context.get(out_a));
    expect![[r#"
        (53691 + 63264i) + (0 + 0i)u
    "#]]
    .assert_debug_eq(&context.get(out_b));
    expect![[r#"
        (464 + 51992i) + (0 + 0i)u
    "#]]
    .assert_debug_eq(&context.get(out_c));
    expect![[r#"
        (46984 + 55514i) + (0 + 0i)u
    "#]]
    .assert_debug_eq(&context.get(out_d));

    context
}

/// Verifies a [`CircuitProof`] using the stwo verifier, the grind before the batching
/// coefficient checked when `batching_pow_bits` is given. Panics on a proof the verifier
/// refuses.
fn stwo_verify<MC: MerkleChannel>(
    circuit_proof: CircuitProof<MC::H>,
    preprocessed_circuit: &PreprocessedCircuit,
) where
    SimdBackend: BackendForChannel<MC>,
{
    stwo_verify_with_batching_pow::<MC>(circuit_proof, preprocessed_circuit, None).unwrap();
}

fn stwo_verify_with_batching_pow<MC: MerkleChannel>(
    circuit_proof: CircuitProof<MC::H>,
    preprocessed_circuit: &PreprocessedCircuit,
    batching_pow_bits: Option<u32>,
) -> Result<(), String>
where
    SimdBackend: BackendForChannel<MC>,
{
    let bits = GrindBits { batching: batching_pow_bits, ..GrindBits::default() };
    stwo_verify_with_grinds::<MC>(circuit_proof, preprocessed_circuit, bits)
}

fn stwo_verify_with_grinds<MC: MerkleChannel>(
    circuit_proof: CircuitProof<MC::H>,
    preprocessed_circuit: &PreprocessedCircuit,
    bits: GrindBits,
) -> Result<(), String>
where
    SimdBackend: BackendForChannel<MC>,
{
    let CircuitProof {
        claim,
        interaction_claim,
        pcs_config,
        stark_proof: proof,
        interaction_pow_nonce,
        oods_pow_nonce,
        batching_pow_nonce,
        fold_pow_nonces,
        channel_salt,
        circuit_hash: _,
    } = circuit_proof;

    let preprocessed_column_log_sizes = preprocessed_circuit.preprocessed_trace.log_sizes();
    let log_sizes = circuit_component_log_sizes(
        &all_circuit_components::<NoValue>(),
        &preprocessed_column_log_sizes,
    );

    let log_blowup_factor = pcs_config.fri_config.log_blowup_factor;
    let verifier_channel = &mut BatchingGrindChannel::<MC::C>::default();
    verifier_channel.mix_felts(&[channel_salt.into()]);
    pcs_config.mix_into(verifier_channel);
    let commitment_scheme =
        &mut CommitmentSchemeVerifier::<BatchingGrindMerkleChannel<MC>>::new(pcs_config);

    let [trace_log_sizes, interaction_log_sizes] = column_log_sizes_per_tree(&log_sizes);

    commitment_scheme.commit(
        proof.proof.commitments[0],
        &preprocessed_circuit.preprocessed_trace.log_sizes().values().copied().collect::<Vec<_>>(),
        verifier_channel,
    );
    let preprocessed_root = proof.proof.commitments[0];
    let circuit_hash =
        compute_circuit_hash::<MC::H>(&log_sizes, log_blowup_factor, preprocessed_root);
    BatchingGrindMerkleChannel::<MC>::mix_hash(verifier_channel, circuit_hash);
    claim.mix_into(verifier_channel);
    commitment_scheme.commit(proof.proof.commitments[1], &trace_log_sizes, verifier_channel);

    if !verifier_channel.verify_pow_nonce(INTERACTION_POW_BITS, interaction_pow_nonce) {
        return Err("interaction proof of work".into());
    }

    verifier_channel.mix_u64(interaction_pow_nonce);
    let interaction_elements = CircuitInteractionElements::draw(verifier_channel);

    interaction_claim.mix_into(verifier_channel);

    commitment_scheme.commit(proof.proof.commitments[2], &interaction_log_sizes, verifier_channel);

    // Build components for constraint verification.
    let components = CircuitComponents::new(
        &interaction_elements,
        &interaction_claim,
        &log_sizes,
        &preprocessed_circuit.preprocessed_trace.ids(),
    );
    if bits.batching.is_some() != batching_pow_nonce.is_some() {
        return Err("the batching nonce does not match the verifier's configuration".into());
    }
    verifier_channel.arm_grinds(
        bits,
        Some(GrindNonces {
            oods: oods_pow_nonce,
            batching: batching_pow_nonce,
            folds: fold_pow_nonces,
        }),
    );
    let verdict = stwo::core::verifier::verify_ex(
        &components.components(),
        verifier_channel,
        commitment_scheme,
        proof.proof,
        true,
    );
    if !verifier_channel.disarm_grinds()?.ok {
        return Err("the grind before the batching coefficient fails".into());
    }
    verdict.map_err(|e| e.to_string())?;

    if lookup_sum(&claim, &interaction_claim, &interaction_elements) != QM31::zero() {
        return Err("logup sum".into());
    }
    Ok(())
}

#[test]
fn test_prove_and_stark_verify_poseidon252_channel() {
    let mut fibonacci_context = build_fibonacci_context().finalize(false);
    fibonacci_context.validate_circuit();

    let preprocessed_circuit = PreprocessedCircuit::preprocess_circuit(&mut fibonacci_context);
    let circuit_proof =
        prove_circuit_assignment_with_channel::<Poseidon252MerkleChannel, SimdBackend>(
            fibonacci_context.values(),
            &preprocessed_circuit,
            &BaseColumnPool::<SimdBackend>::new(),
            default_circuit_pcs_config(preprocessed_circuit.trace_log_size),
        )
        .unwrap();
    stwo_verify::<Poseidon252MerkleChannel>(circuit_proof, &preprocessed_circuit);
}

#[test]
fn test_prove_and_stark_verify_blake_gate_context() {
    let mut blake_context = build_blake_context().finalize(false);
    blake_context.validate_circuit();

    let preprocessed_circuit = PreprocessedCircuit::preprocess_circuit(&mut blake_context);
    let circuit_proof = prove_circuit_assignment(
        blake_context.values(),
        &preprocessed_circuit,
        &BaseColumnPool::<SimdBackend>::new(),
        default_circuit_pcs_config(preprocessed_circuit.trace_log_size),
    )
    .unwrap();
    stwo_verify::<Blake2sM31MerkleChannel>(circuit_proof, &preprocessed_circuit);
}

#[test]
fn test_prove_and_stark_verify_permutation_context() {
    let mut permutation_context = build_permutation_context().finalize(false);
    permutation_context.validate_circuit();

    let preprocessed_circuit = PreprocessedCircuit::preprocess_circuit(&mut permutation_context);
    let circuit_proof = prove_circuit_assignment(
        permutation_context.values(),
        &preprocessed_circuit,
        &BaseColumnPool::<SimdBackend>::new(),
        default_circuit_pcs_config(preprocessed_circuit.trace_log_size),
    )
    .unwrap();
    stwo_verify::<Blake2sM31MerkleChannel>(circuit_proof, &preprocessed_circuit);
}

#[test]
fn test_prove_and_stark_verify_fibonacci_context() {
    let mut fibonacci_context = build_fibonacci_context().finalize(false);
    fibonacci_context.validate_circuit();

    let preprocessed_circuit = PreprocessedCircuit::preprocess_circuit(&mut fibonacci_context);
    let circuit_proof = prove_circuit_assignment(
        fibonacci_context.values(),
        &preprocessed_circuit,
        &BaseColumnPool::<SimdBackend>::new(),
        default_circuit_pcs_config(preprocessed_circuit.trace_log_size),
    )
    .unwrap();
    stwo_verify::<Blake2sM31MerkleChannel>(circuit_proof, &preprocessed_circuit);
}

#[test]
fn test_prove_and_stark_verify_triple_xor_context() {
    let mut triple_xor_context = build_triple_xor_context().finalize(false);
    triple_xor_context.validate_circuit();

    let preprocessed_circuit = PreprocessedCircuit::preprocess_circuit(&mut triple_xor_context);
    let circuit_proof = prove_circuit_assignment(
        triple_xor_context.values(),
        &preprocessed_circuit,
        &BaseColumnPool::<SimdBackend>::new(),
        default_circuit_pcs_config(preprocessed_circuit.trace_log_size),
    )
    .unwrap();
    stwo_verify::<Blake2sM31MerkleChannel>(circuit_proof, &preprocessed_circuit);
}

#[test]
fn test_prove_and_stark_verify_m31_to_u32_context() {
    let mut m31_to_u32_context = build_m31_to_u32_context().finalize(false);
    m31_to_u32_context.validate_circuit();

    let preprocessed_circuit = PreprocessedCircuit::preprocess_circuit(&mut m31_to_u32_context);
    let circuit_proof = prove_circuit_assignment(
        m31_to_u32_context.values(),
        &preprocessed_circuit,
        &BaseColumnPool::<SimdBackend>::new(),
        default_circuit_pcs_config(preprocessed_circuit.trace_log_size),
    )
    .unwrap();
    stwo_verify::<Blake2sM31MerkleChannel>(circuit_proof, &preprocessed_circuit);
}

#[test]
fn test_prove_and_stark_verify_blake_g_gate_context() {
    let mut blake_g_gate_context = build_blake_g_gate_context().finalize(false);
    blake_g_gate_context.validate_circuit();

    let preprocessed_circuit = PreprocessedCircuit::preprocess_circuit(&mut blake_g_gate_context);
    let circuit_proof = prove_circuit_assignment(
        blake_g_gate_context.values(),
        &preprocessed_circuit,
        &BaseColumnPool::<SimdBackend>::new(),
        default_circuit_pcs_config(preprocessed_circuit.trace_log_size),
    )
    .unwrap();
    stwo_verify::<Blake2sM31MerkleChannel>(circuit_proof, &preprocessed_circuit);
}

/// Verifies a [`CircuitProof`] using the circuit verifier. Requires the expected
/// `preprocessed_root` of the preprocessed trace.
fn circuit_verify(
    circuit_proof: CircuitProof<Blake2sMerkleHasher>,
    preprocessed_circuit: &PreprocessedCircuit,
    preprocessed_root: [u32; 8],
) {
    let circuit_config = CircuitConfig {
        config: circuit_proof.pcs_config,
        n_outputs: preprocessed_circuit.n_outputs,
        preprocessed_column_log_sizes: preprocessed_circuit.preprocessed_trace.log_sizes(),
        preprocessed_root: preprocessed_root.into(),
    };
    let (proof, public_data) = prepare_circuit_proof_for_circuit_verifier(circuit_proof);
    verify_circuit(circuit_config, proof, public_data).unwrap();
}

#[test]
fn test_prove_and_circuit_verify_triple_xor_context() {
    let mut triple_xor_context = build_triple_xor_context().finalize(false);
    triple_xor_context.validate_circuit();

    let preprocessed_circuit = PreprocessedCircuit::preprocess_circuit(&mut triple_xor_context);
    let circuit_proof = prove_circuit_assignment(
        triple_xor_context.values(),
        &preprocessed_circuit,
        &BaseColumnPool::<SimdBackend>::new(),
        default_circuit_pcs_config(preprocessed_circuit.trace_log_size),
    )
    .unwrap();
    let preprocessed_root = preprocessed_root_from_proof(&circuit_proof);
    expect![
        "[559383118, 1255857488, 1344354401, 2360263672, 3046958987, 2092103241, 1295830770, \
         660589166]"
    ]
    .assert_eq(&format!("{preprocessed_root:?}"));
    circuit_verify(circuit_proof, &preprocessed_circuit, preprocessed_root);
}

/// Extract the preprocessed-trace Merkle root (`commitments[0]`) from a `CircuitProof` as
/// `[u32; 8]`, matching the layout `ReducedHashValue<QM31>` consumes via `From<[u32; 8]>`.
fn preprocessed_root_from_proof(circuit_proof: &CircuitProof<Blake2sMerkleHasher>) -> [u32; 8] {
    let hash: Blake2sHash = circuit_proof.stark_proof.proof.commitments[0];
    le_u32s_from_bytes(hash.0)
}

#[test]
fn test_prove_and_circuit_verify_fibonacci_context() {
    let mut fibonacci_context = build_fibonacci_context().finalize(false);
    fibonacci_context.validate_circuit();

    let preprocessed_circuit = PreprocessedCircuit::preprocess_circuit(&mut fibonacci_context);
    let circuit_proof = prove_circuit_assignment(
        fibonacci_context.values(),
        &preprocessed_circuit,
        &BaseColumnPool::<SimdBackend>::new(),
        default_circuit_pcs_config(preprocessed_circuit.trace_log_size),
    )
    .unwrap();
    let preprocessed_root = preprocessed_root_from_proof(&circuit_proof);
    expect![
        "[834735002, 594172773, 1583316646, 3249196940, 741016670, 2295728685, 4109491583, \
         2430221502]"
    ]
    .assert_eq(&format!("{preprocessed_root:?}"));
    circuit_verify(circuit_proof, &preprocessed_circuit, preprocessed_root);
}

#[test]
fn test_prove_and_circuit_verify_m31_to_u32_context() {
    let mut m31_to_u32_context = build_m31_to_u32_context().finalize(false);
    m31_to_u32_context.validate_circuit();

    let preprocessed_circuit = PreprocessedCircuit::preprocess_circuit(&mut m31_to_u32_context);
    let circuit_proof = prove_circuit_assignment(
        m31_to_u32_context.values(),
        &preprocessed_circuit,
        &BaseColumnPool::<SimdBackend>::new(),
        default_circuit_pcs_config(preprocessed_circuit.trace_log_size),
    )
    .unwrap();
    let preprocessed_root = preprocessed_root_from_proof(&circuit_proof);
    expect![
        "[3771636404, 3055692813, 1894577333, 698197554, 2504506842, 900992605, 91068715, \
         318976758]"
    ]
    .assert_eq(&format!("{preprocessed_root:?}"));
    circuit_verify(circuit_proof, &preprocessed_circuit, preprocessed_root);
}

#[test]
fn test_prove_and_circuit_verify_blake_g_gate_context() {
    let mut blake_g_gate_context = build_blake_g_gate_context().finalize(false);
    blake_g_gate_context.validate_circuit();

    let preprocessed_circuit = PreprocessedCircuit::preprocess_circuit(&mut blake_g_gate_context);
    let circuit_proof = prove_circuit_assignment(
        blake_g_gate_context.values(),
        &preprocessed_circuit,
        &BaseColumnPool::<SimdBackend>::new(),
        default_circuit_pcs_config(preprocessed_circuit.trace_log_size),
    )
    .unwrap();
    let preprocessed_root = preprocessed_root_from_proof(&circuit_proof);
    expect![
        "[3717424067, 4197539191, 3778294694, 2399208116, 4267247572, 1361721549, 951663472, \
         1298806664]"
    ]
    .assert_eq(&format!("{preprocessed_root:?}"));
    circuit_verify(circuit_proof, &preprocessed_circuit, preprocessed_root);
}

#[test]
fn test_pad_context() {
    let mut context = build_fibonacci_context().finalize(false);
    pad_context(&mut context);

    let circuit = context.circuit();
    assert!(circuit.permutation.is_empty());
    let qm31_ops = circuit.n_qm31_ops_rows();
    assert!(qm31_ops.is_power_of_two());
    context.validate_circuit();
}

/// Bits of the grind before the batching coefficient in the tests below.
const BATCHING_POW_BITS: u32 = 10;

fn fibonacci_proof(
    batching_pow_bits: Option<u32>,
) -> (CircuitProof<Blake2sMerkleHasher>, PreprocessedCircuit) {
    let mut fibonacci_context = build_fibonacci_context().finalize(false);
    fibonacci_context.validate_circuit();
    let preprocessed_circuit = PreprocessedCircuit::preprocess_circuit(&mut fibonacci_context);
    let values = fibonacci_context.values();
    let pool = BaseColumnPool::<SimdBackend>::new();
    let pcs_config = default_circuit_pcs_config(preprocessed_circuit.trace_log_size);
    let proof = match batching_pow_bits {
        Some(bits) => prove_circuit_assignment_with_batching_pow(
            values,
            &preprocessed_circuit,
            &pool,
            pcs_config,
            bits,
        ),
        None => prove_circuit_assignment(values, &preprocessed_circuit, &pool, pcs_config),
    }
    .unwrap();
    (proof, preprocessed_circuit)
}

/// The circuit verifier (with values, the native check) over a proof with the grind.
fn circuit_verify_with_batching_pow(
    circuit_proof: CircuitProof<Blake2sMerkleHasher>,
    preprocessed_circuit: &PreprocessedCircuit,
    batching_pow_bits: Option<u32>,
    nonce: Option<Option<u64>>,
) -> Result<(), String> {
    let preprocessed_root = preprocessed_root_from_proof(&circuit_proof);
    let circuit_config = CircuitConfig {
        config: circuit_proof.pcs_config,
        n_outputs: preprocessed_circuit.n_outputs,
        preprocessed_column_log_sizes: preprocessed_circuit.preprocessed_trace.log_sizes(),
        preprocessed_root: preprocessed_root.into(),
    };
    let (mut proof, public_data) = prepare_circuit_proof_for_circuit_verifier(circuit_proof);
    if let Some(nonce) = nonce {
        proof.batching_pow_nonce = nonce.map(nonce_value);
    }
    verify_circuit_with_batching_pow(circuit_config, batching_pow_bits, proof, public_data)
        .map(|_| ())
}

/// Another nonce than the prover's: it passes the check only with probability about
/// `2^-BATCHING_POW_BITS`, and the fixture below is deterministic.
fn other_nonce(proof: &CircuitProof<Blake2sMerkleHasher>) -> u64 {
    proof.batching_pow_nonce.expect("a nonce") + 1
}

#[test]
fn test_prove_and_verify_with_batching_pow() {
    let (proof, preprocessed) = fibonacci_proof(Some(BATCHING_POW_BITS));
    assert!(proof.batching_pow_nonce.is_some());
    stwo_verify_with_batching_pow::<Blake2sM31MerkleChannel>(
        proof,
        &preprocessed,
        Some(BATCHING_POW_BITS),
    )
    .unwrap();
    let (proof, preprocessed) = fibonacci_proof(Some(BATCHING_POW_BITS));
    circuit_verify_with_batching_pow(proof, &preprocessed, Some(BATCHING_POW_BITS), None).unwrap();
    // The protocol without the grind is unchanged.
    let (proof, preprocessed) = fibonacci_proof(None);
    assert!(proof.batching_pow_nonce.is_none());
    stwo_verify_with_batching_pow::<Blake2sM31MerkleChannel>(proof, &preprocessed, None).unwrap();
    let (proof, preprocessed) = fibonacci_proof(None);
    circuit_verify_with_batching_pow(proof, &preprocessed, None, None).unwrap();
}

#[test]
fn test_wrong_batching_nonce_is_refused() {
    let (mut proof, preprocessed) = fibonacci_proof(Some(BATCHING_POW_BITS));
    let bad = other_nonce(&proof);
    proof.batching_pow_nonce = Some(bad);
    let verdict = stwo_verify_with_batching_pow::<Blake2sM31MerkleChannel>(
        proof,
        &preprocessed,
        Some(BATCHING_POW_BITS),
    );
    assert_eq!(verdict, Err("the grind before the batching coefficient fails".into()));
    let (proof, preprocessed) = fibonacci_proof(Some(BATCHING_POW_BITS));
    assert!(
        circuit_verify_with_batching_pow(
            proof,
            &preprocessed,
            Some(BATCHING_POW_BITS),
            Some(Some(bad)),
        )
        .is_err()
    );
    // A verifier demanding more bits than the prover ground refuses.
    let (proof, preprocessed) = fibonacci_proof(Some(BATCHING_POW_BITS));
    assert!(
        stwo_verify_with_batching_pow::<Blake2sM31MerkleChannel>(proof, &preprocessed, Some(20))
            .is_err()
    );
}

#[test]
fn test_missing_batching_grind_is_refused() {
    // A proof made without the grind, given a nonce: the verifier mixes a nonce the prover never
    // mixed, so the check fails or every later draw differs.
    let (mut proof, preprocessed) = fibonacci_proof(None);
    proof.batching_pow_nonce = Some(0);
    assert!(
        stwo_verify_with_batching_pow::<Blake2sM31MerkleChannel>(
            proof,
            &preprocessed,
            Some(BATCHING_POW_BITS),
        )
        .is_err()
    );
    let (proof, preprocessed) = fibonacci_proof(None);
    assert!(
        circuit_verify_with_batching_pow(
            proof,
            &preprocessed,
            Some(BATCHING_POW_BITS),
            Some(Some(0)),
        )
        .is_err()
    );
    // A proof with the grind, its nonce dropped, under a verifier without the grind.
    let (proof, preprocessed) = fibonacci_proof(Some(BATCHING_POW_BITS));
    assert!(circuit_verify_with_batching_pow(proof, &preprocessed, None, Some(None)).is_err());
    // Without its nonce the proof does not have the configured shape.
    let (proof, preprocessed) = fibonacci_proof(Some(BATCHING_POW_BITS));
    let missing = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        circuit_verify_with_batching_pow(proof, &preprocessed, Some(BATCHING_POW_BITS), Some(None))
    }));
    assert!(missing.is_err());
}

/// Bits of the grinds before the OODS point and the folding coefficients in the tests below.
const GRINDS: GrindBits =
    GrindBits { oods: Some(5), batching: Some(BATCHING_POW_BITS), fold: Some(7) };

fn inner_pows(bits: GrindBits) -> InnerPowBits {
    InnerPowBits { oods: bits.oods, batching: bits.batching, fold: bits.fold }
}

fn fibonacci_proof_with_grinds(
    bits: GrindBits,
) -> (CircuitProof<Blake2sMerkleHasher>, PreprocessedCircuit) {
    let mut fibonacci_context = build_fibonacci_context().finalize(false);
    fibonacci_context.validate_circuit();
    let preprocessed_circuit = PreprocessedCircuit::preprocess_circuit(&mut fibonacci_context);
    let proof = prove_circuit_assignment_with_grinds(
        fibonacci_context.values(),
        &preprocessed_circuit,
        &BaseColumnPool::<SimdBackend>::new(),
        default_circuit_pcs_config(preprocessed_circuit.trace_log_size),
        bits,
    )
    .unwrap();
    (proof, preprocessed_circuit)
}

/// The circuit verifier (with values) demanding `bits` over a proof.
fn circuit_verify_with_grinds(
    circuit_proof: CircuitProof<Blake2sMerkleHasher>,
    preprocessed_circuit: &PreprocessedCircuit,
    bits: GrindBits,
) -> Result<(), String> {
    let preprocessed_root = preprocessed_root_from_proof(&circuit_proof);
    let circuit_config = CircuitConfig {
        config: circuit_proof.pcs_config,
        n_outputs: preprocessed_circuit.n_outputs,
        preprocessed_column_log_sizes: preprocessed_circuit.preprocessed_trace.log_sizes(),
        preprocessed_root: preprocessed_root.into(),
    };
    let (proof, public_data) = prepare_circuit_proof_for_circuit_verifier(circuit_proof);
    verify_circuit_with_inner_pows(circuit_config, inner_pows(bits), proof, public_data).map(|_| ())
}

#[test]
fn test_prove_and_verify_with_every_grind() {
    let (proof, preprocessed) = fibonacci_proof_with_grinds(GRINDS);
    assert!(proof.oods_pow_nonce.is_some() && proof.batching_pow_nonce.is_some());
    assert!(!proof.fold_pow_nonces.is_empty());
    stwo_verify_with_grinds::<Blake2sM31MerkleChannel>(proof, &preprocessed, GRINDS).unwrap();
    let (proof, preprocessed) = fibonacci_proof_with_grinds(GRINDS);
    circuit_verify_with_grinds(proof, &preprocessed, GRINDS).unwrap();
    // Each grind alone.
    for bits in [
        GrindBits { oods: GRINDS.oods, ..GrindBits::default() },
        GrindBits { fold: GRINDS.fold, ..GrindBits::default() },
    ] {
        let (proof, preprocessed) = fibonacci_proof_with_grinds(bits);
        stwo_verify_with_grinds::<Blake2sM31MerkleChannel>(proof, &preprocessed, bits).unwrap();
        let (proof, preprocessed) = fibonacci_proof_with_grinds(bits);
        circuit_verify_with_grinds(proof, &preprocessed, bits).unwrap();
    }
}

/// A proof made under `made`, changed by `forge`, is refused by both verifiers demanding
/// `demanded` (the prover is deterministic, so each verifier gets its own copy).
fn refused(
    made: GrindBits,
    demanded: GrindBits,
    forge: impl Fn(&mut CircuitProof<Blake2sMerkleHasher>),
) {
    let (mut proof, preprocessed) = fibonacci_proof_with_grinds(made);
    forge(&mut proof);
    assert!(
        stwo_verify_with_grinds::<Blake2sM31MerkleChannel>(proof, &preprocessed, demanded).is_err()
    );
    let (mut proof, preprocessed) = fibonacci_proof_with_grinds(made);
    forge(&mut proof);
    // The circuit refuses by an unsatisfied gate, or by the proof's shape (a panic of
    // `validate_structure`) where a nonce is missing or left over.
    let verdict = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        circuit_verify_with_grinds(proof, &preprocessed, demanded)
    }));
    assert!(!matches!(verdict, Ok(Ok(()))));
}

#[test]
fn test_wrong_oods_and_fold_nonces_are_refused() {
    let layers = fibonacci_proof_with_grinds(GRINDS).0.fold_pow_nonces.len();
    // A changed nonce at each new point: it passes the check with probability `2^-bits`, and the
    // fixture is deterministic.
    refused(GRINDS, GRINDS, |proof| *proof.oods_pow_nonce.as_mut().unwrap() += 1);
    for layer in 0..layers {
        refused(GRINDS, GRINDS, |proof| proof.fold_pow_nonces[layer] += 1);
    }
    // A missing nonce, and a fold nonce short.
    refused(GRINDS, GRINDS, |proof| proof.oods_pow_nonce = None);
    refused(GRINDS, GRINDS, |proof| {
        proof.fold_pow_nonces.pop();
    });
    // A verifier demanding more bits than were ground, at each point.
    refused(GRINDS, GrindBits { oods: Some(20), ..GRINDS }, |_| {});
    refused(GRINDS, GrindBits { fold: Some(20), ..GRINDS }, |_| {});
    // A verifier without the grinds refuses a proof made with them (its transcript has no
    // nonce), and a verifier with them a proof made without, bare or given nonces.
    let batching = GrindBits::batching(BATCHING_POW_BITS);
    refused(GRINDS, batching, |_| {});
    refused(batching, GRINDS, |_| {});
    refused(batching, GRINDS, |proof| {
        proof.oods_pow_nonce = Some(0);
        proof.fold_pow_nonces = vec![0; layers];
    });
}
