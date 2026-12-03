use std::mem::MaybeUninit;
use std::sync::Arc;

use circuit_common::Qm31OpsTraceGenerator;
use circuit_common::preprocessed::PreProcessedTrace;
use circuit_verifier::circuit_claim::{
    CircuitClaim, CircuitInteractionClaim, CircuitInteractionElements,
};
use circuit_verifier::circuit_components::{N_COMPONENTS, PerComponent};
use circuit_verifier::relations::CommonLookupElements;
use circuits::context::U_VAR_IDX;
use itertools::Itertools;
use rayon::scope;
use stwo::core::channel::MerkleChannel;
use stwo::core::fields::m31::BaseField;
use stwo::core::fields::qm31::{QM31, SecureField};
use stwo::prover::TreeBuilder;
use stwo::prover::backend::simd::SimdBackend;
use stwo::prover::backend::{BackendForChannel, Col};
use stwo::prover::poly::BitReversedOrder;
use stwo::prover::poly::circle::{CircleCoefficients, CircleEvaluation};
use stwo::prover::poly::twiddles::TwiddleTree;
use stwo_constraint_framework::preprocessed_columns::PreProcessedColumnId;
use stwo_constraint_framework::{FrameworkComponent, FrameworkEval};

use crate::backend::{CircuitBackend, XorMultiplicities};
use crate::circuit_air::circuit_components::{ComponentVisitor, visit_components};
use crate::witness::components::{
    blake_g_gate, eq, m_31_to_u_32, qm31_ops, range_check_16, triple_xor, verify_bitwise_xor_4,
    verify_bitwise_xor_7, verify_bitwise_xor_8, verify_bitwise_xor_9, verify_bitwise_xor_12,
};

pub struct TraceGenerator {
    pub qm31_ops_trace_generator: Qm31OpsTraceGenerator,
}

/// Every component's base trace, interpolated into `tree_builder`. The backend makes `eq`'s,
/// `qm31_ops`'s and `blake_g_gate`'s when [`CircuitBackend::WITNESS`], from the context values
/// and `preprocessed_evaluations` (the preprocessed trace's evaluations on the backend, in the
/// order of its ids; otherwise not read), and the host the rest.
#[allow(clippy::too_many_arguments)]
pub fn write_trace<MC: MerkleChannel, B: CircuitBackend + BackendForChannel<MC>>(
    context_values: &[QM31],
    preprocessed_trace: Arc<PreProcessedTrace>,
    preprocessed_evaluations: &[CircleEvaluation<B, BaseField, BitReversedOrder>],
    n_outputs: usize,
    tree_builder: &mut TreeBuilder<'_, '_, B, MC>,
    trace_generator: &TraceGenerator,
    twiddles: &TwiddleTree<B>,
) -> (CircuitClaim, PerComponent<u32>, CircuitInteractionClaimGenerator, TraceEvaluations<B>) {
    const { assert!(!B::WITNESS || B::INTERACTION_TRACE, "a backend witness has no lookup data") };
    let preprocessed_trace_ref = preprocessed_trace.as_ref();

    // Parent scope: eq/qm31_ops traces run as spawns alongside everything else (on the host).
    let mut eq_result = None;
    let mut qm31_ops_result = None;
    let mut backend_result: Option<BackendWitness<B>> = None;
    let mut verify_bitwise_xor_8_state = MaybeUninit::uninit();
    let mut verify_bitwise_xor_12_state = MaybeUninit::uninit();
    let mut verify_bitwise_xor_4_state = MaybeUninit::uninit();
    let mut verify_bitwise_xor_7_state = MaybeUninit::uninit();
    let mut verify_bitwise_xor_9_state = MaybeUninit::uninit();
    let mut range_check_16_state = MaybeUninit::uninit();
    let mut verify_bitwise_xor_8_result = MaybeUninit::uninit();
    let mut verify_bitwise_xor_12_result = MaybeUninit::uninit();
    let mut verify_bitwise_xor_4_result = MaybeUninit::uninit();
    let mut verify_bitwise_xor_7_result = MaybeUninit::uninit();
    let mut verify_bitwise_xor_9_result = MaybeUninit::uninit();
    let mut range_check_16_result = MaybeUninit::uninit();
    let mut triple_xor_trace_data = MaybeUninit::uninit();
    let mut triple_xor_claim_icg = MaybeUninit::uninit();
    let mut triple_xor_polys_result = MaybeUninit::uninit();
    let mut blake_g_gate_trace_data = None;
    let mut blake_g_gate_claim_icg = None;
    let mut blake_g_gate_polys_result = None;
    let mut m_31_to_u_32_trace_data = MaybeUninit::uninit();
    let mut m_31_to_u_32_claim_icg = MaybeUninit::uninit();
    let mut m_31_to_u_32_polys_result = MaybeUninit::uninit();
    scope(|s| {
        // Eq and qm31_ops traces run for the full duration of the parent scope.
        if !B::WITNESS {
            s.spawn(|_| {
                let (trace, log_size, lookup_data) = tracing::info_span!("Witness qm31_ops")
                    .in_scope(|| {
                        qm31_ops::write_trace(
                            context_values,
                            preprocessed_trace_ref,
                            &trace_generator.qm31_ops_trace_generator,
                        )
                    });
                let polys = interpolated::<B>(trace.to_evals(), None, twiddles);
                qm31_ops_result = Some((polys, log_size, Some(lookup_data)));
            });
            s.spawn(|_| {
                let (trace, log_size, lookup_data) =
                    eq::write_trace(context_values, preprocessed_trace_ref);
                let polys = interpolated::<B>(trace.to_evals(), None, twiddles);
                eq_result = Some((polys, log_size, Some(lookup_data)));
            });
        }

        // Initialize claim generators in a subscope.
        scope(|s| {
            s.spawn(|_| {
                verify_bitwise_xor_8_state
                    .write(verify_bitwise_xor_8::ClaimGenerator::new(preprocessed_trace.clone()));
            });
            s.spawn(|_| {
                verify_bitwise_xor_12_state
                    .write(verify_bitwise_xor_12::ClaimGenerator::new(preprocessed_trace.clone()));
            });
            s.spawn(|_| {
                verify_bitwise_xor_4_state
                    .write(verify_bitwise_xor_4::ClaimGenerator::new(preprocessed_trace.clone()));
            });
            s.spawn(|_| {
                verify_bitwise_xor_7_state
                    .write(verify_bitwise_xor_7::ClaimGenerator::new(preprocessed_trace.clone()));
            });
            s.spawn(|_| {
                verify_bitwise_xor_9_state
                    .write(verify_bitwise_xor_9::ClaimGenerator::new(preprocessed_trace.clone()));
            });
            s.spawn(|_| {
                range_check_16_state
                    .write(range_check_16::ClaimGenerator::new(preprocessed_trace.clone()));
            });
        });

        // SAFETY: Claim generators were initialized by the subscope above.
        // Move xor/range-check states out of MaybeUninit into owned locals so we can
        // borrow them for blake_gate/blake_g/triple_xor_32, then move them into spawns.
        let verify_bitwise_xor_8_state = unsafe { verify_bitwise_xor_8_state.assume_init() };
        let verify_bitwise_xor_12_state = unsafe { verify_bitwise_xor_12_state.assume_init() };
        let verify_bitwise_xor_4_state = unsafe { verify_bitwise_xor_4_state.assume_init() };
        let verify_bitwise_xor_7_state = unsafe { verify_bitwise_xor_7_state.assume_init() };
        let verify_bitwise_xor_9_state = unsafe { verify_bitwise_xor_9_state.assume_init() };
        let range_check_16_state = unsafe { range_check_16_state.assume_init() };

        // triple_xor gate, m31_to_u32, and blake_g_gate mutate
        // xor/range-check states through shared refs, so they must complete before those
        // states are consumed.
        scope(|s| {
            s.spawn(|_| {
                let (trace, claim, icg) =
                    tracing::info_span!("Witness triple_xor").in_scope(|| {
                        triple_xor::write_trace(
                            context_values,
                            preprocessed_trace_ref,
                            &verify_bitwise_xor_8_state,
                        )
                    });
                triple_xor_trace_data.write(trace);
                triple_xor_claim_icg.write((claim, icg));
            });
            s.spawn(|_| {
                let (trace, claim, icg) =
                    tracing::info_span!("Witness m_31_to_u_32").in_scope(|| {
                        m_31_to_u_32::write_trace(
                            context_values,
                            preprocessed_trace_ref,
                            &range_check_16_state,
                        )
                    });
                m_31_to_u_32_trace_data.write(trace);
                m_31_to_u_32_claim_icg.write((claim, icg));
            });
            if B::WITNESS {
                // eq, qm31_ops and blake_g_gate on the backend; blake_g_gate's multiplicities
                // in the xor tables are added to the tables' traces below.
                s.spawn(|_| {
                    backend_result = Some(backend_witness::<B>(
                        context_values,
                        &preprocessed_trace_ref.ids(),
                        preprocessed_evaluations,
                        trace_generator.qm31_ops_trace_generator.first_permutation_row,
                        twiddles,
                    ));
                });
            } else {
                s.spawn(|_| {
                    let (trace, claim, icg) =
                        tracing::info_span!("Witness blake_g_gate").in_scope(|| {
                            blake_g_gate::write_trace(
                                context_values,
                                preprocessed_trace_ref,
                                &verify_bitwise_xor_8_state,
                                &verify_bitwise_xor_12_state,
                                &verify_bitwise_xor_4_state,
                                &verify_bitwise_xor_9_state,
                                &verify_bitwise_xor_7_state,
                            )
                        });
                    blake_g_gate_trace_data = Some(trace);
                    blake_g_gate_claim_icg = Some((claim.log_size, Some(icg)));
                });
            }
        });
        let (xor_8_counts, xor_12_counts, xor_4_counts, xor_7_counts, xor_9_counts) =
            match backend_result.as_mut().and_then(|w| w.xor.take()) {
                Some(XorMultiplicities { xor_8, xor_12, xor_4, xor_7, xor_9 }) => {
                    (Some(xor_8), Some(xor_12), Some(xor_4), Some(xor_7), Some(xor_9))
                }
                None => (None, None, None, None, None),
            };

        // SAFETY: The subscope above guarantees triple_xor, m_31_to_u_32, and blake_g_gate have
        // finished mutating xor/range-check states. Interpolations and xor/range-check
        // write_trace calls can now run in parallel.
        s.spawn(|_| {
            let trace = unsafe { triple_xor_trace_data.assume_init() };
            triple_xor_polys_result.write(interpolated::<B>(trace.to_evals(), None, twiddles));
        });
        s.spawn(|_| {
            let trace = unsafe { m_31_to_u_32_trace_data.assume_init() };
            m_31_to_u_32_polys_result.write(interpolated::<B>(trace.to_evals(), None, twiddles));
        });
        if let Some(trace) = blake_g_gate_trace_data.take() {
            s.spawn(|_| {
                blake_g_gate_polys_result =
                    Some(interpolated::<B>(trace.to_evals(), None, twiddles));
            });
        }
        s.spawn(|_| {
            let (trace, _claim, interaction_claim_gen) = verify_bitwise_xor_8_state.write_trace();
            let polys = interpolated::<B>(trace.to_evals(), xor_8_counts, twiddles);
            verify_bitwise_xor_8_result.write((polys, interaction_claim_gen));
        });
        s.spawn(|_| {
            let (trace, _claim, interaction_claim_gen) = verify_bitwise_xor_12_state.write_trace();
            // verify_bitwise_xor_12 returns Vec<CircleEvaluation> directly, not ComponentTrace.
            let polys = interpolated::<B>(trace, xor_12_counts, twiddles);
            verify_bitwise_xor_12_result.write((polys, interaction_claim_gen));
        });
        s.spawn(|_| {
            let (trace, _claim, interaction_claim_gen) = verify_bitwise_xor_4_state.write_trace();
            let polys = interpolated::<B>(trace.to_evals(), xor_4_counts, twiddles);
            verify_bitwise_xor_4_result.write((polys, interaction_claim_gen));
        });
        s.spawn(|_| {
            let (trace, _claim, interaction_claim_gen) = verify_bitwise_xor_7_state.write_trace();
            let polys = interpolated::<B>(trace.to_evals(), xor_7_counts, twiddles);
            verify_bitwise_xor_7_result.write((polys, interaction_claim_gen));
        });
        s.spawn(|_| {
            let (trace, _claim, interaction_claim_gen) = verify_bitwise_xor_9_state.write_trace();
            let polys = interpolated::<B>(trace.to_evals(), xor_9_counts, twiddles);
            verify_bitwise_xor_9_result.write((polys, interaction_claim_gen));
        });
        s.spawn(|_| {
            let (trace, _claim, interaction_claim_gen) = range_check_16_state.write_trace();
            let polys = interpolated::<B>(trace.to_evals(), None, twiddles);
            range_check_16_result.write((polys, interaction_claim_gen));
        });
    });

    // eq's, qm31_ops's and blake_g_gate's from the backend or the host.
    let (
        (eq_polys, eq_log_size, eq_lookup_data),
        (qm31_ops_polys, qm31_ops_log_size, qm31_ops_lookup_data),
        blake_g_gate_polys,
        (blake_g_gate_log_size, blake_g_gate_interaction_claim_gen),
    ) = match backend_result {
        Some(BackendWitness { eq, qm31_ops, blake_g_gate, xor: _ }) => (
            (eq.1, eq.0, None),
            (qm31_ops.1, qm31_ops.0, None),
            blake_g_gate.1,
            (blake_g_gate.0, None),
        ),
        None => (
            eq_result.expect("the host's eq trace"),
            qm31_ops_result.expect("the host's qm31_ops trace"),
            blake_g_gate_polys_result.expect("the host's blake_g_gate trace"),
            blake_g_gate_claim_icg.expect("the host's blake_g_gate claim"),
        ),
    };
    // SAFETY: All MaybeUninit values were initialized by the scope above.
    let (
        triple_xor_polys,
        (triple_xor_claim, triple_xor_interaction_claim_gen),
        m_31_to_u_32_polys,
        (m_31_to_u_32_claim, m_31_to_u_32_interaction_claim_gen),
        (verify_bitwise_xor_8_polys, verify_bitwise_xor_8_interaction_claim_gen),
        (verify_bitwise_xor_12_polys, verify_bitwise_xor_12_interaction_claim_gen),
        (verify_bitwise_xor_4_polys, verify_bitwise_xor_4_interaction_claim_gen),
        (verify_bitwise_xor_7_polys, verify_bitwise_xor_7_interaction_claim_gen),
        (verify_bitwise_xor_9_polys, verify_bitwise_xor_9_interaction_claim_gen),
        (range_check_16_polys, range_check_16_interaction_claim_gen),
    ) = unsafe {
        (
            triple_xor_polys_result.assume_init(),
            triple_xor_claim_icg.assume_init(),
            m_31_to_u_32_polys_result.assume_init(),
            m_31_to_u_32_claim_icg.assume_init(),
            verify_bitwise_xor_8_result.assume_init(),
            verify_bitwise_xor_12_result.assume_init(),
            verify_bitwise_xor_4_result.assume_init(),
            verify_bitwise_xor_7_result.assume_init(),
            verify_bitwise_xor_9_result.assume_init(),
            range_check_16_result.assume_init(),
        )
    };

    let log_sizes = PerComponent {
        eq: eq_log_size,
        qm31_ops: qm31_ops_log_size,
        triple_xor: triple_xor_claim.log_size,
        m_31_to_u_32: m_31_to_u_32_claim.log_size,
        blake_g_gate: blake_g_gate_log_size,
        verify_bitwise_xor_8: crate::circuit_air::components::verify_bitwise_xor_8::LOG_SIZE,
        verify_bitwise_xor_12: crate::circuit_air::components::verify_bitwise_xor_12::LOG_SIZE,
        verify_bitwise_xor_4: crate::circuit_air::components::verify_bitwise_xor_4::LOG_SIZE,
        verify_bitwise_xor_7: crate::circuit_air::components::verify_bitwise_xor_7::LOG_SIZE,
        verify_bitwise_xor_9: crate::circuit_air::components::verify_bitwise_xor_9::LOG_SIZE,
        range_check_16: crate::circuit_air::components::range_check_16::LOG_SIZE,
    };

    let component_trace_polys = [
        eq_polys,
        qm31_ops_polys,
        triple_xor_polys,
        m_31_to_u_32_polys,
        blake_g_gate_polys,
        verify_bitwise_xor_8_polys,
        verify_bitwise_xor_12_polys,
        verify_bitwise_xor_4_polys,
        verify_bitwise_xor_7_polys,
        verify_bitwise_xor_9_polys,
        range_check_16_polys,
    ];
    let mut evaluations = Vec::with_capacity(component_trace_polys.len());
    for (polys, kept) in component_trace_polys {
        tree_builder.extend_polys(polys);
        evaluations.push(kept);
    }

    let output_values = ((U_VAR_IDX + 1)..(U_VAR_IDX + 1 + n_outputs))
        .map(|addr| context_values[addr])
        .collect_vec();

    (
        CircuitClaim { output_values },
        log_sizes,
        CircuitInteractionClaimGenerator {
            eq_lookup_data,
            qm31_ops_lookup_data,
            triple_xor: triple_xor_interaction_claim_gen,
            m_31_to_u_32: m_31_to_u_32_interaction_claim_gen,
            blake_g_gate: blake_g_gate_interaction_claim_gen,
            verify_bitwise_xor_8: verify_bitwise_xor_8_interaction_claim_gen,
            verify_bitwise_xor_12: verify_bitwise_xor_12_interaction_claim_gen,
            verify_bitwise_xor_4: verify_bitwise_xor_4_interaction_claim_gen,
            verify_bitwise_xor_7: verify_bitwise_xor_7_interaction_claim_gen,
            verify_bitwise_xor_9: verify_bitwise_xor_9_interaction_claim_gen,
            range_check_16: range_check_16_interaction_claim_gen,
        },
        evaluations,
    )
}

/// Every component's base trace evaluations in `ComponentList` order, kept from the trace's
/// commitment when the backend makes the interaction traces
/// ([`CircuitBackend::INTERACTION_TRACE`]), otherwise empty.
pub type TraceEvaluations<B> = Vec<Evaluations<B>>;

/// A component's columns as evaluations of the backend.
pub type Evaluations<B> = Vec<CircleEvaluation<B, BaseField, BitReversedOrder>>;

/// A component's base trace, interpolated, and its evaluations kept when the backend makes the
/// interaction traces.
type Polys<B> = (Vec<CircleCoefficients<B>>, Evaluations<B>);

/// A component's base trace evaluations as the backend's, `counts` added to its columns
/// ([`CircuitBackend::add_multiplicities`]: `blake_g_gate`'s multiplicities in an xor table
/// made by the backend), interpolated.
fn interpolated<B: CircuitBackend>(
    evaluations: Vec<CircleEvaluation<SimdBackend, BaseField, BitReversedOrder>>,
    counts: Option<Vec<Col<B, BaseField>>>,
    twiddles: &TwiddleTree<B>,
) -> Polys<B> {
    let _span = tracing::info_span!("Upload and interpolate").entered();
    let mut evaluations = B::evaluations(evaluations);
    if let Some(counts) = counts {
        B::add_multiplicities(&mut evaluations, counts);
    }
    interpolated_on(evaluations, twiddles)
}

/// The backend's evaluations interpolated, and kept when the backend makes the interaction
/// traces.
fn interpolated_on<B: CircuitBackend>(
    evaluations: Evaluations<B>,
    twiddles: &TwiddleTree<B>,
) -> Polys<B> {
    let kept = if B::INTERACTION_TRACE { evaluations.clone() } else { Vec::new() };
    (B::interpolate_columns(evaluations, twiddles), kept)
}

/// The base traces the backend makes ([`CircuitBackend::WITNESS`]), each with its log size,
/// and `blake_g_gate`'s multiplicities in the xor tables (taken by the tables' traces).
struct BackendWitness<B: CircuitBackend> {
    eq: (u32, Polys<B>),
    qm31_ops: (u32, Polys<B>),
    blake_g_gate: (u32, Polys<B>),
    xor: Option<XorMultiplicities<B>>,
}

/// `eq`'s, `qm31_ops`'s and `blake_g_gate`'s base traces made by the backend from the context
/// values and the preprocessed trace's evaluations (`ids` in their order), interpolated.
fn backend_witness<B: CircuitBackend>(
    context_values: &[QM31],
    ids: &[PreProcessedColumnId],
    preprocessed_evaluations: &[CircleEvaluation<B, BaseField, BitReversedOrder>],
    first_permutation_row: usize,
    twiddles: &TwiddleTree<B>,
) -> BackendWitness<B> {
    assert_eq!(ids.len(), preprocessed_evaluations.len(), "an evaluation per preprocessed column");
    let column = |id: &str| {
        let index = ids
            .iter()
            .position(|c| c.id == id)
            .unwrap_or_else(|| panic!("Missing preprocessed column {id}"));
        &preprocessed_evaluations[index]
    };
    let context =
        tracing::info_span!("Upload context values").in_scope(|| B::context(context_values));
    let eq = tracing::info_span!("Witness eq")
        .in_scope(|| B::eq_trace(&context, column("eq_in0_address")));
    let qm31_ops = tracing::info_span!("Witness qm31_ops").in_scope(|| {
        B::qm31_ops_trace(
            &context,
            ["qm31_ops_in0_address", "qm31_ops_in1_address", "qm31_ops_out_address"].map(column),
            first_permutation_row,
        )
    });
    let (blake_g_gate, xor) = tracing::info_span!("Witness blake_g_gate").in_scope(|| {
        B::blake_g_gate_trace(
            &context,
            [
                "blake_g_gate_input_addr_a",
                "blake_g_gate_input_addr_b",
                "blake_g_gate_input_addr_c",
                "blake_g_gate_input_addr_d",
                "blake_g_gate_input_addr_f0",
                "blake_g_gate_input_addr_f1",
                "blake_g_gate_output_addr_a",
                "blake_g_gate_output_addr_b",
                "blake_g_gate_output_addr_c",
                "blake_g_gate_output_addr_d",
            ]
            .map(column),
        )
    });
    drop(context);
    let _span = tracing::info_span!("Interpolate").entered();
    let with_log_size = |evaluations: Evaluations<B>| {
        (evaluations[0].domain.log_size(), interpolated_on(evaluations, twiddles))
    };
    BackendWitness {
        eq: with_log_size(eq),
        qm31_ops: with_log_size(qm31_ops),
        blake_g_gate: with_log_size(blake_g_gate),
        xor: Some(xor),
    }
}

/// The host's lookup data of every component, for [`write_interaction_trace`]; `eq`'s,
/// `qm31_ops`'s and `blake_g_gate`'s are not made when the backend makes their traces
/// ([`CircuitBackend::WITNESS`]).
pub struct CircuitInteractionClaimGenerator {
    pub eq_lookup_data: Option<eq::LookupData>,
    pub qm31_ops_lookup_data: Option<qm31_ops::LookupData>,
    pub triple_xor: triple_xor::InteractionClaimGenerator,
    pub m_31_to_u_32: m_31_to_u_32::InteractionClaimGenerator,
    pub blake_g_gate: Option<blake_g_gate::InteractionClaimGenerator>,
    pub verify_bitwise_xor_8: verify_bitwise_xor_8::InteractionClaimGenerator,
    pub verify_bitwise_xor_12: verify_bitwise_xor_12::InteractionClaimGenerator,
    pub verify_bitwise_xor_4: verify_bitwise_xor_4::InteractionClaimGenerator,
    pub verify_bitwise_xor_7: verify_bitwise_xor_7::InteractionClaimGenerator,
    pub verify_bitwise_xor_9: verify_bitwise_xor_9::InteractionClaimGenerator,
    pub range_check_16: range_check_16::InteractionClaimGenerator,
}

pub fn write_interaction_trace<MC: MerkleChannel, B: CircuitBackend + BackendForChannel<MC>>(
    component_log_sizes: &PerComponent<u32>,
    circuit_interaction_claim_generator: CircuitInteractionClaimGenerator,
    tree_builder: &mut TreeBuilder<'_, '_, B, MC>,
    interaction_elements: &CircuitInteractionElements,
    twiddles: &TwiddleTree<B>,
) -> CircuitInteractionClaim {
    // Extract log sizes before parallel section.
    let eq_log_size = component_log_sizes.eq;
    let qm31_ops_log_size = component_log_sizes.qm31_ops;

    // Write all interaction traces in parallel, including interpolation. The slots below start
    // default-initialized; each spawned task writes into its own disjoint field. Destructuring
    // `circuit_interaction_claim_generator` below forces every task to run, so no field is left
    // at its default.
    let mut all_polys = PerComponent::default();
    let mut claimed_sums = PerComponent::default();
    scope(|s| {
        let CircuitInteractionClaimGenerator {
            eq_lookup_data,
            qm31_ops_lookup_data,
            triple_xor,
            m_31_to_u_32,
            blake_g_gate,
            verify_bitwise_xor_8,
            verify_bitwise_xor_12,
            verify_bitwise_xor_4,
            verify_bitwise_xor_7,
            verify_bitwise_xor_9,
            range_check_16,
        } = circuit_interaction_claim_generator;

        s.spawn(|_| {
            let (trace, claimed_sum) = eq::write_interaction_trace(
                eq_log_size,
                eq_lookup_data.expect("the host's eq lookup data"),
                &interaction_elements.common_lookup_elements,
            );
            all_polys.eq = B::interpolate_columns(B::evaluations(trace), twiddles);
            claimed_sums.eq = claimed_sum;
        });
        s.spawn(|_| {
            let (trace, claimed_sum) = qm31_ops::write_interaction_trace(
                qm31_ops_log_size,
                qm31_ops_lookup_data.expect("the host's qm31_ops lookup data"),
                &interaction_elements.common_lookup_elements,
            );
            all_polys.qm31_ops = B::interpolate_columns(B::evaluations(trace), twiddles);
            claimed_sums.qm31_ops = claimed_sum;
        });
        s.spawn(|_| {
            let (trace, claim) =
                triple_xor.write_interaction_trace(&interaction_elements.common_lookup_elements);
            all_polys.triple_xor = B::interpolate_columns(B::evaluations(trace), twiddles);
            claimed_sums.triple_xor = claim.claimed_sum;
        });
        s.spawn(|_| {
            let (trace, claim) =
                m_31_to_u_32.write_interaction_trace(&interaction_elements.common_lookup_elements);
            all_polys.m_31_to_u_32 = B::interpolate_columns(B::evaluations(trace), twiddles);
            claimed_sums.m_31_to_u_32 = claim.claimed_sum;
        });
        s.spawn(|_| {
            let (trace, claim) = blake_g_gate
                .expect("the host's blake_g_gate lookup data")
                .write_interaction_trace(&interaction_elements.common_lookup_elements);
            all_polys.blake_g_gate = B::interpolate_columns(B::evaluations(trace), twiddles);
            claimed_sums.blake_g_gate = claim.claimed_sum;
        });
        s.spawn(|_| {
            let (trace, claim) = verify_bitwise_xor_8
                .write_interaction_trace(&interaction_elements.common_lookup_elements);
            all_polys.verify_bitwise_xor_8 =
                B::interpolate_columns(B::evaluations(trace), twiddles);
            claimed_sums.verify_bitwise_xor_8 = claim.claimed_sum;
        });
        s.spawn(|_| {
            let (trace, claim) = verify_bitwise_xor_12
                .write_interaction_trace(&interaction_elements.common_lookup_elements);
            all_polys.verify_bitwise_xor_12 =
                B::interpolate_columns(B::evaluations(trace), twiddles);
            claimed_sums.verify_bitwise_xor_12 = claim.claimed_sum;
        });
        s.spawn(|_| {
            let (trace, claim) = verify_bitwise_xor_4
                .write_interaction_trace(&interaction_elements.common_lookup_elements);
            all_polys.verify_bitwise_xor_4 =
                B::interpolate_columns(B::evaluations(trace), twiddles);
            claimed_sums.verify_bitwise_xor_4 = claim.claimed_sum;
        });
        s.spawn(|_| {
            let (trace, claim) = verify_bitwise_xor_7
                .write_interaction_trace(&interaction_elements.common_lookup_elements);
            all_polys.verify_bitwise_xor_7 =
                B::interpolate_columns(B::evaluations(trace), twiddles);
            claimed_sums.verify_bitwise_xor_7 = claim.claimed_sum;
        });
        s.spawn(|_| {
            let (trace, claim) = verify_bitwise_xor_9
                .write_interaction_trace(&interaction_elements.common_lookup_elements);
            all_polys.verify_bitwise_xor_9 =
                B::interpolate_columns(B::evaluations(trace), twiddles);
            claimed_sums.verify_bitwise_xor_9 = claim.claimed_sum;
        });
        s.spawn(|_| {
            let (trace, claim) = range_check_16
                .write_interaction_trace(&interaction_elements.common_lookup_elements);
            all_polys.range_check_16 = B::interpolate_columns(B::evaluations(trace), twiddles);
            claimed_sums.range_check_16 = claim.claimed_sum;
        });
    });

    // Commit the interaction columns.
    for polys in all_polys.into_array() {
        tree_builder.extend_polys(polys);
    }

    CircuitInteractionClaim { claimed_sums }
}

/// [`write_interaction_trace`] made by the backend ([`CircuitBackend::interaction_trace`]) from
/// the preprocessed trace's evaluations and every component's base trace evaluations
/// (`trace_evaluations`, in `ComponentList` order), the components taken as
/// [`CircuitComponents::on`](crate::circuit_air::circuit_components::CircuitComponents::on)
/// builds them; the columns are committed in the same order as the host's.
pub fn write_backend_interaction_trace<
    MC: MerkleChannel,
    B: CircuitBackend + BackendForChannel<MC>,
>(
    component_log_sizes: &PerComponent<u32>,
    preprocessed_column_ids: &[PreProcessedColumnId],
    preprocessed_evaluations: &[CircleEvaluation<B, BaseField, BitReversedOrder>],
    trace_evaluations: TraceEvaluations<B>,
    tree_builder: &mut TreeBuilder<'_, '_, B, MC>,
    interaction_elements: &CircuitInteractionElements,
    twiddles: &TwiddleTree<B>,
) -> CircuitInteractionClaim {
    struct Interaction<'a, B: CircuitBackend> {
        relation: &'a CommonLookupElements,
        preprocessed: &'a [CircleEvaluation<B, BaseField, BitReversedOrder>],
        traces: std::vec::IntoIter<Vec<CircleEvaluation<B, BaseField, BitReversedOrder>>>,
    }
    impl<B: CircuitBackend> ComponentVisitor for Interaction<'_, B> {
        type Output = (Vec<CircleEvaluation<B, BaseField, BitReversedOrder>>, SecureField);
        fn visit<E: FrameworkEval + Sync + 'static>(
            &mut self,
            component: FrameworkComponent<E>,
        ) -> Self::Output {
            let trace = self.traces.next().expect("a base trace per component");
            B::interaction_trace(&component, self.relation, self.preprocessed, &trace)
        }
    }
    assert_eq!(trace_evaluations.len(), N_COMPONENTS, "a base trace per component");
    let relation = &interaction_elements.common_lookup_elements;
    let made = visit_components(
        relation,
        &PerComponent::default(),
        component_log_sizes,
        preprocessed_column_ids,
        &mut Interaction {
            relation,
            preprocessed: preprocessed_evaluations,
            traces: trace_evaluations.into_iter(),
        },
    );
    let mut claimed_sums = [SecureField::default(); N_COMPONENTS];
    for ((evaluations, claimed_sum), sum) in made.into_iter().zip(&mut claimed_sums) {
        tree_builder.extend_polys(B::interpolate_columns(evaluations, twiddles));
        *sum = claimed_sum;
    }
    let [
        eq,
        qm31_ops,
        triple_xor,
        m_31_to_u_32,
        blake_g_gate,
        verify_bitwise_xor_8,
        verify_bitwise_xor_12,
        verify_bitwise_xor_4,
        verify_bitwise_xor_7,
        verify_bitwise_xor_9,
        range_check_16,
    ] = claimed_sums;
    CircuitInteractionClaim {
        claimed_sums: PerComponent {
            eq,
            qm31_ops,
            triple_xor,
            m_31_to_u_32,
            blake_g_gate,
            verify_bitwise_xor_8,
            verify_bitwise_xor_12,
            verify_bitwise_xor_4,
            verify_bitwise_xor_7,
            verify_bitwise_xor_9,
            range_check_16,
        },
    }
}
