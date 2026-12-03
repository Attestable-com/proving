use circuit_verifier::circuit_claim::{
    CircuitInteractionClaim, CircuitInteractionElements, ClaimedSum,
};
use circuit_verifier::circuit_components::PerComponent;
use itertools::izip;
use stwo::core::air::Component;
use stwo::prover::ComponentProver;
use stwo::prover::backend::simd::SimdBackend;
use stwo_constraint_framework::TraceLocationAllocator;
use stwo_constraint_framework::preprocessed_columns::PreProcessedColumnId;

use crate::backend::CircuitBackend;
use crate::circuit_air::components::{
    blake_g_gate, eq, m_31_to_u_32, qm_31_ops, range_check_16, triple_xor, verify_bitwise_xor_4,
    verify_bitwise_xor_7, verify_bitwise_xor_8, verify_bitwise_xor_9, verify_bitwise_xor_12,
};

pub struct CircuitComponents<B: CircuitBackend = SimdBackend> {
    /// The component provers, in `ComponentList` order.
    components: Vec<Box<dyn ComponentProver<B>>>,
}
impl CircuitComponents<SimdBackend> {
    pub fn new(
        interaction_elements: &CircuitInteractionElements,
        interaction_claim: &CircuitInteractionClaim,
        component_log_sizes: &PerComponent<u32>,
        // Describes the structure of the preprocessed trace. Sensitive to order.
        preprocessed_column_ids: &[PreProcessedColumnId],
    ) -> Self {
        Self::on(
            interaction_elements,
            interaction_claim,
            component_log_sizes,
            preprocessed_column_ids,
        )
    }
}
impl<B: CircuitBackend> CircuitComponents<B> {
    /// [`CircuitComponents::new`], the components as `B`'s provers.
    pub fn on(
        interaction_elements: &CircuitInteractionElements,
        interaction_claim: &CircuitInteractionClaim,
        component_log_sizes: &PerComponent<u32>,
        // Describes the structure of the preprocessed trace. Sensitive to order.
        preprocessed_column_ids: &[PreProcessedColumnId],
    ) -> Self {
        let tree_span_provider =
            &mut TraceLocationAllocator::new_with_preprocessed_columns(preprocessed_column_ids);

        let lookup_elements = &interaction_elements.common_lookup_elements;
        let claimed_sums = &interaction_claim.claimed_sums;

        // Each component's constructor, keyed by component, so that the order in which the
        // components are constructed is decided below rather than by the order of these fields.
        let constructors = PerComponent::<
            Box<
                dyn FnMut(
                    &mut TraceLocationAllocator,
                    u32,
                    ClaimedSum,
                ) -> Box<dyn ComponentProver<B>>,
            >,
        > {
            eq: Box::new(|tsp, log_size, claimed_sum| {
                B::component_prover(
                    eq::Component::new(
                        tsp,
                        eq::Eval { log_size, common_lookup_elements: lookup_elements.clone() },
                        claimed_sum,
                    ),
                    lookup_elements,
                )
            }),
            qm31_ops: Box::new(|tsp, log_size, claimed_sum| {
                B::component_prover(
                    qm_31_ops::Component::new(
                        tsp,
                        qm_31_ops::Eval {
                            claim: qm_31_ops::Claim { log_size },
                            common_lookup_elements: lookup_elements.clone(),
                        },
                        claimed_sum,
                    ),
                    lookup_elements,
                )
            }),
            triple_xor: Box::new(|tsp, log_size, claimed_sum| {
                B::component_prover(
                    triple_xor::Component::new(
                        tsp,
                        triple_xor::Eval {
                            claim: triple_xor::Claim { log_size },
                            common_lookup_elements: lookup_elements.clone(),
                        },
                        claimed_sum,
                    ),
                    lookup_elements,
                )
            }),
            m_31_to_u_32: Box::new(|tsp, log_size, claimed_sum| {
                B::component_prover(
                    m_31_to_u_32::Component::new(
                        tsp,
                        m_31_to_u_32::Eval {
                            claim: m_31_to_u_32::Claim { log_size },
                            common_lookup_elements: lookup_elements.clone(),
                        },
                        claimed_sum,
                    ),
                    lookup_elements,
                )
            }),
            blake_g_gate: Box::new(|tsp, log_size, claimed_sum| {
                B::component_prover(
                    blake_g_gate::Component::new(
                        tsp,
                        blake_g_gate::Eval {
                            claim: blake_g_gate::Claim { log_size },
                            common_lookup_elements: lookup_elements.clone(),
                        },
                        claimed_sum,
                    ),
                    lookup_elements,
                )
            }),
            verify_bitwise_xor_8: Box::new(|tsp, _log_size, claimed_sum| {
                B::component_prover(
                    verify_bitwise_xor_8::Component::new(
                        tsp,
                        verify_bitwise_xor_8::Eval {
                            claim: verify_bitwise_xor_8::Claim {},
                            common_lookup_elements: lookup_elements.clone(),
                        },
                        claimed_sum,
                    ),
                    lookup_elements,
                )
            }),
            verify_bitwise_xor_12: Box::new(|tsp, _log_size, claimed_sum| {
                B::component_prover(
                    verify_bitwise_xor_12::Component::new(
                        tsp,
                        verify_bitwise_xor_12::Eval {
                            claim: verify_bitwise_xor_12::Claim {},
                            common_lookup_elements: lookup_elements.clone(),
                        },
                        claimed_sum,
                    ),
                    lookup_elements,
                )
            }),
            verify_bitwise_xor_4: Box::new(|tsp, _log_size, claimed_sum| {
                B::component_prover(
                    verify_bitwise_xor_4::Component::new(
                        tsp,
                        verify_bitwise_xor_4::Eval {
                            claim: verify_bitwise_xor_4::Claim {},
                            common_lookup_elements: lookup_elements.clone(),
                        },
                        claimed_sum,
                    ),
                    lookup_elements,
                )
            }),
            verify_bitwise_xor_7: Box::new(|tsp, _log_size, claimed_sum| {
                B::component_prover(
                    verify_bitwise_xor_7::Component::new(
                        tsp,
                        verify_bitwise_xor_7::Eval {
                            claim: verify_bitwise_xor_7::Claim {},
                            common_lookup_elements: lookup_elements.clone(),
                        },
                        claimed_sum,
                    ),
                    lookup_elements,
                )
            }),
            verify_bitwise_xor_9: Box::new(|tsp, _log_size, claimed_sum| {
                B::component_prover(
                    verify_bitwise_xor_9::Component::new(
                        tsp,
                        verify_bitwise_xor_9::Eval {
                            claim: verify_bitwise_xor_9::Claim {},
                            common_lookup_elements: lookup_elements.clone(),
                        },
                        claimed_sum,
                    ),
                    lookup_elements,
                )
            }),
            range_check_16: Box::new(|tsp, _log_size, claimed_sum| {
                B::component_prover(
                    range_check_16::Component::new(
                        tsp,
                        range_check_16::Eval {
                            claim: range_check_16::Claim {},
                            common_lookup_elements: lookup_elements.clone(),
                        },
                        claimed_sum,
                    ),
                    lookup_elements,
                )
            }),
        };

        // The `TraceLocationAllocator` assigns each component its committed columns in
        // construction order, so the constructors are invoked in `ComponentList` order.
        let components: Vec<Box<dyn ComponentProver<B>>> = izip!(
            constructors.into_array(),
            component_log_sizes.into_array(),
            claimed_sums.into_array()
        )
        .map(|(mut constructor, log_size, claimed_sum)| {
            constructor(tree_span_provider, log_size, claimed_sum)
        })
        .collect();

        Self { components }
    }

    pub fn component_provers(&self) -> Vec<&dyn ComponentProver<B>> {
        self.components.iter().map(|c| c.as_ref()).collect()
    }

    pub fn components(&self) -> Vec<&dyn Component> {
        self.components.iter().map(|c| c.as_ref() as &dyn Component).collect()
    }
}
