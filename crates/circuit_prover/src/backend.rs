//! The backend the circuit prover proves on.
//!
//! The witness is generated on the host as SIMD evaluations; a backend takes them as its own
//! evaluations ([`CircuitBackend::evaluations`]) and proves the rest: the LogUp columns (made
//! on the host from the lookup data, or by the backend from the trace's evaluations,
//! [`CircuitBackend::INTERACTION_TRACE`]), interpolation, commitments, the constraint
//! evaluation of the circuit's components ([`CircuitBackend::component_prover`]), FRI and the
//! decommitments. Every operation is exact field arithmetic under the same channel, so a proof
//! is the same on every backend.

use circuit_verifier::relations::CommonLookupElements;
use stwo::core::fields::m31::BaseField;
use stwo::core::fields::qm31::SecureField;
use stwo::prover::ComponentProver;
use stwo::prover::backend::Backend;
use stwo::prover::backend::simd::SimdBackend;
use stwo::prover::poly::BitReversedOrder;
use stwo::prover::poly::circle::CircleEvaluation;
use stwo_constraint_framework::{FrameworkComponent, FrameworkEval};

/// A backend the circuit prover runs on.
pub trait CircuitBackend: Backend + 'static {
    /// Whether the commitments keep the polynomials' coefficients beside their evaluations, the
    /// out-of-domain values then evaluated from the coefficients rather than by barycentric
    /// evaluation; the values are the same either way.
    const STORE_COEFFICIENTS: bool;

    /// Whether the backend makes the components' interaction (LogUp) traces itself
    /// ([`CircuitBackend::interaction_trace`]) from the evaluations of the preprocessed and the
    /// base traces, kept from their commitments; otherwise they are made on the host from the
    /// witness's lookup data.
    const INTERACTION_TRACE: bool;

    /// Host (SIMD) evaluations as this backend's, in the same order.
    fn evaluations(
        evaluations: Vec<CircleEvaluation<SimdBackend, BaseField, BitReversedOrder>>,
    ) -> Vec<CircleEvaluation<Self, BaseField, BitReversedOrder>>;

    /// A circuit component, whose lookups are into `relation`, as this backend's prover.
    fn component_prover<E: FrameworkEval + Sync + 'static>(
        component: FrameworkComponent<E>,
        relation: &CommonLookupElements,
    ) -> Box<dyn ComponentProver<Self>>;

    /// A circuit component's interaction trace and claimed sum, as the host's
    /// `LogupTraceGenerator` makes them (the fractions in pairs, the last column's prefix sum
    /// shifted by `claimed_sum / 2^log_size`): its fractions at every row read off
    /// `preprocessed` (the whole preprocessed trace's evaluations, the component's columns at
    /// its `preprocessed_column_indices`) and `trace` (the component's base trace evaluations).
    /// Called only when [`CircuitBackend::INTERACTION_TRACE`].
    fn interaction_trace<E: FrameworkEval + Sync + 'static>(
        component: &FrameworkComponent<E>,
        relation: &CommonLookupElements,
        preprocessed: &[CircleEvaluation<Self, BaseField, BitReversedOrder>],
        trace: &[CircleEvaluation<Self, BaseField, BitReversedOrder>],
    ) -> (Vec<CircleEvaluation<Self, BaseField, BitReversedOrder>>, SecureField);
}

impl CircuitBackend for SimdBackend {
    const STORE_COEFFICIENTS: bool = true;
    const INTERACTION_TRACE: bool = false;

    fn evaluations(
        evaluations: Vec<CircleEvaluation<SimdBackend, BaseField, BitReversedOrder>>,
    ) -> Vec<CircleEvaluation<Self, BaseField, BitReversedOrder>> {
        evaluations
    }

    fn component_prover<E: FrameworkEval + Sync + 'static>(
        component: FrameworkComponent<E>,
        _relation: &CommonLookupElements,
    ) -> Box<dyn ComponentProver<Self>> {
        Box::new(component)
    }

    fn interaction_trace<E: FrameworkEval + Sync + 'static>(
        _component: &FrameworkComponent<E>,
        _relation: &CommonLookupElements,
        _preprocessed: &[CircleEvaluation<Self, BaseField, BitReversedOrder>],
        _trace: &[CircleEvaluation<Self, BaseField, BitReversedOrder>],
    ) -> (Vec<CircleEvaluation<Self, BaseField, BitReversedOrder>>, SecureField) {
        unreachable!("the SIMD backend's interaction traces are the host's")
    }
}
