//! The backend the circuit prover proves on.
//!
//! The witness and its LogUp columns are generated on the host as SIMD evaluations; a backend
//! takes them as its own evaluations ([`CircuitBackend::evaluations`]) and proves the rest:
//! interpolation, commitments, the constraint evaluation of the circuit's components
//! ([`CircuitBackend::component_prover`]), FRI and the decommitments. Every operation is exact
//! field arithmetic under the same channel, so a proof is the same on every backend.

use circuit_verifier::relations::CommonLookupElements;
use stwo::core::fields::m31::BaseField;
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

    /// Host (SIMD) evaluations as this backend's, in the same order.
    fn evaluations(
        evaluations: Vec<CircleEvaluation<SimdBackend, BaseField, BitReversedOrder>>,
    ) -> Vec<CircleEvaluation<Self, BaseField, BitReversedOrder>>;

    /// A circuit component, whose lookups are into `relation`, as this backend's prover.
    fn component_prover<E: FrameworkEval + Sync + 'static>(
        component: FrameworkComponent<E>,
        relation: &CommonLookupElements,
    ) -> Box<dyn ComponentProver<Self>>;
}

impl CircuitBackend for SimdBackend {
    const STORE_COEFFICIENTS: bool = true;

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
}
