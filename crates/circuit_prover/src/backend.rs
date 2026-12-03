//! The backend the circuit prover proves on.
//!
//! The witness is generated on the host as SIMD evaluations, except the base traces a backend
//! makes itself from the context values ([`CircuitBackend::WITNESS`]); a backend takes the
//! host's as its own evaluations ([`CircuitBackend::evaluations`]) and proves the rest: the LogUp
//! columns (made on the host from the lookup data, or by the backend from the trace's evaluations,
//! [`CircuitBackend::INTERACTION_TRACE`]), interpolation, commitments, the constraint
//! evaluation of the circuit's components ([`CircuitBackend::component_prover`]), FRI and the
//! decommitments. Every operation is exact field arithmetic under the same channel, so a proof
//! is the same on every backend.

use circuit_verifier::relations::CommonLookupElements;
use stwo::core::fields::m31::BaseField;
use stwo::core::fields::qm31::{QM31, SecureField};
use stwo::prover::ComponentProver;
use stwo::prover::backend::simd::SimdBackend;
use stwo::prover::backend::{Backend, Col};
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

    /// Whether the backend makes the base traces of `eq`, `qm31_ops` and `blake_g_gate` itself
    /// from the context values ([`CircuitBackend::context`]) and the preprocessed trace's
    /// evaluations, as the host's `write_trace` of each makes them, and `blake_g_gate`'s
    /// multiplicities in the xor tables ([`CircuitBackend::add_multiplicities`]); otherwise the
    /// host makes them. Only with [`CircuitBackend::INTERACTION_TRACE`]: their lookup data are
    /// not made.
    const WITNESS: bool;

    /// The circuit's context values on the backend.
    type Context: Sync;

    /// The context values on the backend. Called only when [`CircuitBackend::WITNESS`].
    fn context(values: &[QM31]) -> Self::Context;

    /// `eq`'s base trace (its four columns, the values at `in0_address`), as its host
    /// `write_trace` makes it in a release build. Called only when [`CircuitBackend::WITNESS`].
    fn eq_trace(context: &Self::Context, in0_address: &Evaluation<Self>) -> Vec<Evaluation<Self>>;

    /// `qm31_ops`'s base trace (its twelve columns: the values at the three addresses, the
    /// permutation rows from `first_permutation_row` on in pairs, `[0, in1, in1]` then
    /// `[0, out, out]`), as its host `write_trace` makes it. Called only when
    /// [`CircuitBackend::WITNESS`].
    fn qm31_ops_trace(
        context: &Self::Context,
        addresses: [&Evaluation<Self>; 3],
        first_permutation_row: usize,
    ) -> Vec<Evaluation<Self>>;

    /// `blake_g_gate`'s base trace (its 52 columns, from its ten address columns in the order
    /// of its preprocessed columns: the inputs `a, b, c, d, f0, f1`, the outputs `a, b, c, d`),
    /// as its host `write_trace` makes it, and its lookups' multiplicities in the xor tables as
    /// the tables' `add_input`s count them. Called only when [`CircuitBackend::WITNESS`].
    fn blake_g_gate_trace(
        context: &Self::Context,
        addresses: [&Evaluation<Self>; 10],
    ) -> (Vec<Evaluation<Self>>, XorMultiplicities<Self>);

    /// Adds `counts` to a table's base trace column by column, as the table's
    /// `AtomicMultiplicityColumn` adds them (32-bit words, wrapping). Called only when
    /// [`CircuitBackend::WITNESS`].
    fn add_multiplicities(trace: &mut [Evaluation<Self>], counts: Vec<Col<Self, BaseField>>);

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

/// A column's evaluations on the backend.
pub type Evaluation<B> = CircleEvaluation<B, BaseField, BitReversedOrder>;

/// `blake_g_gate`'s lookups' multiplicities in each xor table, a column per table column
/// (`verify_bitwise_xor_8`'s two, one per relation; `verify_bitwise_xor_12`'s sixteen), as
/// counts (32-bit words).
pub struct XorMultiplicities<B: Backend> {
    pub xor_8: Vec<Col<B, BaseField>>,
    pub xor_12: Vec<Col<B, BaseField>>,
    pub xor_4: Vec<Col<B, BaseField>>,
    pub xor_7: Vec<Col<B, BaseField>>,
    pub xor_9: Vec<Col<B, BaseField>>,
}

impl CircuitBackend for SimdBackend {
    const STORE_COEFFICIENTS: bool = true;
    const INTERACTION_TRACE: bool = false;
    const WITNESS: bool = false;
    type Context = ();

    fn context(_values: &[QM31]) -> Self::Context {
        unreachable!("the SIMD backend's witness is the host's")
    }

    fn eq_trace(_context: &(), _in0_address: &Evaluation<Self>) -> Vec<Evaluation<Self>> {
        unreachable!("the SIMD backend's witness is the host's")
    }

    fn qm31_ops_trace(
        _context: &(),
        _addresses: [&Evaluation<Self>; 3],
        _first_permutation_row: usize,
    ) -> Vec<Evaluation<Self>> {
        unreachable!("the SIMD backend's witness is the host's")
    }

    fn blake_g_gate_trace(
        _context: &(),
        _addresses: [&Evaluation<Self>; 10],
    ) -> (Vec<Evaluation<Self>>, XorMultiplicities<Self>) {
        unreachable!("the SIMD backend's witness is the host's")
    }

    fn add_multiplicities(_trace: &mut [Evaluation<Self>], _counts: Vec<Col<Self, BaseField>>) {
        unreachable!("the SIMD backend's witness is the host's")
    }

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
