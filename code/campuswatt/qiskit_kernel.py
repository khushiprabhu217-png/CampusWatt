"""OPTIONAL cross-check of QuantumKernel using Qiskit. Not required to run the app.
Install: pip install qiskit qiskit-machine-learning. Untested here: verify against models.QuantumKernel
on a few random rows (they should agree closely, up to qubit-ordering conventions)."""
from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel


def qiskit_kernel_matrix(A, B, reps=2):
    fm = ZZFeatureMap(feature_dimension=A.shape[1], reps=reps, entanglement="full")
    return FidelityQuantumKernel(feature_map=fm).evaluate(x_vec=A, y_vec=B)
