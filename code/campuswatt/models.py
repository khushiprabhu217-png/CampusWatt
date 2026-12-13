"""Quantum-kernel One-Class SVM plus classical baselines. Every model: fit(X), score(X) (higher = more unusual)."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import OneClassSVM


class Prep:
    """Standardise -> PCA to n_dims -> scale to [0, bandwidth] (angles for the quantum feature map)."""
    def __init__(self, n_dims, bandwidth=np.pi):
        self.n_dims, self.bandwidth = n_dims, bandwidth

    def fit(self, X):
        self.sc = StandardScaler().fit(X)
        Z = self.sc.transform(X)
        self.pca = PCA(n_components=min(self.n_dims, Z.shape[1]), random_state=0).fit(Z)
        self.mm = MinMaxScaler((0, self.bandwidth)).fit(self.pca.transform(Z))
        return self

    def transform(self, X):
        return self.mm.transform(self.pca.transform(self.sc.transform(X)))


class QuantumKernel:
    """Exact statevector simulation of a ZZ-style feature map (H, P(2x), ZZ entanglers; `reps` times).
    k(a, b) = |<psi(a)|psi(b)>|^2. `shots` > 0 adds finite-sampling noise to each kernel entry."""
    def __init__(self, reps=2, shots=0, seed=0):
        self.reps, self.shots, self.rng = reps, shots, np.random.default_rng(seed)
        self._cache = {}

    def _setup(self, n):
        if n not in self._cache:
            d = np.arange(2 ** n)
            bits = ((d[:, None] >> np.arange(n)) & 1).astype(float)
            H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
            Hn = np.array([[1.0]])
            for _ in range(n):
                Hn = np.kron(Hn, H)
            pairs = [(i, j, np.abs(bits[:, i] - bits[:, j])) for i in range(n) for j in range(i + 1, n)]
            self._cache[n] = (bits, Hn, pairs)
        return self._cache[n]

    def states(self, X):
        n = X.shape[1]
        bits, Hn, pairs = self._setup(n)
        psi = np.zeros((len(X), 2 ** n), dtype=complex)
        psi[:, 0] = 1.0
        phase = 2 * X @ bits.T
        for i, j, xor in pairs:
            phase = phase + 2 * ((np.pi - X[:, i]) * (np.pi - X[:, j]))[:, None] * xor[None, :]
        ph = np.exp(1j * phase)
        for _ in range(self.reps):
            psi = (psi @ Hn) * ph
        return psi

    def __call__(self, A, B):
        K = np.abs(self.states(A).conj() @ self.states(B).T) ** 2
        if self.shots:
            K = self.rng.binomial(self.shots, np.clip(K, 0, 1)) / self.shots
        return K


class QuantumOCSVM:
    name = "Quantum kernel One-Class SVM"

    def __init__(self, n_qubits=4, nu=0.05, reps=2, shots=0, seed=0, bandwidth=0.5):
        self.prep, self.nu = Prep(n_qubits, bandwidth), nu
        self.kernel = QuantumKernel(reps, shots, seed)

    def fit(self, X):
        self.Z = self.prep.fit(X).transform(X)
        self.svm = OneClassSVM(kernel="precomputed", nu=self.nu).fit(self.kernel(self.Z, self.Z))
        return self

    def score(self, X):
        return -self.svm.decision_function(self.kernel(self.prep.transform(X), self.Z))


class RBFOCSVM:
    name = "RBF One-Class SVM"

    def __init__(self, n_dims=4, nu=0.05, gamma_mult=1.0, **_):
        self.prep, self.nu, self.gm = Prep(n_dims), nu, gamma_mult

    def fit(self, X):
        Z = self.prep.fit(X).transform(X)
        gamma = self.gm / (Z.shape[1] * max(Z.var(), 1e-9))     # = sklearn's "scale" when gamma_mult = 1
        self.svm = OneClassSVM(kernel="rbf", gamma=gamma, nu=self.nu).fit(Z)
        return self

    def score(self, X):
        return -self.svm.decision_function(self.prep.transform(X))


class IForest:
    name = "Isolation Forest"

    def __init__(self, n_dims=4, nu=0.05, seed=0, **_):
        self.prep, self.nu, self.seed = Prep(n_dims), nu, seed

    def fit(self, X):
        self.m = IsolationForest(contamination=self.nu, random_state=self.seed).fit(self.prep.fit(X).transform(X))
        return self

    def score(self, X):
        return -self.m.score_samples(self.prep.transform(X))
