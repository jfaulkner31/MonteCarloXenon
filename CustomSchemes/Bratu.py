"""
1D Bratu problem for testing numerical schemes
"""

import copy
import numpy as np
from scipy.linalg import solve_banded
from CustomSchemes.AA import Anderson

class BratuSolver(Anderson):
    def __init__(self, mr: int, n_interior: int, lam, noise: float = 0.01, beta: float = 1.0, variable_beta = False,
                 rna_reg: float = 0, relax_rna: bool = False):
        """
        Parameters
        ----------
        n_interior : int
            Number of unknown interior grid points.
        lam : float
            Bratu parameter lambda.
        """
        self._mr = mr # anderson paramter
        self.n = n_interior
        self.lam = lam
        self.h = 1.0 / (self.n + 1)

        # Banded representation of A = -d^2/ds^2:
        #
        #     [  *  -1  -1 ... ]
        # ab = [ diag, upper, ...] in scipy's (l, u) banded format.
        #
        # For one lower and one upper diagonal:
        #
        # ab[0, 1:] = upper diagonal
        # ab[1, :]  = main diagonal
        # ab[2, :-1]= lower diagonal
        self._ab = np.zeros((3, self.n))
        self._ab[0, 1:] = -1.0 / self.h**2
        self._ab[1, :] =  2.0 / self.h**2
        self._ab[2, :-1] = -1.0 / self.h**2

        # Stuff
        self._latest_gamma: dict[float: np.ndarray] = {}
        self._latest_alpha: dict[float: np.ndarray] = {}
        self._variable_beta = variable_beta
        self._beta = beta
        self._tolerance = 1e-15
        self._max_solves = 1000
        self.initialized = False

        # solutions / versions of the solutions
        self._x:  dict[float: list[np.ndarray]] = {} # x is from anderson acceleration
        self._fx: dict[float: list[np.ndarray]] = {} # fx is from solving the transport equation
        self._gx: dict[float: list[np.ndarray]] = {} # gx is just differences in soln's kinda
        self._rs: dict[float: list[np.ndarray]] = {} # residuals for each time and eachn iteration
        self._k: dict[int] = {}                      # iteration k after solving.
        self._npg: dict[list[int]] = {}                    # number of histories (npg) used to solve each iteration at each timestep

        # Actual garbage
        self._original_npg = 0
        self._gN:    dict[float: list[None]] = {} # the N as a direct output of the depletion solution (correctors)
        self._pN:    dict[float: list[None]] = {} # the N that are used as predictor N

        # Noise
        self._epsilon = float(noise)
        self._rng = np.random.default_rng(1234123123109123)

        # RNA
        self._regularization = rna_reg
        self._relax_rna = relax_rna


    def _solve_iteration(self, x: np.ndarray, **kwargs):
        """
        Apply the Bratu fixed-point map:

            x_new = (-d^2/ds^2)^(-1) [lambda * exp(x)]

        Parameters
        ----------
        x : ndarray, shape (n,)
            Current interior approximation to u.

        Returns
        -------
        x_new : ndarray, shape (n,)
            New fixed-point iterate.
        """
        x = np.asarray(x)

        # Nonlinear source: lambda * exp(u).
        rhs = self.lam * np.exp(x)

        # Solve A x_new = rhs.
        x_new = solve_banded((1, 1), self._ab, rhs)

        # Stochastic function-evaluation error.
        if self._epsilon > 0.0:
            noise = self._epsilon * self._rng.standard_normal(x.shape)
            # print("noise= ", noise)
            x_new = x_new + noise


        return x_new
    def solve_step(self, initial_x, **kwargs):
        return super().solve_step(initial_x, 1, None, None, None, None, 1.0, None, None, 1.0)

    def _reset_model_npg(self, **kwargs):
      pass
    def deplete(self, **kwargs):
        pass


    def solve_anderson_step(self, initial_x: np.ndarray, time: float):
        x = [copy.deepcopy(initial_x)]
        fx = []
        g = []

        # Setup residuals
        self._rs[time] = []

        # Solve first
        fx1 = self._solve_iteration(x=x[-1])

        # NOTE / TODO: Keep x1 = f(x0) unrelaxed (beta = 1.0), also the first value of the variable-beta schedule.
        # Subsequent AA updates use self._beta, or 1/k when self._variable_beta is True.
        x.append(copy.deepcopy(fx1))
        fx.append(copy.deepcopy(fx1))
        g.append(x[1]- x[0])

        fx2 = self._solve_iteration(x=fx1)
        fx.append(copy.deepcopy(fx2))
        g.append(fx[1]-fx[0])

        # Make Matrices G_k and X_k
        d = len(initial_x)
        G_k = (g[1] - g[0]).reshape(d, 1)
        X_k = (x[1] - x[0]).reshape(d, 1)

        breakTheLoop = False
        k = int(2)

        while True:
            m_k = min(k, self.mr)
            x_next = self._solve_lst_sq(G_k=G_k, X_k=X_k, d=d, k=k, g=g, x=x, time=time)

            # Loop breakage
            if breakTheLoop:
                # append since we computed a new x_next
                x.append(x_next)
                self._set_latest_alpha(time=time, p=G_k.shape[1])
                self._finalize_AA(time=time, x=x, fx=fx, gx=g, k=k)
                return x_next

            fx_next = self._solve_iteration(x=x_next)

            g_next = fx_next - x_next

            x.append(x_next)
            fx.append(fx_next)
            g.append(g_next)

            X_k, G_k = self._update_matrices(G_k=G_k, X_k=X_k, d=d, k=k, m_k=m_k, g=g, x=x)

            # Converged or finished?
            breakTheLoop = self._did_converge(gk=g[k],numFX=len(fx))

            # Advance
            k += 1

    def _finalize_AA(self, time: float, x: list[np.ndarray[tuple[int], float]], fx: list[np.ndarray[tuple[int], float]], gx: list[np.ndarray[tuple[int], float]], k: int):
        """
        Finalizes results after a timestep.
        """
        assert self.initialized, "Step must be initialized before it can be finalized."
        self._x[time] = x
        self._fx[time] = fx
        self._gx[time] = gx
        self._k[time] = k
        self.initialized = False

    def _update_matrices(self, G_k: np.ndarray, X_k: np.ndarray, d: tuple, k: int, m_k: int, g: list[ np.ndarray[tuple[int], float] ], x: list[ np.ndarray[tuple[int], float] ]) -> tuple[np.ndarray, np.ndarray]:
        """updates/trims matrices and outputs them"""
        # Stacking operation
        X_k = np.hstack([X_k, (x[k] - x[k-1]).reshape(d, 1)])
        G_k = np.hstack([G_k, (g[k] - g[k-1]).reshape(d, 1)])

        # Keep only last m_k columns
        ncols = X_k.shape[1]
        if ncols > m_k:
            X_k = X_k[:, ncols - m_k:]
            G_k = G_k[:, ncols - m_k:]

        return X_k, G_k


    """
    Methods for RNA
    """
    def _rna_coefficients(self, R: np.ndarray) -> np.ndarray:
        """
        Solve the regularized affine coefficient problem:

            min_c ||R c||_2^2 + reg ||c||_2^2
            s.t.  sum(c) = 1.
        """
        m = R.shape[1]

        gram = R.T @ R
        system = gram + self._regularization * np.eye(m)

        ones = np.ones(m)
        z = np.linalg.solve(system, ones)

        return z / (ones @ z)

    def solve_online_rna(self, initial_x: np.ndarray) -> np.ndarray:
        """
        Rolling-window regularized Anderson / Online RNA.

        Each outer iteration:
        - calls _solve_iteration once,
        - updates the residual history,
        - computes regularized coefficients,
        - makes one extrapolated update.
        """
        self._x[-1] = copy.deepcopy(initial_x)

        x = np.asarray(initial_x, dtype=float).copy()

        # History of x_i, f_i = G_hat(x_i), and r_i = f_i - x_i.
        x_history = []
        f_history = []
        r_history = []

        self.rna_coefficients = []
        self.rna_residual_norms = []
        self.rna_iterates = [x.copy()]

        for k in range(self._max_solves):

            # One stochastic fixed-point evaluation.
            f = self._solve_iteration(x)
            # self._epsilon = self._epsilon/2

            # Fixed-point residual for this particular noisy evaluation.
            r = f - x

            # Add the current (x_k, f_k, r_k) triple.
            x_history.append(x.copy())
            f_history.append(f.copy())
            r_history.append(r.copy())

            # Keep only the latest self._mr entries.
            if len(r_history) > self._mr:
                x_history.pop(0)
                f_history.pop(0)
                r_history.pop(0)

            m_used = len(r_history)

            # No possible extrapolation with one point:
            # c = [1], hence x_next = f.
            if m_used == 1:
                x_next = f.copy()
                c = np.array([1.0])
                combined_residual = r.copy()

            else:
                R = np.column_stack(r_history)
                F = np.column_stack(f_history)

                # Regularized affine residual minimization.
                c = self._rna_coefficients(R)

                # Accelerated proposal: sum_i c_i f_i.
                x_acc = F @ c

                # Damping relative to the latest ordinary fixed-point update.
                beta = 1
                alpha = 1.0

                x_proposal = (1.0 - beta) * f + beta * x_acc
                x_next = (1.0 - alpha) * x + alpha * x_proposal

                # This is the residual combination minimized by RNA.
                combined_residual = R @ c

            self._x[k] = copy.deepcopy(x_next)

            self.rna_coefficients.append(c.copy())
            self.rna_residual_norms.append(np.linalg.norm(combined_residual))
            self.rna_iterates.append(x_next.copy())

            # Important: with persistent noise, this is generally not a
            # reliable zero-residual convergence test.
            #
            # if np.linalg.norm(combined_residual) < self._tolerance:
            #     return x_next

            x = x_next

        return x

    def solve_robbins_monro(self, initial_x: np.ndarray, p: float = 1) -> np.ndarray:
        """
        Solve the Bratu fixed-point problem using Robbins-Monro updates:

            x_{k+1} = x_k + alpha_k * (G_hat(x_k) - x_k),
            alpha_k = 1 / (k + 1),  k = 0, 1, ...

        Each iteration calls _solve_iteration once, using the same additive
        Gaussian noise and RNG stream as Anderson and RNA. The noise amplitude
        stays fixed; the decreasing step size damps its effect on the iterate.
        The first update is unrelaxed. The Anderson/RNA parameters (mr, beta,
        variable_beta, rna_reg, relax_rna) do not affect this method.

        Like online RNA, this uses the full _max_solves budget rather than
        stopping on a noisy residual or a shrinking update. No initialize_step
        call is required. Histories are replaced on each call: rm_iterates
        includes initial_x, rm_residual_norms stores ||G_hat(x_k) - x_k||_2,
        and rm_step_sizes stores alpha_k. The x property stores x_{k+1} under
        iteration key k, matching online RNA.
        """
        x = np.asarray(initial_x, dtype=float).copy()
        if x.shape != (self.n,):
            raise ValueError(f"initial_x must have shape ({self.n},)")

        self._x = {}
        self.rm_iterates = [x.copy()]
        self.rm_residual_norms = []
        self.rm_step_sizes = []

        for k in range(self._max_solves):
            # Keep the raw noisy residual separate from the relaxed update.
            f = self._solve_iteration(x)
            r = f - x
            # alpha = 1.0 / (k + 1) # RM averaging
            alpha = 1 / (k+1)**p
            x_next = x + alpha * r

            self._x[k] = x_next.copy()
            self.rm_iterates.append(x_next.copy())
            self.rm_residual_norms.append(np.linalg.norm(r))
            self.rm_step_sizes.append(alpha)

            x = x_next

        return x

    def solve_picard(self, initial_x: np.ndarray) -> np.ndarray:
        """
        Solve the Bratu fixed-point problem using Robbins-Monro updates:

            x_{k+1} = x_k + alpha_k * (G_hat(x_k) - x_k),
            alpha_k = 1 / (k + 1),  k = 0, 1, ...

        Each iteration calls _solve_iteration once, using the same additive
        Gaussian noise and RNG stream as Anderson and RNA. The noise amplitude
        stays fixed; the decreasing step size damps its effect on the iterate.
        The first update is unrelaxed. The Anderson/RNA parameters (mr, beta,
        variable_beta, rna_reg, relax_rna) do not affect this method.

        Like online RNA, this uses the full _max_solves budget rather than
        stopping on a noisy residual or a shrinking update. No initialize_step
        call is required. Histories are replaced on each call: rm_iterates
        includes initial_x, rm_residual_norms stores ||G_hat(x_k) - x_k||_2,
        and rm_step_sizes stores alpha_k. The x property stores x_{k+1} under
        iteration key k, matching online RNA.
        """
        x = np.asarray(initial_x, dtype=float).copy()
        if x.shape != (self.n,):
            raise ValueError(f"initial_x must have shape ({self.n},)")

        self._x = {}
        self.rm_iterates = [x.copy()]
        self.rm_residual_norms = []
        self.rm_step_sizes = []

        for k in range(self._max_solves):
            # Keep the raw noisy residual separate from the relaxed update.
            f = self._solve_iteration(x)
            r = f - x
            alpha = self._beta
            x_next = x + alpha * r

            self._x[k] = x_next.copy()
            self.rm_iterates.append(x_next.copy())
            self.rm_residual_norms.append(np.linalg.norm(r))
            self.rm_step_sizes.append(alpha)

            x = x_next

        return x
