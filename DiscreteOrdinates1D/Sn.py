"""Single-group, one-dimensional slab S_N k-eigenvalue solver.

Scattering and fission emission are isotropic. Manually supplied cross sections
are macroscopic (inverse length); sigmaA includes fission absorption, and nubar
is dimensionless. Use the same length unit for cross sections and cell bounds.
Alternatively, supply one Material per cell, containing microscopic nuclide
cross sections in barns and number densities in atoms/(barn cm); bounds are
then in cm. Material and Nuclide are also importable from this module.

Gauss-Legendre quadrature integrates over -1 <= mu <= 1 with weights summing to
two. Step characteristics integrates transport exactly within each cell for a
constant isotropic source. A sparse solve handles scattering and reflection,
while power iteration converges the fission source and k-effective.

Example
-------
>>> solver = SnSolver(
...     bounds=[0, 1, 2, 3, 4],
...     sigmaA=0.2, sigmaF=0.1, sigmaTotal=1.0, nubar=2.4,
...     quadrature_order=8, left_bc="reflective", right_bc="reflective",
... )
>>> result = solver.solve(tolerance=1e-10)
>>> round(result.k_eff, 8)
1.2

Each cross-section input may be a scalar or a one-dimensional array with one
entry per cell, either as separate arguments or in cross_sections={...}.
The name sigmaT is an alias for sigmaTotal. For manually specified cells,
update solver.cells[i].sigmaA, sigmaF, sigmaTotal, and/or nubar before solving
again. For material cells, update cell.material.number_densities or its nuclide
data; macroscopic data are regenerated at each solve. No transport matrix is
reused between solves. Returned fluxes satisfy integral(phi dx) = 1; apply a
separate power normalization when computing physical reaction rates.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Integral
from typing import Optional

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from DiscreteOrdinates1D.Materials import Material, Nuclide


@dataclass
class Cell:
  """One spatial interval, its material data, and its latest solved flux.

  ``scalar_flux`` and ``angular_flux`` are cell averages. Angular entries use
  the solver's increasing-mu quadrature order. They are None until a solve
  converges. Material data may be edited before the next solve.
  If material is supplied, its composition determines the macroscopic fields
  at construction and each solve, replacing any manual values in these fields.
  """

  left: float
  right: float
  sigmaA: float
  sigmaF: float
  sigmaTotal: float
  nubar: float
  material: Optional[Material] = None
  scalar_flux: Optional[float] = field(default=None, init=False)
  angular_flux: Optional[np.ndarray] = field(default=None, init=False, repr=False)

  def __post_init__(self):
    self.set_volume()
    self.validate()
    
  @property
  def width(self):
    return self.right - self.left

  @property
  def center(self):
    return self.left + 0.5 * self.width

  @property
  def sigmaS(self):
    return self.sigmaTotal - self.sigmaA

  @property
  def nuSigmaF(self):
    return self.nubar * self.sigmaF

  def set_volume(self):
    if self.material is not None:
      self.material.set_volume(volume=self.width)

  def validate(self):
    if self.material is not None:
      if not isinstance(self.material, Material):
        raise TypeError("Cell.material must be a Material object")
      for name, value in self.material.macroscopic_cross_sections().items():
        setattr(self, name, value)
    for name in ("left", "right", "sigmaA", "sigmaF", "sigmaTotal", "nubar"):
      value = np.asarray(getattr(self, name), dtype=float)
      if value.ndim != 0 or not np.isfinite(value):
        raise ValueError(f"Cell.{name} must be a finite scalar")
      setattr(self, name, float(value))
    if self.right <= self.left:
      raise ValueError("Each cell must have right > left")
    if min(self.sigmaA, self.sigmaF, self.sigmaTotal, self.nubar) < 0:
      raise ValueError("Cross sections and nubar must be nonnegative")
    if not self.sigmaF <= self.sigmaA <= self.sigmaTotal:
      raise ValueError("Require sigmaF <= sigmaA <= sigmaTotal in each cell")


@dataclass
class SnResult:
  """Converged eigenpair, with all fluxes normalized by integral(phi dx) = 1.

  scalar_flux has shape (number of cells,). angular_flux contains cell
  averages with shape (quadrature_order, number of cells); edge_angular_flux
  has shape (quadrature_order, number of cells + 1).
  """

  k_eff: float
  scalar_flux: np.ndarray
  angular_flux: np.ndarray
  edge_angular_flux: np.ndarray
  iterations: int
  k_error: float
  flux_error: float

  def get_normalized_flux(self, factor: float = 1.0):
    return self.scalar_flux * factor / np.sum(self.scalar_flux)


class SnSolver:
  """Solve mu*d(psi)/dx + Sigma_t*psi = (Sigma_s + nu*Sigma_f/k)*phi/2.

  Parameters
  ----------
  bounds : array_like
    Strictly increasing cell edges. N+1 bounds create N Cell objects;
    nonuniform widths are supported.
  sigmaA, sigmaF, sigmaTotal, nubar : float or array_like
    Manual macroscopic data, constant or one value per cell. The original
    positional and keyword calls remain supported; sigmaT aliases sigmaTotal.
  cross_sections : mapping, optional
    Alternative to the individual arguments: keys sigmaA, sigmaF, sigmaTotal
    (or sigmaT), and nubar, with scalar or per-cell values.
  materials : sequence of Material, optional
    Alternative to manual cross sections. Exactly len(bounds)-1 materials,
    in cell order. Cells retain references to their materials and refresh
    macroscopic cross sections from them on every solve. Bounds are in cm.
  quadrature_order : int
    Positive even S_N order (number of Gauss-Legendre directions).
  left_bc, right_bc : {"vacuum", "reflective"}
    Independently selected boundary conditions. Vacuum sets incoming
    angular flux to zero; reflection equates opposite angular directions.
  """

  def __init__(self, bounds, sigmaA=None, sigmaF=None, sigmaTotal=None, nubar=None,
               quadrature_order=8, left_bc="vacuum", right_bc="vacuum", *,
               cross_sections=None, materials=None, sigmaT=None):
    edges = np.asarray(bounds, dtype=float)
    if (edges.ndim != 1 or edges.size < 2 or not np.all(np.isfinite(edges))
        or not np.all(np.diff(edges) > 0)):
      raise ValueError("bounds must be finite, strictly increasing cell edges")
    if (isinstance(quadrature_order, bool)
        or not isinstance(quadrature_order, Integral)
        or quadrature_order < 2 or quadrature_order % 2):
      raise ValueError("quadrature_order must be an even integer >= 2")
    for name, bc in (("left_bc", left_bc), ("right_bc", right_bc)):
      if bc not in ("vacuum", "reflective"):
        raise ValueError(f'{name} must be "vacuum" or "reflective"')

    self.quadrature_order = int(quadrature_order)
    self.mu, self.weights = leggauss(self.quadrature_order)
    self.left_bc, self.right_bc = left_bc, right_bc
    count = edges.size - 1
    individual = any(value is not None for value in
                     (sigmaA, sigmaF, sigmaTotal, nubar, sigmaT))
    if sum((individual, cross_sections is not None, materials is not None)) != 1:
      raise ValueError("Supply exactly one of individual cross sections, "
                       "cross_sections, or materials")
    if materials is not None:
      material_list = list(materials)
      if len(material_list) != count:
        raise ValueError(f"materials must contain exactly {count} entries "
                         "(len(bounds) - 1), one per cell")
      if not all(isinstance(material, Material) for material in material_list):
        raise TypeError("materials must contain Material objects")
      self.cells = [Cell(edges[i], edges[i + 1], 0.0, 0.0, 0.0, 0.0, material)
                    for i, material in enumerate(material_list)]
    else:
      if cross_sections is not None:
        if not isinstance(cross_sections, Mapping):
          raise TypeError("cross_sections must be a dictionary of cross-section values")
        values = dict(cross_sections)
      else:
        values = {name: value for name, value in (
          ("sigmaA", sigmaA), ("sigmaF", sigmaF), ("sigmaTotal", sigmaTotal),
          ("nubar", nubar), ("sigmaT", sigmaT),
        ) if value is not None}
      if "sigmaT" in values:
        if "sigmaTotal" in values:
          raise ValueError("Supply sigmaT or sigmaTotal, not both")
        values["sigmaTotal"] = values.pop("sigmaT")
      required = {"sigmaA", "sigmaF", "sigmaTotal", "nubar"}
      if set(values) != required or any(value is None for value in values.values()):
        raise ValueError("Cross sections require exactly sigmaA, sigmaF, "
                         "sigmaTotal (or sigmaT), and nubar")
      data = {name: self._cell_values(value, count, name)
              for name, value in values.items()}
      self.cells = [Cell(edges[i], edges[i + 1], **{name: value[i]
                      for name, value in data.items()}) for i in range(count)]
    self.result = None

  @property
  def bounds(self):
    return np.array([self.cells[0].left] + [cell.right for cell in self.cells])

  @property
  def widths(self):
    return np.array([cell.width for cell in self.cells])

  @property
  def centers(self):
    return np.array([cell.center for cell in self.cells])

  @staticmethod
  def _cell_values(value, count, name):
    values = np.asarray(value, dtype=float)
    if values.ndim == 0:
      values = np.full(count, float(values))
    if values.shape != (count,) or not np.all(np.isfinite(values)):
      raise ValueError(f"{name} must be finite and scalar or have shape ({count},)")
    if np.any(values < 0):
      raise ValueError(f"{name} must be nonnegative")
    return values.copy()

  def _characteristics(self, sigma_total, widths):
    """psi_out = t*psi_in + b*q; psi_average = h*psi_in + g*q."""
    path = widths[None, :] / np.abs(self.mu[:, None])
    tau = sigma_total[None, :] * path
    transmission = np.exp(-tau)
    h, g = np.empty_like(tau), np.empty_like(tau)
    small = tau < 1e-4
    u = tau[small]
    # Taylor limits avoid cancellation and also permit cells with Sigma_t=0.
    h[small] = 1 - u / 2 + u**2 / 6 - u**3 / 24 + u**4 / 120
    g[small] = path[small] * (0.5 - u / 6 + u**2 / 24 - u**3 / 120
                              + u**4 / 720)
    h[~small] = -np.expm1(-tau[~small]) / tau[~small]
    g[~small] = path[~small] * (1 - h[~small]) / tau[~small]
    return transmission, path * h, h, g

  def _transport_operator(self, sigma_s, coefficients):
    """Factor the scattering/streaming system, including boundary reflection.

    Unknowns are N scalar cell fluxes followed by M*N outgoing angular
    fluxes (angle-major). Summing the characteristic cell averages with
    quadrature weights supplies the N scalar equations.
    """
    transmission, b, h, g = coefficients
    count, order = len(self.cells), self.quadrature_order
    rows, cols, entries = [], [], []

    def add(row, column, value):
      rows.append(row)
      cols.append(column)
      entries.append(value)

    source_average = self.weights @ g
    for i in range(count):
      add(i, i, 1 - 0.5 * source_average[i] * sigma_s[i])
    for m, mu in enumerate(self.mu):
      for i in range(count):
        outgoing = count + m * count + i
        add(outgoing, outgoing, 1.0)
        add(outgoing, i, -0.5 * b[m, i] * sigma_s[i])
        neighbor = i - 1 if mu > 0 else i + 1
        if 0 <= neighbor < count:
          incoming = count + m * count + neighbor
        elif (self.left_bc if mu > 0 else self.right_bc) == "reflective":
          incoming = count + (order - 1 - m) * count + i
        else:
          continue  # Zero incoming flux at a vacuum boundary.
        add(outgoing, incoming, -transmission[m, i])
        add(i, incoming, -self.weights[m] * h[m, i])

    size = count * (order + 1)
    matrix = coo_matrix((entries, (rows, cols)), shape=(size, size)).tocsc()
    return splu(matrix), source_average

  def _edge_flux(self, outgoing):
    edges = np.zeros((self.quadrature_order, len(self.cells) + 1))
    positive = self.mu > 0
    edges[positive, 1:] = outgoing[positive]
    edges[~positive, :-1] = outgoing[~positive]
    if self.left_bc == "reflective":
      edges[positive, 0] = edges[::-1, 0][positive]
    if self.right_bc == "reflective":
      edges[~positive, -1] = edges[::-1, -1][~positive]
    return edges

  def solve(self, tolerance=1e-8, max_iterations=10000,
            initial_flux=None, initial_k=1.0):
    """Return an SnResult after both k and flux shape converge.

    Both relative changes must be below tolerance: abs(k_new-k_old)/k_new
    and max(abs(phi_new-phi_old))/max(abs(phi_new)). During iteration flux
    shapes have unit integrated neutron production. An optional initial
    flux must be nonnegative and produce a nonzero fission source.
    This tolerance controls iteration error, not spatial/angular error;
    refine bounds and quadrature_order separately to assess those errors.

    Raises RuntimeError if max_iterations is reached; no unconverged result
    is returned. Each call reads current material data from self.cells.
    """
    if not np.isscalar(tolerance) or not np.isfinite(tolerance) or tolerance <= 0:
      raise ValueError("tolerance must be finite and positive")
    if (isinstance(max_iterations, bool) or not isinstance(max_iterations, Integral)
        or max_iterations < 1):
      raise ValueError("max_iterations must be a positive integer")
    if not np.isscalar(initial_k) or not np.isfinite(initial_k) or initial_k <= 0:
      raise ValueError("initial_k must be finite and positive")
    self.result = None
    if not self.cells:
      raise ValueError("At least one cell is required")
    for i, cell in enumerate(self.cells):
      cell.scalar_flux, cell.angular_flux = None, None
      cell.validate()
      if i and self.cells[i - 1].right != cell.left:
        raise ValueError("Cells must be contiguous and ordered from left to right")

    count = len(self.cells)
    widths = self.widths
    sigma_total = np.array([cell.sigmaTotal for cell in self.cells])
    sigma_s = np.array([cell.sigmaS for cell in self.cells])
    nu_sigma_f = np.array([cell.nuSigmaF for cell in self.cells])
    if not np.any(nu_sigma_f > 0):
      raise ValueError("A k-eigenvalue solve requires a nonzero fission source")
    phi = (np.ones(count) if initial_flux is None else
           self._cell_values(initial_flux, count, "initial_flux"))
    production = np.dot(widths, nu_sigma_f * phi)
    if production <= 0 or not np.isfinite(production):
      raise ValueError("initial_flux must produce a finite, positive fission source")
    phi /= production
    k = float(initial_k)
    coefficients = self._characteristics(sigma_total, widths)
    _, b, h, g = coefficients
    transport, source_average = self._transport_operator(sigma_s, coefficients)

    for iteration in range(1, max_iterations + 1):
      fission_source = nu_sigma_f * phi / k
      rhs = np.concatenate((0.5 * source_average * fission_source,
                            (0.5 * b * fission_source).ravel()))
      solution = transport.solve(rhs)
      production = np.dot(widths, nu_sigma_f * solution[:count])
      if (production <= 0 or not np.isfinite(production)
          or not np.all(np.isfinite(solution))):
        raise RuntimeError("Transport solve produced an invalid fission source")
      new_k = k * production
      if new_k <= 0 or not np.isfinite(new_k):
        raise RuntimeError("Transport solve produced an invalid eigenvalue")
      solution /= production
      new_phi = solution[:count]
      k_error = abs(new_k - k) / new_k
      flux_error = np.max(np.abs(new_phi - phi)) / np.max(np.abs(new_phi))

      if k_error < tolerance and flux_error < tolerance:
        outgoing = solution[count:].reshape(self.quadrature_order, count)
        edge_flux = self._edge_flux(outgoing)
        incoming = np.where(self.mu[:, None] > 0,
                            edge_flux[:, :-1], edge_flux[:, 1:])
        # Retain the actual last RHS so angular/scalar moments agree.
        q = 0.5 * (sigma_s * new_phi + fission_source / production)
        angular_flux = h * incoming + g * q
        normalization = np.dot(widths, new_phi)
        result = SnResult(
          k_eff=float(new_k), scalar_flux=new_phi / normalization,
          angular_flux=angular_flux / normalization,
          edge_angular_flux=edge_flux / normalization,
          iterations=iteration, k_error=float(k_error),
          flux_error=float(flux_error),
        )
        for i, cell in enumerate(self.cells):
          cell.scalar_flux = float(result.scalar_flux[i])
          cell.angular_flux = result.angular_flux[:, i].copy()
        self.result = result
        return result
      phi, k = new_phi, new_k

    raise RuntimeError(
      f"S_N eigenvalue iteration did not converge after {max_iterations} iterations "
      f"(relative k change={k_error:.3e}, flux change={flux_error:.3e}, "
      f"tolerance={tolerance:.3e})"
    )
