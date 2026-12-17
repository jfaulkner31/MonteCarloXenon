"""Single-group microscopic nuclide data and material compositions.

Microscopic cross sections are in barns and material number densities are in
atoms/(barn cm). Their product is a macroscopic cross section in cm^-1, so use
cell bounds in cm with these materials. Divide densities in atoms/cm^3 by 1e24
before passing them to Material.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import copy


@dataclass
class Nuclide:
  """Microscopic data shared by materials; sigmaA includes sigmaF.

  Number densities belong to Material, allowing the same Nuclide to appear
  at different concentrations in different cells. nubar is dimensionless.
  """

  name: str
  sigmaA: float
  sigmaF: float
  sigmaT: float
  nubar: float
  kappa: float

  def __post_init__(self):
    self.validate()

  @property
  def sigmaTotal(self):
    """Alias for sigmaT, matching the original solver terminology."""
    return self.sigmaT

  @sigmaTotal.setter
  def sigmaTotal(self, value):
    self.sigmaT = value

  def validate(self):
    if not isinstance(self.name, str) or not self.name.strip():
      raise ValueError("Nuclide.name must be a nonempty string")
    for name in ("sigmaA", "sigmaF", "sigmaT", "nubar"):
      value = np.asarray(getattr(self, name), dtype=float)
      if value.ndim != 0 or not np.isfinite(value) or value < 0:
        raise ValueError(f"Nuclide.{name} must be a finite, nonnegative scalar")
      setattr(self, name, float(value))
    if not self.sigmaF <= self.sigmaA <= self.sigmaT:
      raise ValueError("Require sigmaF <= sigmaA <= sigmaT for each nuclide")


@dataclass
class Material:
  """Nuclides and matching number densities in atoms/(barn cm).

  The lists must have the same length. An empty composition represents void.
  Edit number_densities before solving again to change a material composition.
  A material assigned to multiple cells is shared: edits affect all of them.
  Separate Material objects can share Nuclide objects while keeping independent
  number densities.
  """

  nuclides: list[Nuclide]
  
  number_densities: np.ndarray
  A: np.ndarray
  L: np.ndarray
  name: str = ""
  volume: float = None # volume in cm since this is 1D

  def __post_init__(self):
    self.A = copy.deepcopy(self.A)
    self.nuclides = list(self.nuclides)
    self.nuclides = copy.deepcopy(self.nuclides)
    self.number_densities = np.array(copy.deepcopy(self.number_densities), dtype=float)

    self._nuc_dict = {} # dict[nuc.name] -> idx in self.number_densities
    for idx, nuc in enumerate(self.nuclides):
      self._nuc_dict[nuc.name] = idx
    self.validate()

  def validate(self):
    densities = np.asarray(self.number_densities, dtype=float)
    if (densities.shape != (len(self.nuclides),)
        or not np.all(np.isfinite(densities)) or np.any(densities < 0)):
      raise ValueError("number_densities must contain one finite, nonnegative "
                       "value per nuclide, in atoms/(barn cm)")
    size = len(densities)
    assert self.A.shape == (size, size), "A must have one row and column per number density"
    for nuclide in self.nuclides:
      if not isinstance(nuclide, Nuclide):
        raise TypeError("Material.nuclides must contain Nuclide objects")
      nuclide.validate()
    self.number_densities = densities

  def set_volume(self, volume: float):
    self.volume = volume

  def get_nuclide(self, name: float):
    return self.number_densities[self._nuc_dict[name]]

  def macroscopic_cross_sections(self):
    """Return macroscopic sigmaA, sigmaF, sigmaTotal and effective nubar.

    Sigma_r = sum_i N_i * sigma_r,i and
    nubar = sum_i N_i * nubar_i * sigmaF_i / SigmaF.
    Nonfissioning materials use nubar=0, including voids.
    """
    self.validate()
    data = {
      key: float(sum(density * getattr(nuclide, key)
                     for density, nuclide in zip(self.number_densities, self.nuclides)))
      for key in ("sigmaA", "sigmaF", "sigmaTotal")
    }
    production = float(sum(density * nuclide.nubar * nuclide.sigmaF
                           for density, nuclide in zip(self.number_densities, self.nuclides)))
    data["nubar"] = production / data["sigmaF"] if data["sigmaF"] > 0 else 0.0
    if not np.isfinite(production) or not all(np.isfinite(value) for value in data.values()):
      raise ValueError("Material macroscopic cross sections must be finite")
    return data
