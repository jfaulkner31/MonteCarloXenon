"""Check manual/material equivalence and density-weighted neutron production."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from DiscreteOrdinates1D.Sn import Material, Nuclide, SnSolver


class TestMaterialInputs(unittest.TestCase):
  def setUp(self):
    self.fuel_a = Nuclide("fuel_a", sigmaA=10, sigmaF=8, sigmaT=14, nubar=2)
    self.fuel_b = Nuclide("fuel_b", sigmaA=20, sigmaF=12, sigmaT=26, nubar=3)
    self.moderator = Nuclide("moderator", sigmaA=1, sigmaF=0, sigmaT=5, nubar=0)
    self.nuclides = [self.fuel_a, self.fuel_b, self.moderator]
    self.materials = [Material(self.nuclides, [0.02, 0.01, 0.04], name="left"),
                      Material(self.nuclides, [0.01, 0.03, 0.02], name="right")]
    # Independently calculated macroscopic data, including fission-weighted nu.
    self.macros = dict(sigmaA=[0.44, 0.72], sigmaF=[0.28, 0.44],
                       sigmaTotal=[0.74, 1.02], nubar=[0.68 / 0.28, 1.24 / 0.44])
    self.settings = dict(bounds=[0, 0.5, 2], quadrature_order=8,
                         left_bc="reflective", right_bc="vacuum")

  def assert_same_solution(self, first, second):
    assert_allclose(first.k_eff, second.k_eff, rtol=1e-11)
    assert_allclose(first.scalar_flux, second.scalar_flux, rtol=1e-10)
    assert_allclose(first.angular_flux, second.angular_flux, rtol=1e-10)
    assert_allclose(first.edge_angular_flux, second.edge_angular_flux, rtol=1e-10)

  def test_dictionary_and_total_alias_preserve_manual_and_positional_inputs(self):
    reference = SnSolver(**self.settings, **self.macros).solve(tolerance=1e-11)
    for total_key in ("sigmaTotal", "sigmaT"):
      xs = dict(self.macros)
      xs[total_key] = xs.pop("sigmaTotal")
      with self.subTest(total_key=total_key):
        dictionary = SnSolver(**self.settings, cross_sections=xs).solve(tolerance=1e-11)
        unpacked = SnSolver(**self.settings, **xs).solve(tolerance=1e-11)
        self.assert_same_solution(reference, dictionary)
        self.assert_same_solution(reference, unpacked)
        self.assertIn(total_key, xs)  # Constructor must not mutate the mapping.
    positional = SnSolver([0, 0.5, 2], self.macros["sigmaA"], self.macros["sigmaF"],
                          self.macros["sigmaTotal"], self.macros["nubar"],
                          8, "reflective", "vacuum").solve(tolerance=1e-11)
    self.assert_same_solution(reference, positional)

  def test_material_cells_match_independent_heterogeneous_macroscopic_solution(self):
    solver = SnSolver(**self.settings, materials=self.materials)
    self.assertEqual(len(solver.cells), 2)
    for i, cell in enumerate(solver.cells):
      self.assertIs(cell.material, self.materials[i])
      for key, values in self.macros.items():
        assert_allclose(getattr(cell, key), values[i])
    assert_allclose([cell.nuSigmaF for cell in solver.cells], [0.68, 1.24])
    result = solver.solve(tolerance=1e-11)
    reference = SnSolver(**self.settings, **self.macros).solve(tolerance=1e-11)
    self.assert_same_solution(reference, result)

  def test_reflected_mixture_has_analytic_k_and_refreshes_nuclide_data(self):
    material = self.materials[0]
    solver = SnSolver(bounds=[0, 0.5, 2], materials=[material, material],
                      left_bc="reflective", right_bc="reflective")
    result = solver.solve(tolerance=1e-11)
    assert_allclose(result.k_eff, 0.68 / 0.44, rtol=1e-11)
    assert_allclose(result.scalar_flux, 0.5, atol=1e-11)
    self.fuel_a.nubar = 2.5
    updated = solver.solve(tolerance=1e-11)
    assert_allclose(updated.k_eff, 0.76 / 0.44, rtol=1e-11)
    assert_allclose([cell.nuSigmaF for cell in solver.cells], [0.76, 0.76])

  def test_depletion_density_updates_refresh_only_the_assigned_material(self):
    solver = SnSolver(**self.settings, materials=self.materials)
    first = solver.solve(tolerance=1e-11)
    self.materials[0].number_densities[0] = 0.04
    expected = dict(sigmaA=[0.64, 0.72], sigmaF=[0.44, 0.44],
                    sigmaTotal=[1.02, 1.02], nubar=[1.0 / 0.44, 1.24 / 0.44])
    result = solver.solve(tolerance=1e-11)
    reference = SnSolver(**self.settings, cross_sections=expected).solve(tolerance=1e-11)
    self.assert_same_solution(result, reference)
    self.assertGreater(abs(first.k_eff - result.k_eff), 1e-4)
    assert_allclose(self.materials[1].number_densities, [0.01, 0.03, 0.02])

  def test_void_and_nonfissioning_materials(self):
    void = Material([], [])
    for material in (void, Material([self.fuel_a], [0])):
      self.assertEqual(material.macroscopic_cross_sections(),
                       dict(sigmaA=0, sigmaF=0, sigmaTotal=0, nubar=0))
    absorber = Material([self.moderator], [0.1])
    self.assertEqual(absorber.macroscopic_cross_sections()["nubar"], 0)
    solver = SnSolver(bounds=[0, 0.5, 1, 2],
                      materials=[self.materials[0], void, absorber])
    reference = SnSolver(bounds=[0, 0.5, 1, 2], sigmaA=[0.44, 0, 0.1],
                         sigmaF=[0.28, 0, 0], sigmaTotal=[0.74, 0, 0.5],
                         nubar=[0.68 / 0.28, 0, 0])
    self.assert_same_solution(solver.solve(tolerance=1e-11),
                             reference.solve(tolerance=1e-11))

  def test_input_modes_are_exclusive_and_cell_counts_are_checked(self):
    for kwargs in (
        {}, dict(materials=self.materials[:1]), dict(materials=self.materials * 2),
        dict(materials=self.materials, cross_sections=self.macros),
        dict(materials=self.materials, sigmaA=1),
        dict(cross_sections=self.macros, sigmaT=1),
        dict(cross_sections={"sigmaA": [1, 1]}),
        dict(cross_sections={**self.macros, "sigmaT": [0.74, 1.02]}),
        dict(cross_sections={**self.macros, "sigamA": [1, 1]}),
        dict(cross_sections={**self.macros, "sigmaF": [0.1]}),
        dict(cross_sections={**self.macros, "sigmaA": None}),
        dict(sigmaA=1, sigmaF=0.5, sigmaT=2, sigmaTotal=2, nubar=2),
    ):
      with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
        SnSolver(**self.settings, **kwargs)
    with self.assertRaises(TypeError):
      SnSolver(**self.settings, materials=[self.materials[0], None])
    with self.assertRaises(TypeError):
      SnSolver(**self.settings, cross_sections=[1, 2])

  def test_invalid_nuclide_and_composition_data(self):
    for data in (dict(sigmaA=-1, sigmaF=0, sigmaT=1, nubar=0),
                 dict(sigmaA=1, sigmaF=2, sigmaT=3, nubar=2),
                 dict(sigmaA=1, sigmaF=0, sigmaT=0.5, nubar=0),
                 dict(sigmaA=[1, 2], sigmaF=0, sigmaT=3, nubar=0),
                 dict(sigmaA=1, sigmaF=0, sigmaT=1, nubar=np.nan)):
      with self.subTest(data=data), self.assertRaises(ValueError):
        Nuclide("invalid", **data)
    for densities in ([], [-1], [np.nan], [np.inf], [[0.1]], [0.1, 0.2]):
      with self.subTest(densities=densities), self.assertRaises(ValueError):
        Material([self.fuel_a], densities)
    with self.assertRaises(TypeError):
      Material(["fuel_a"], [0.1])
    solver = SnSolver(**self.settings, materials=self.materials)
    solver.solve()
    self.materials[0].number_densities[0] = -1
    with self.assertRaises(ValueError):
      solver.solve()
    self.assertIsNone(solver.result)


if __name__ == "__main__":
  unittest.main()
