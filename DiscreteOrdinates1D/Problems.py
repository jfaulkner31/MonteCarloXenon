from DiscreteOrdinates1D.Sn import Material, Nuclide, SnSolver, SnResult
import numpy as np
import matplotlib.pyplot as plt
from CRAM import Depleter, CoupledDepleter

"""
Problem class
This class is for designing and setting up problems.
It does not contain algorithms.
"""
class Problem:
  def __init__(self):
    self.flux: dict[int|float: np.ndarray] = None
    
  def set_flux(self, flux: dict[int|float: np.ndarray]):
    self.flux = flux

class DensmoreProblem(Problem):
  """
  The densmore problem setup.

  "Stability Analysis of Burnup Calculations"
  """
  def __init__(self, length: float, numZ: int, quadrature: int, left: str, right: str):
    super().__init__()
    self.bounds: np.ndarray[float] = np.linspace(0, length, numZ)
    self.quadrature: int = quadrature
    self.left_bc: str = left
    self.right_bc: str = right
    self.power: float = 10000 * max(self.bounds)/300 # normalized to densmore's power

    # Nuclides - 2 nuclide system
    self.nuclides =[Nuclide("fissile", sigmaA=3000, sigmaF=3000, sigmaT=4000, nubar=2.3, kappa=200), \
                    Nuclide("absorber", sigmaA=150, sigmaF=0, sigmaT=150, nubar=0, kappa=0)]

    # Depletion matrix A for each material
    self.A = np.array([
      [-3000,  0.0], # fissile
      [ 3000, -150] # absorber
    ])

    # Decay matrix for each material
    self.L = np.array([
      [0, 0],
      [0, 0]
    ])
    
    # Materials
    self.materials = [
      Material(
        name=f"cell_{i}", nuclides=self.nuclides, A=self.A, L=self.L,
        number_densities=[0.000250, 0.000125],
      )
      for i in range(len(self.bounds) - 1)
    ]










# """
# INITIAL SETUP
# """
# # rng
# rng = np.random.default_rng(seed=42)

# # Data
# bounds = np.linspace(0, 300, 100) # cm
# quadrature_order=2
# left_bc = 'vacuum'
# right_bc = 'vacuum'
# power = 10000 * max(bounds)/300 # KW/cm2
# transport_tolerance = 1e-14

# # Nuclides - 2 nuclide system
# fissile = Nuclide("fissile", sigmaA=3000, sigmaF=3000, sigmaT=4000, nubar=2.3, kappa=200)
# absorber = Nuclide("absorber", sigmaA=150, sigmaF=0, sigmaT=150, nubar=0, kappa=0)

# # Depletion matrix A for each material
# A = np.array([
#   [-3000,  0.0], # fissile
#   [ 3000, -150] # absorber
# ])

# # Decay matrix for each material
# L = np.array([
#   [0, 0],
#   [0, 0]
# ])

# materials = [
#   Material(
#     name=f"cell_{i}", nuclides=[fissile, absorber], A=A, L=L,
#     number_densities=[0.000250, 0.000125],
#   )
#   for i in range(len(bounds) - 1)
# ]

# """
# BOS transport solution
# """
# T = SnSolver(
#   bounds=bounds, materials=materials, quadrature_order=quadrature_order,
#   left_bc=left_bc, right_bc=right_bc,
# )
# T_result = T.solve(tolerance=transport_tolerance, max_iterations=100000)
# print(T_result.k_eff, T_result.iterations)

# # Loop predictor+transport
# dt = 25 # days
# t = 0 # time (days)
# num_iterations = 100
# n = 0
# alpha = 0.3

# fluxes = {}
# abs = {}
# fis = {}

# # Setup for the loop
# mats_bos = materials
# the_flux = T_result.scalar_flux / np.sum(T_result.scalar_flux)
# fluxes[0] = the_flux

# while n < num_iterations: # t < 100:
#   print(f"Now solving n = {n} \ {num_iterations} | transport_eps = {transport_tolerance}")
#   # Now make depletion
#   D = CoupledDepleter(power=power, materials=mats_bos, 
#                       flux=the_flux)
#   D.solve(86400*dt)

#   mats_pred = D._mats_eos
#   t += dt

#   # Now do transport
#   T = SnSolver(
#     bounds=bounds, materials=mats_pred, quadrature_order=quadrature_order,
#     left_bc=left_bc, right_bc=right_bc, 
#   )
#   T_result = T.solve(tolerance=transport_tolerance, max_iterations=500000, initial_flux=the_flux)
#   new_flux = T_result.scalar_flux / np.sum(T_result.scalar_flux)
#   new_flux = rng.normal(loc=new_flux, scale=0.00*new_flux, size=len(new_flux))
#   new_flux = new_flux / np.sum(new_flux)
#   if n ==0:
#     the_flux = new_flux 
#   else:
#     alpha = 1/n
#     alpha = 0.5
#     the_flux = alpha*new_flux + (1-alpha)*the_flux
#   the_flux = the_flux / np.sum(the_flux)
#   fluxes[t] = the_flux

#   # Now make corrector
#   D = CoupledDepleter(power=power, materials=D._materials, 
#                       flux=the_flux)
#   D.solve(86400*dt)
#   # mats_bos = D._mats_eos # comment out to get SI scheme
#   n+=1
