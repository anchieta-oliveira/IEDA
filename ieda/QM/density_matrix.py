# Imports
###############################################################################
import numpy as np
from ieda.QM.MO import MIN_OCCUPATION
##############################################################################

# License
###############################################################################
'''
IEDA
Authors: José de Anchieta de Oliveira Filho
[The Federal University of Rio de Janeiro]
Carlos Chagas Filho Institute of Biophysics
Laboratory for Molecular Modeling and Dynamics
Av. Carlos Chagas Filho 373 - CCS - bloco G1-19,
Cidade Universitária - Rio de Janeiro, RJ, CEP: 21941-902
E-mail address: anchieta.oliveira@biof.ufrj.br
This project is licensed under the MIT License.
'''

# Classes
###############################################################################
class DensityMatrix:
  def __init__(self, title="", lower_half_triangle:list = [], liner:list = [], matrix:list = []):
    self.title:str = ""
    self.lower_half_triangle = lower_half_triangle
    self.liner = liner
    self.matrix = matrix


  def make_density(self, MOs:list, nelec:int=None) -> np.ndarray:
    """
    Density matrix P[mu,nu] = sum_i n_i c_i[mu] c_i[nu] over the MOs with occupation
    n_i > 1e-8 electrons, of both spins, so that sum(P * S) is the number of electrons.

    Returns a float64 (n_ao, n_ao) array. nelec is optional: if given and it differs
    from sum(n_i), ValueError is raised.
    """
    occupations = np.array([mo.occupation for mo in MOs], dtype=np.float64)
    selected = np.flatnonzero(occupations > MIN_OCCUPATION)
    if selected.size == 0:
      raise ValueError("No molecular orbital with occupation greater than zero.")
    occupations = occupations[selected]
    total = occupations.sum()
    if nelec is not None and abs(total - nelec) > 1e-6 * total:
      raise ValueError(f"nelec = {nelec}, but the occupations of the MOs sum to {total:.6f}.")
    c_mos = np.array([MOs[i].coefficients for i in selected], dtype=np.float64)
    return (c_mos * occupations[:, np.newaxis]).T @ c_mos


  def read_from_multiwfn(self, path:str) -> list:
    with open(path, "r") as file:
      lines = file.readlines()
    matrix = []
    matrix_lin = []
    num_col = 0
    for line in lines:
      line_split = line.split()
      if "*" in line:
         pass
      elif "\n" == line:
        break
      elif line[:6] == "      ":
        num_col = int(len(line_split))
        init_col = int(line_split[0])
        for n in range(num_col):
          matrix.append([])
        
      else:
        for id_col, v_col in enumerate(line_split[1:]):
          matrix[init_col+id_col-1].append(float(v_col))
          matrix_lin.append(float(v_col))
    self.liner = matrix_lin
    self.lower_half_triangle = matrix    
    return matrix
           
           
      

      


