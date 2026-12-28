#!/usr/bin/env python
# CiderPress: Machine-learning based density functional theory calculations
# Copyright (C) 2024 The President and Fellows of Harvard College
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>
#
# Author: Kyle Bystrom <kylebystrom@gmail.com>
#

import unittest

import numpy as np
from ase.build import bulk
from ase.calculators.fd import calculate_numerical_stress
from ase.parallel import parprint
from gpaw import PW, FermiDirac
from gpaw.mpi import world

from ciderpress.gpaw.new_calculator import GPAW_VERSION_26, CiderGPAW

USE_STORED_REF = False


def _run_pw_si_stress(xc, use_pp=False, s_numerical=None):
    # This is based on a test from GPAW
    k = 3
    m = [2.2]
    si = bulk("Fe")
    si.set_initial_magnetic_moments(m)
    si.calc = CiderGPAW(
        mode=PW(800),
        h=0.15,
        occupations=FermiDirac(width=0.1),
        xc=xc,
        kpts=(k, k, k),
        convergence={"energy": 1e-8},
        parallel={
            "distribute_density": True,
            "domain": min(2, world.size),
            "augment_grids": True,
        },
        txt="fe.txt",
    )

    si.set_cell(
        np.dot(si.cell, [[1.02, 0, 0.03], [0, 0.99, -0.02], [0.2, -0.01, 1.03]]),
        scale_atoms=True,
    )
    si.get_potential_energy()

    # Trigger nasty bug (fixed in !486):
    si.calc.wfs.pt.blocksize = si.calc.wfs.pd.maxmyng - 1
    s_analytical = si.get_stress()
    if s_numerical is None:
        s_numerical = calculate_numerical_stress(si, eps=1e-5, voigt=True)
    s_err = s_numerical - s_analytical

    parprint("Analytical stress:\n", s_analytical)
    parprint("Numerical stress:\n", s_numerical)
    parprint("Error in stress:\n", s_err)
    assert np.all(abs(s_err) < 1e-4)


def run_pw_si_stress(xc, use_pp=False, s_numerical=None):
    with np.errstate(all="ignore"):
        _run_pw_si_stress(xc, use_pp=use_pp, s_numerical=s_numerical)


def get_xc(fname, use_paw=True):
    return dict(
        name="CIDER", model=fname, xmix=0.25, pasdw_ovlp_fit=True, use_paw=use_paw
    )


class TestStress(unittest.TestCase):
    def test_nl_mgga(self):
        if not GPAW_VERSION_26:
            self.skipTest("Test is only for GPAW >= 26")

        xc = get_xc("CIDER23X_NL_MGGA_DTR")
        if USE_STORED_REF:
            # Finite-difference stress evaluated with a 1e-5 strain.  Larger
            # strains can change the finite plane-wave basis, while smaller
            # strains amplify SCF noise for this deliberately difficult case.
            s_numerical = np.array(
                [
                    -0.03557846,
                    -0.11934893,
                    -0.09735346,
                    -0.03266179,
                    0.20297628,
                    0.01854821,
                ]
            )
            run_pw_si_stress(xc, s_numerical=s_numerical)
        else:
            run_pw_si_stress(xc, s_numerical=None)


if __name__ == "__main__":
    unittest.main()
