"""
Tests for superoperator construction, representation, and basis truncation.
"""

import unittest
from copy import deepcopy

import numpy as np

import spinguin as sg
from spinguin._core._la import cartesian_tensor_to_spherical_tensor
from ._helpers import build_spin_system

class TestSuperoperators(unittest.TestCase):
    """
    Test superoperator generation against reference constructions.
    """

    def test_superoperator_1(self):
        """
        Test that the operator sparsity does not influence the output.
        """

        # Reset parameters to defaults.
        sg.parameters.default()

        # Create and build the example spin system.
        ss = build_spin_system(["1H", "14N"], 2)

        # Build all superoperators from the basis set using dense operators
        sg.parameters.sparse_operator = False
        sops_dense = []
        for op_def in ss.basis.basis:
            sops_dense.append(sg.superoperator(ss, op_def))

        # Clear the cache
        sg.clear_cache()

        # Build all superoperators from the basis set using sparse operators
        sg.parameters.sparse_operator = True
        sops_sparse = []
        for op_def in ss.basis.basis:
            sops_sparse.append(sg.superoperator(ss, op_def))

        # Compare the dense and sparse results.
        for sop_dense, sop_sparse in zip(sops_dense, sops_sparse):
            self.assertTrue(
                np.allclose(sop_dense.toarray(), sop_sparse.toarray())
            )

    def test_superoperator_2(self):
        """
        Test that the superoperator sparsity setting works as intended.
        """

        # Reset parameters to defaults.
        sg.parameters.default()

        # Create and build the example spin system.
        ss = build_spin_system(["1H", "14N"], 2)

        # Build dense superoperators
        sg.parameters.sparse_superoperator = False
        sops_dense = []
        for op_def in ss.basis.basis:
            sops_dense.append(sg.superoperator(ss, op_def))

        # Build sparse superoperators
        sg.parameters.sparse_superoperator = True
        sops_sparse = []
        for op_def in ss.basis.basis:
            sops_sparse.append(sg.superoperator(ss, op_def))

        # Compare the dense and sparse representations.
        for sop_dense, sop_sparse in zip(sops_dense, sops_sparse):
            self.assertTrue(
                np.allclose(sop_dense, sop_sparse.toarray())
            )

    def test_superoperator_3(self):
        """
        Test that the superoperator created using the structure coefficients
        matches the explicit matrix-algebra construction.
        """

        # Reset the parameters to defaults.
        sg.parameters.default()

        # Create and build the test spin system.
        ss = build_spin_system(["1H", "14N"], 1)

        # Test all product operators from the basis set
        for op_def_i in ss.basis.basis:

            # Start constructing left and right superoperators manually
            sop_L_ref = np.zeros((ss.basis.dim, ss.basis.dim), dtype=complex)
            sop_R_ref = np.zeros((ss.basis.dim, ss.basis.dim), dtype=complex)

            # Construct the operator in Hilbert space
            op_i = sg.operator(ss, op_def_i)

            # Loop over the operator bras
            for j in range(ss.basis.dim):

                # Construct the operator bra
                op_def_j = ss.basis.basis[j]
                op_j = sg.operator(ss, op_def_j)

                # Loop over the kets
                for k in range(ss.basis.dim):

                    # Construct the operator ket
                    op_def_k = ss.basis.basis[k]
                    op_k = sg.operator(ss, op_def_k)

                    # Calculate the matrix elements
                    norm = np.sqrt(
                        (op_j.conj().T @ op_j).trace() * \
                        (op_k.conj().T @ op_k).trace()
                    )
                    sop_L_ref[j, k] = (op_j.conj().T @ op_i @ op_k).trace()
                    sop_L_ref[j, k] = sop_L_ref[j, k] / norm
                    sop_R_ref[j, k] = (op_j.conj().T @ op_k @ op_i).trace()
                    sop_R_ref[j, k] = sop_R_ref[j, k] / norm

            # Build left and right superoperators using inbuilt function
            sop_L = sg.superoperator(ss, op_def_i, "left")
            sop_R = sg.superoperator(ss, op_def_i, "right")

            # Compare the reference and inbuilt constructions.
            self.assertTrue(np.allclose(sop_L.toarray(), sop_L_ref))
            self.assertTrue(np.allclose(sop_R.toarray(), sop_R_ref))

    def test_superoperator_4(self):
        """
        Test caching behaviour of the superoperator function when the basis
        changes.
        """

        # Reset parameters to defaults.
        sg.parameters.default()

        # Create the example spin system.
        ss = build_spin_system(["1H", "1H", "1H"], 3)

        # Define an operator to be created
        op_def = np.array([2, 0, 0])
        
        # Create the superoperator in the full basis
        Iz = sg.superoperator(ss, op_def, "comm")

        # Truncate the basis
        ss.basis.max_spin_order = 2
        ss.basis.build()

        # Create the superoperator in the truncated basis
        Iz_tr = sg.superoperator(ss, op_def, "comm")

        # Resulting shapes should be different
        self.assertNotEqual(Iz.shape, Iz_tr.shape)

    def test_superoperator_5(self):
        """
        Test creating the same superoperator from string and array inputs.
        """
        # Reset to default parameters
        sg.parameters.default()

        # Create and build the example spin system.
        ss = build_spin_system(["1H", "1H"], 2)

        # Compare string and array inputs for several superoperators.
        self.assertTrue(np.allclose(
            sg.superoperator(ss, "I(z,0)", "left").toarray(),
            sg.superoperator(ss, [2, 0], "left").toarray()
        ))
        self.assertTrue(np.allclose(
            sg.superoperator(ss, "I(z,0)", "right").toarray(),
            sg.superoperator(ss, [2, 0], "right").toarray()
        ))
        self.assertTrue(np.allclose(
            sg.superoperator(ss, "I(z,0)", "comm").toarray(),
            sg.superoperator(ss, [2, 0], "comm").toarray()
        ))
        self.assertTrue(np.allclose(
            sg.superoperator(ss, "I(z,0) + I(z,1)", "comm").toarray(),
            sg.superoperator(ss, [2, 0], "comm").toarray() + \
            sg.superoperator(ss, [0, 2], "comm").toarray()
        ))
        self.assertTrue(np.allclose(
            sg.superoperator(ss, "I(+,0) * I(-,1)", "comm").toarray(),
            -2 * sg.superoperator(ss, [1, 3], "comm").toarray()
        ))
        self.assertTrue(np.allclose(
            sg.superoperator(ss, "I(x,0) + I(x,1)", "comm").toarray(),
            (
                - 1 / np.sqrt(2) * sg.superoperator(ss, [1, 0], "comm") \
                + 1 / np.sqrt(2) * sg.superoperator(ss, [3, 0], "comm") \
                - 1 / np.sqrt(2) * sg.superoperator(ss, [0, 1], "comm") \
                + 1 / np.sqrt(2) * sg.superoperator(ss, [0, 3], "comm")
            ).toarray()
        ))

    def test_superoperator_6(self):
        """
        Test a special case in which creating a superoperator results in an
        empty matrix.
        """

        # Set default parameters
        sg.parameters.default()

        # Create a spin system and truncate the basis set
        ss = build_spin_system(["1H", "14N"], 2)
        ss.basis.truncate_by_coherence([0, 2])

        # Commutation superoperators not in the basis set should be empty
        sop = sg.superoperator(ss, [1, 2])
        self.assertTrue(np.allclose(
            sop.toarray(),
            np.zeros((ss.basis.dim, ss.basis.dim))
        ))
        
    def test_sop_T_coupled(self):
        """
        Test Cartesian and coupled-spherical constructions of a two-spin term.
        """

        # Set parameters
        sg.parameters.default()
        sg.parameters.sparse_superoperator = False

        # Create and build the example spin system.
        ss = build_spin_system(["1H", "1H"], 2)

        # Make a Cartesian interaction tensor
        A = np.array([
            [1, 2, 3],
            [4, 5, 6],
            [7, 8, 9]
        ])

        # Define the Cartesian operator labels.
        I = np.array(['x', 'y', 'z'])
        
        # Perform the Cartesian contraction explicitly.
        left = np.zeros((ss.basis.dim, ss.basis.dim), dtype=complex)
        for i in range(A.shape[0]):
            for s in range(A.shape[1]):
                left += A[i, s]*sg.superoperator(ss, f"I({I[i]},0)*I({I[s]},1)")

        # Convert the interaction tensor to spherical components.
        A = cartesian_tensor_to_spherical_tensor(A)

        # Perform the same contraction using coupled spherical tensors.
        right = np.zeros((ss.basis.dim, ss.basis.dim), dtype=complex)
        for l in range(0, 3):
            for q in range(-l, l + 1):
                right += (-1)**(q)*A[(l, q)] * sg.sop_T_coupled(ss, l, -q, 0, 1)

        # Both constructions should give the same result.
        self.assertTrue(np.allclose(left, right))

    def test_sop_to_truncated_basis(self):
        """
        Test the transformation of superoperators to a truncated basis.
        """

        # Reset to defaults
        sg.parameters.default()

        # Create a spin system with full and truncated basis sets
        ss = build_spin_system(["1H", "14N"], 2)
        ss_tr = deepcopy(ss)
        ss_tr.basis.truncate_by_coherence([-2, 0, 2])

        # Create superoperators using both basis sets
        sops_original = []
        sops_trunc_ref = []
        for op_def in ss_tr.basis.basis:
            sops_original.append(sg.superoperator(ss, op_def))
            sops_trunc_ref.append(sg.superoperator(ss_tr, op_def))

        # Truncate the basis set and the original superoperators.
        sops_trunc = ss.basis.truncate_by_coherence([-2, 0, 2], *sops_original)

        # Compare the transformed and directly rebuilt superoperators
        for sop_trunc, sop_trunc_ref in zip(sops_trunc, sops_trunc_ref):
            self.assertTrue(
                np.allclose(sop_trunc.toarray(), sop_trunc_ref.toarray())
            )

    def test_superoperator_integer_types(self):
        """
        Test that the integer type of an operator definition does not change the superoperator, and that the
        superoperator cache stores one copy of the basis.
        """

        # Reset the global settings and build a three-spin system.
        sg.parameters.default()
        ss = build_spin_system(["1H", "1H", "13C"], 3)

        # Compare operator definitions of 64-bit and 32-bit integers and a list.
        reference = sg.superoperator(ss, np.array([2, 0, 1], dtype=np.int64), "comm").toarray()
        for op_def in (np.array([2, 0, 1], dtype=np.int32), [2, 0, 1]):
            self.assertTrue(np.allclose(sg.superoperator(ss, op_def, "comm").toarray(), reference))

        # A basis set from a 32-bit array is stored as a 64-bit copy.
        basis_32 = ss.basis.basis.astype(np.int32)
        ss.basis.basis = basis_32
        self.assertEqual(ss.basis.basis.dtype, np.int64)
        self.assertTrue(basis_32.flags.writeable)
        self.assertTrue(np.allclose(sg.superoperator(ss, [2, 0, 1], "comm").toarray(), reference))

        # The stored bytes of the basis are the same object at every access.
        self.assertIs(ss.basis.basis_bytes, ss.basis.basis_bytes)
