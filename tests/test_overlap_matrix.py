import os
import math
import numpy as np
import pytest
from ieda.QM.molden import Molden
from ieda.QM.overlap_matrix import OverlapMatrix

BENCH_2LUF = os.path.join(os.path.dirname(__file__), "..", "benchmarks", "2LUF", "xTB")


class TestOverlapMatrix:
    def test_default_creation(self):
        sm = OverlapMatrix()
        assert sm.title == ""
        assert sm.lower_half_triangle == []
        assert sm.matrix == []

    def test_empty_matrix(self):
        sm = OverlapMatrix(matrix=[])
        assert sm.matrix == []

    def test_normalization_factor(self):
        from ieda.QM.overlap_matrix import normalization_factor
        n = normalization_factor(1.0, 0, 0, 0)
        assert n > 0
        expected = (2.0 / math.pi) ** 0.75
        assert abs(n - expected) < 1e-10

    def test_boys_function_small_x(self):
        from ieda.QM.overlap_matrix import boys_function
        b = boys_function(0, 1e-10)
        assert abs(b - 1.0) < 1e-6

    def test_boys_function_large_x(self):
        from ieda.QM.overlap_matrix import boys_function
        b = boys_function(0, 2.0)
        assert b > 0

    def test_generate_angular_momentum(self):
        from ieda.QM.overlap_matrix import generate_angular_momentum
        result = generate_angular_momentum(2)
        assert len(result) >= 1

    def test_read_from_multiwfn(self):
        content = "     1\n 1  0.5\n     2\n 1  0.1\n 2  0.2\n"
        path = "/tmp/_test_intmat.txt"
        with open(path, "w") as f:
            f.write(content)
        sm = OverlapMatrix()
        try:
            result = sm.read_from_multiwfn(path)
            expected = [[0.5, 0.1],
                        [0.1, 0.2]]
            assert np.allclose(result, expected)
        finally:
            os.unlink(path)

    def test_read_from_multiwfn_block_columns(self, tmp_path):
        # Multiwfn layout: lower triangle, up to 5 columns per block, then other data.
        n = 7
        expected = np.eye(n)
        for r in range(n):
            for c in range(r):
                expected[r, c] = expected[c, r] = (10 * (r + 1) + (c + 1)) / 1000
        lines = [" ****************************** Overlap matrix ******************************"]
        for first in range(0, n, 5):
            cols = range(first, min(first + 5, n))
            lines.append("".join(f"{c + 1:14d}" for c in cols) + "      ")
            for r in range(first, n):
                values = "".join(f"{expected[r, c]:15.5E}" for c in cols if c <= r)
                lines.append(f"{r + 1:6d}{values}")
        lines += [" ", " Eigenvalues:", "  0.26532930  0.26572298", "  2.13885875", ""]
        path = tmp_path / "intmat.txt"
        path.write_text("\n".join(lines))

        sm = OverlapMatrix()
        result = sm.read_from_multiwfn(str(path))

        assert np.array_equal(result, expected)
        assert sm.matrix is result
        assert len(sm.liner) == n * (n + 1) // 2
        for i in range(n):
            assert np.array_equal(sm.lower_half_triangle[i], expected[i, i:])

    def test_read_from_multiwfn_incomplete_raises(self, tmp_path):
        path = tmp_path / "intmat.txt"
        path.write_text("             1             2\n     1  1.0\n     2  0.5\n")
        with pytest.raises(ValueError, match="incomplete"):
            OverlapMatrix().read_from_multiwfn(str(path))

    @pytest.mark.parametrize("content", ["", " Eigenvalues:\n  0.26532930  0.26572298\n"])
    def test_read_from_multiwfn_no_matrix_raises(self, tmp_path, content):
        path = tmp_path / "intmat.txt"
        path.write_text(content)
        with pytest.raises(ValueError, match="No overlap matrix"):
            OverlapMatrix().read_from_multiwfn(str(path))

    def test_read_from_multiwfn_benchmark_2luf(self):
        n = 766
        sm = OverlapMatrix()
        sm.read_from_multiwfn(os.path.join(BENCH_2LUF, "intmat.zip"))
        S = np.array(sm.matrix, dtype=np.float64)

        assert S.shape == (n, n)
        assert len(sm.liner) == n * (n + 1) // 2
        np.testing.assert_allclose(S, S.T, rtol=0, atol=1e-6)
        np.testing.assert_allclose(np.diag(S), 1.0, rtol=0, atol=1e-6)

        # C^T S C = I holds only if S and the Molden MOs share the AO order.
        molden = Molden()
        molden.read_file(os.path.join(BENCH_2LUF, "molden.zip"))
        assert len(molden.MOs) == n
        C = np.zeros((n, n))
        for k, mo in enumerate(molden.MOs):
            assert mo.ao_number == list(range(1, n + 1))
            C[:, k] = mo.coefficients
        np.testing.assert_allclose(C.T @ S @ C, np.eye(n), rtol=0, atol=1e-5)
