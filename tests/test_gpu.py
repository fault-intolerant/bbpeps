"""The CuPy backend against the NumPy backend.  Skipped when CuPy or a GPU is missing."""
import numpy as np
import pytest

from bbpeps import BBCode, MLDecoder, x_distance

cp = pytest.importorskip('cupy')
try:
    cp.cuda.runtime.getDeviceCount()
except Exception:                                  # pragma: no cover
    pytest.skip('no GPU', allow_module_level=True)


@pytest.mark.parametrize('name, size', [('colour', (6, 6)), ('q30', (5, 3)), ('gross', (4, 3)), ('toric', (5, 5))])
def test_gpu_equals_cpu(name, size):
    code = BBCode.named(name, *size)
    rng = np.random.default_rng(0)
    e = (rng.random(code.n) < 0.1).astype(np.uint8)
    want = MLDecoder(code, 0.1, backend='numpy', dtype='float64').posterior(e)
    got64 = MLDecoder(code, 0.1, backend='cupy', dtype='float64').posterior(e)
    got32 = MLDecoder(code, 0.1, backend='cupy', dtype='float32').posterior(e)
    assert np.allclose(got64.q, want.q, rtol=1e-10, atol=1e-14) and np.isclose(got64.log_ps, want.log_ps)
    assert np.allclose(got32.q, want.q, atol=2e-5)


def test_gpu_distance():
    code = BBCode.named('q30', 5, 3)
    assert x_distance(code, backend='cupy') == x_distance(code) == 5


def test_gpu_batch_and_fused_minplus():
    from bbpeps.decoding import draw_error
    code = BBCode.named('gross', 4, 3)
    errors = [draw_error(code, 0.1, 0, i) for i in range(6)]
    cpu = MLDecoder(code, 0.1, backend='numpy', direction='y', dtype='float64')
    for dtype, tol in (('float64', 1e-12), ('float32', 2e-5)):
        gpu = MLDecoder(code, 0.1, backend='cupy', dtype=dtype, direction='y')
        small = MLDecoder(code, 0.1, backend='cupy', dtype=dtype, direction='y', max_bytes=2 ** 22)   # many chunks
        for e, a, b in zip(errors, gpu.posterior_batch(errors), small.posterior_batch(errors)):
            want = cpu.posterior(e)
            assert np.allclose(a.q, want.q, atol=tol) and np.allclose(b.q, want.q, atol=tol)
            assert np.isclose(a.log_ps, want.log_ps, rtol=1e-5)
    assert np.array_equal(gpu.class_min_weights(errors[0]), cpu.class_min_weights(errors[0]))


def test_gpu_algorithm_1():
    from bbpeps.decoding import draw_error
    for name, size in (('gross', (6, 3)), ('colour', (6, 6)), ('l7m3', (7, 3))):
        code = BBCode.named(name, *size)
        cpu = MLDecoder(code, 0.1, backend='numpy', dtype='float64')
        for dtype, tol in (('float64', 1e-10), ('float32', 3e-5)):
            gpu = MLDecoder(code, 0.1, backend='cupy', dtype=dtype)
            for i in range(4):
                e = draw_error(code, 0.1, 0, i)
                a, b = gpu.adaptive(e), cpu.adaptive(e)
                assert np.allclose(a.marginal, b.marginal, atol=tol) and np.isclose(a.max_q, b.max_q, atol=tol)
                assert np.isclose(cpu.posterior(e).q[a.best], b.max_q, atol=tol)


def test_gpu_kernel_that_reads_its_passes_from_arrays():
    from bbpeps.decoding import draw_error
    for name, size in (('gross', (6, 3)), ('colour', (6, 6)), ('q30', (5, 3))):
        code = BBCode.named(name, *size)
        cpu = MLDecoder(code, 0.1, backend='numpy', dtype='float64')
        gpu = MLDecoder(code, 0.1, backend='cupy', dtype='float64', generated=False)
        assert not gpu.engine.generated
        for i in range(3):
            e = draw_error(code, 0.1, 0, i)
            a, b = gpu.posterior(e), cpu.posterior(e)
            assert np.allclose(a.q, b.q, rtol=1e-10, atol=1e-14) and np.isclose(a.log_ps, b.log_ps)
            assert np.isclose(gpu.adaptive(e).max_q, b.q.max())
        assert np.array_equal(gpu.class_min_weights(), cpu.class_min_weights())


def test_gpu_rescaling_after_several_columns():
    from bbpeps.decoding import draw_error
    code = BBCode.named('gross', 6, 3)
    errors = [draw_error(code, 0.1, 0, i) for i in range(4)]
    one = MLDecoder(code, 0.1, backend='cupy', dtype='float32').posterior_batch(errors)
    for every in (2, 4):
        got = MLDecoder(code, 0.1, backend='cupy', dtype='float32', rescale_every=every).posterior_batch(errors)
        for a, b in zip(got, one):
            assert np.allclose(a.q, b.q, atol=2e-6) and np.isclose(a.log_ps, b.log_ps, rtol=1e-6)
    # weights above one overflow float32 within a few columns (30^12 per column): the call is then
    # repeated with a rescaling after every column and gives the same numbers, bit by bit
    code = BBCode.named('colour', 6, 6)
    e = draw_error(code, 0.1, 0, 0)
    want = MLDecoder(code, weights=(1.0, 30.0), backend='cupy', dtype='float32').posterior(e)
    dec = MLDecoder(code, weights=(1.0, 30.0), backend='cupy', dtype='float32', rescale_every=6)
    calls, run = [], dec.engine._run_gpu

    def spy(*args, **kw):
        calls.append(kw.get('every'))
        return run(*args, **kw)
    dec.engine._run_gpu = spy
    got = dec.posterior(e)
    assert 1 in calls                                       # the repetition
    assert np.array_equal(got.q, want.q) and got.log_ps == want.log_ps
    assert np.allclose(want.q, MLDecoder(code, weights=(1.0, 30.0), backend='numpy').posterior(e).q, atol=2e-6)
