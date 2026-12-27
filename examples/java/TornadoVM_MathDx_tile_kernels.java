// TornadoVM tile kernels that call NVIDIA's MathDx libraries (cuSolverDx, cuFFTDx): pick "TornadoVM TC
// 8.3.1 (CUDA)" or newer to see the CUDA Tile C++ that TC generates. The other targets have no tiles.
import uk.ac.manchester.tornado.api.tile.FillMode;
import uk.ac.manchester.tornado.api.tile.PartitionView;
import uk.ac.manchester.tornado.api.tile.TileContext;
import uk.ac.manchester.tornado.api.tile.TileResults;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

class TileKernels {
    // Solves A X = B for a symmetric positive-definite 32x32 matrix with cuSolverDx. info is 0 on success.
    static void choleskySolve(TileContext tc, FloatArray a, FloatArray b, IntArray info) {
        PartitionView aView = tc.partition(tc.view(a, 32, 32), 32, 32);
        PartitionView bView = tc.partition(tc.view(b, 32, 4), 32, 4);
        PartitionView infoView = tc.partition(tc.view(info, 1), 1);
        TileResults solved = tc.solver().choleskySolve(aView.load(0, 0), bView.load(0, 0), FillMode.LOWER);
        bView.store(solved.get(0), 0, 0);
        infoView.store(tc.reshape(solved.get(1), 1), 0);
    }

    // 64-point complex FFTs with cuFFTDx, 16 rows per tile block. The last axis holds (real, imaginary).
    static void fftRows(TileContext tc, FloatArray signal) {
        PartitionView rows = tc.partition(tc.view(signal, 1024, 64, 2), 16, 64, 2);
        rows.store(tc.fft().fft(rows.load(tc.bidX(), 0, 0), 1), tc.bidX(), 0, 0);
    }
}
