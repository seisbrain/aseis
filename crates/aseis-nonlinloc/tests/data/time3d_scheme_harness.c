/* Test harness for the original Time_3d (vendor/nonlinloc/src/Time_3d_NLL.c)
 * in its multiple-source mode: the time field is pre-set from t0.bin and the
 * finite differences start from its smallest time, without the exact
 * initialization around a point source. Compiled by tests/plfd.rs with
 * -DGRID_FLOAT_TYPE_DOUBLE.
 *
 * usage: harness nx ny nz hs.bin t.bin t0.bin (float64, x-major) */
#include <stdio.h>
#include <stdlib.h>

int time_3d(double *HS, double *T, int NX, int NY, int NZ, double XS, double YS, double ZS,
            double HS_EPS_INIT, int MSG);

static int read_all(const char *path, double *buf, size_t n) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    size_t got = fread(buf, sizeof(double), n, f);
    fclose(f);
    return got == n;
}

int main(int argc, char **argv) {
    if (argc != 7) return 1;
    int nx = atoi(argv[1]), ny = atoi(argv[2]), nz = atoi(argv[3]);
    size_t n = (size_t)nx * ny * nz;
    double *hs = malloc(n * sizeof(double)), *t = malloc(n * sizeof(double));
    if (!hs || !t || !read_all(argv[4], hs, n) || !read_all(argv[6], t, n)) return 2;
    /* a source outside the grid selects the multiple-source mode */
    int st = time_3d(hs, t, nx, ny, nz, -1.0, -1.0, -1.0, 1e-3, 0);
    FILE *f = fopen(argv[5], "wb");
    if (!f || fwrite(t, sizeof(double), n, f) != n) return 3;
    fclose(f);
    return st;
}
