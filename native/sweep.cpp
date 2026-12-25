// Finite-volume kernels over PyTorch CPU tensors, indexed [axial, radial].
// Stencil coefficients are [diagonal, upstream, downstream, inward, outward]
// with positive weights. Everything runs on the calling thread without the GIL.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <vector>

namespace nb = nanobind;
template <int N>
using Array = nb::ndarray<nb::pytorch, double, nb::ndim<N>, nb::c_contig, nb::device::cpu>;

static void require(bool ok, const char *message) {
    if (!ok) throw std::invalid_argument(message);
}

// Backward Euler upwind coefficients with optional face diffusion.
static void assemble(Array<2> volume, double dt, Array<2> z, Array<2> r,
                     std::optional<Array<2>> dz, std::optional<Array<2>> dr, Array<3> out) {
    const size_t nz = volume.shape(0), nr = volume.shape(1);
    auto faces = [&](const Array<2> &a, const Array<2> &b) {
        return a.shape(0) == nz + 1 && a.shape(1) == nr && b.shape(0) == nz &&
               b.shape(1) == nr + 1;
    };
    require(faces(z, r) && dz.has_value() == dr.has_value() && (!dz || faces(*dz, *dr)) &&
                out.shape(0) == nz && out.shape(1) == nr && out.shape(2) == 5,
            "Inconsistent operator dimensions");
    auto fill = [&](auto axial, auto radial) {
        for (size_t i = 0; i < nz; ++i) {
            const double *v = volume.data() + i * nr, *top = z.data() + i * nr;
            const double *bottom = top + nr, *side = r.data() + i * (nr + 1);
            double *w = out.data() + 5 * i * nr;
            for (size_t j = 0; j < nr; ++j, w += 5) {
                const double a = axial(i, j), b = axial(i + 1, j);
                const double c = radial(i, j), d = radial(i, j + 1);
                const double in = std::max(top[j], 0.), up = std::max(-bottom[j], 0.);
                const double left = std::max(side[j], 0.), right = std::max(-side[j + 1], 0.);
                // Outgoing flow is the net outflow plus everything that enters.
                w[0] = v[j] + dt * (std::max(bottom[j], 0.) + std::max(-top[j], 0.) +
                                    std::max(side[j + 1], 0.) + std::max(-side[j], 0.) +
                                    a + b + c + d);
                w[1] = i > 0 ? dt * (in + a) : 0;
                w[2] = i + 1 < nz ? dt * (up + b) : 0;
                w[3] = j > 0 ? dt * (left + c) : 0;
                w[4] = j + 1 < nr ? dt * (right + d) : 0;
            }
        }
    };
    if (dz) {
        const double *a = dz->data(), *b = dr->data();
        fill([=](size_t i, size_t j) { return a[i * nr + j]; },
             [=](size_t i, size_t j) { return b[i * (nr + 1) + j]; });
    } else {
        auto none = [](size_t, size_t) { return 0.; };
        fill(none, none);
    }
}

// Line Gauss-Seidel. Each radial row is solved exactly for all fields, sweeping
// down and up in turn. x holds the initial guess. Nonnegative weights, right-hand
// sides and guesses give nonnegative results. N > 0 fixes the number of fields.
// All fields share one matrix, or each has its own (Each). Interleaving separate
// systems hides the latency of the recurrence along a row.
template <int N, bool Each>
static int relax(const double *const *a, const double *rhs, double *x, int nz, int nr,
                 int fields, int limit, double tol) {
    const int nf = N ? N : fields, width = nr * nf, cells = nz * nr;
    const int systems = Each ? nf : 1, stride = 4 * systems;
    // Scaled row factors [inward, upstream, downstream, outward] per system.
    std::vector<double> factor(size_t(stride) * cells), b(size_t(cells) * nf), line(width);
    // Pad one empty row at each end to avoid branches.
    std::vector<double> padded(size_t(nz + 2) * width, 0.);
    double *u = padded.data() + width;
    std::copy(x, x + size_t(cells) * nf, u);
    std::vector<double> storage(3 * nf, 0.);
    double *scale = storage.data(), *change = scale + nf, *carry = change + nf;

    // Eliminate four independent rows side by side to hide the division latency.
    constexpr int block = 4;
    std::vector<double> upper(size_t(block) * systems);
    for (int start = 0; start < nz; start += block) {
        const int rows = std::min(block, nz - start);
        std::fill(upper.begin(), upper.end(), 0.);
        for (int j = 0; j < nr; ++j)
            for (int i = 0; i < rows; ++i) {
                const size_t k = size_t(start + i) * nr + j;
                double *q = &factor[stride * k];
                for (int m = 0; m < systems; ++m) {
                    const double *w = a[m] + 5 * k;
                    double &previous = upper[i * systems + m];
                    const double inward = j > 0 ? w[3] : 0., outward = j + 1 < nr ? w[4] : 0.;
                    const double pivot = 1 / (w[0] - inward * previous);
                    previous = outward * pivot;
                    q[m] = inward * pivot;
                    q[systems + m] = w[1] * pivot;
                    q[2 * systems + m] = w[2] * pivot;
                    q[3 * systems + m] = previous;
                    for (int f = Each ? m : 0; f < (Each ? m + 1 : nf); ++f) {
                        b[k * nf + f] = rhs[k * nf + f] * pivot;
                        scale[f] += std::abs(rhs[k * nf + f]);
                    }
                }
            }
    }
    auto converged = [&](const double *residual) {
        for (int f = 0; f < nf; ++f)
            if (!(residual[f] <= tol * scale[f])) return false;
        return true;
    };

    for (int pass = 1; pass <= limit; ++pass) {
        const bool up = pass % 2 == 0;
        // A solved row is exact until the next one changes. The coupling times
        // that change is the new residual, so tracking it costs little.
        std::fill(change, change + nf, 0.);
        for (int row = 0; row < nz; ++row) {
            const int i = up ? nz - row - 1 : row;
            const double *q = &factor[size_t(stride) * i * nr], *s = &b[size_t(i) * width];
            double *v = u + ptrdiff_t(i) * width;
            const double *above = v - width, *below = v + width;
            std::fill(carry, carry + nf, 0.);
            for (int j = 0; j < nr; ++j) {
                const double *c = q + stride * j;
                for (int f = 0; f < nf; ++f) {
                    const int k = j * nf + f, m = Each ? f : 0;
                    carry[f] = s[k] + c[systems + m] * above[k] + c[2 * systems + m] * below[k] +
                               c[m] * carry[f];
                    line[k] = carry[f];
                }
            }
            // Coupling of the previously solved row to this one.
            const size_t offset = 5 * size_t(up ? i + 1 : i - 1) * nr + (up ? 1 : 2);
            std::fill(carry, carry + nf, 0.);
            for (int j = nr - 1; j >= 0; --j) {
                const double *c = q + stride * j + 3 * systems;
                for (int f = 0; f < nf; ++f) {
                    const int k = j * nf + f, m = Each ? f : 0;
                    const double coupling = row ? a[m][offset + 5 * j] : 0.;
                    carry[f] = line[k] + c[m] * carry[f];
                    change[f] += coupling * std::abs(carry[f] - v[k]);
                    v[k] = carry[f];
                }
            }
        }
        if (!converged(change) && pass < limit) continue;

        // Accept only on the actual equation residual.
        std::fill(change, change + nf, 0.);
        for (int i = 0; i < nz; ++i)
            for (int j = 0; j < nr; ++j) {
                const size_t cell = size_t(i) * nr + j;
                const double *v = u + cell * nf;
                for (int f = 0; f < nf; ++f) {
                    const double *w = a[Each ? f : 0] + 5 * cell;
                    double sum = rhs[cell * nf + f] + w[1] * v[f - width] + w[2] * v[f + width];
                    if (j > 0) sum += w[3] * v[f - nf];
                    if (j + 1 < nr) sum += w[4] * v[f + nf];
                    change[f] += std::abs(sum - w[0] * v[f]);
                }
            }
        if (converged(change)) {
            std::copy(u, u + size_t(cells) * nf, x);
            return pass;
        }
    }
    return -1;
}

// One matrix for all fields, or one per field.
static int solve(std::vector<Array<3>> matrices, Array<3> b, Array<3> x, int limit, double tol) {
    const size_t systems = matrices.size();
    require(b.size() > 0 && b.size() <= 100000000 && x.shape(2) == b.shape(2) &&
                (systems == 1 || systems == b.shape(2)),
            "Invalid stencil dimensions");
    std::vector<const double *> a;
    for (const auto &m : matrices) {
        require(m.shape(2) == 5, "Invalid stencil dimensions");
        for (int d : {0, 1})
            require(m.shape(d) == b.shape(d) && x.shape(d) == b.shape(d),
                    "Inconsistent stencil dimensions");
        a.push_back(m.data());
    }
    const int nz = b.shape(0), nr = b.shape(1), nf = b.shape(2);
    auto run = relax<0, false>;
    if (systems > 1)
        run = nf == 2 ? relax<2, true> : nf == 3 ? relax<3, true> : relax<0, true>;
    else if (nf == 1 || nf == 3 || nf == 7)
        run = nf == 1 ? relax<1, false> : nf == 3 ? relax<3, false> : relax<7, false>;
    return run(a.data(), b.data(), x.data(), nz, nr, nf, limit, tol);
}

// Eight partial sums let the compiler use vector registers at strict precision.
static double dot(const double *a, const double *b, int n) {
    double s[8] = {};
    int k = 0;
    for (; k + 8 <= n; k += 8)
        for (int l = 0; l < 8; ++l) s[l] += a[k + l] * b[k + l];
    double sum = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    for (; k < n; ++k) sum += a[k] * b[k];
    return sum;
}

// Cholesky factor of a symmetric band matrix, in place. Row k holds columns
// k-bw..k. The diagonal of the result stores reciprocals.
static void band_factor(Array<2> band) {
    const int n = band.shape(0), bw = int(band.shape(1)) - 1;
    require(n > 0 && bw >= 0, "Invalid band dimensions");
    double *L = band.data();
    for (int k = 0; k < n; ++k) {
        double *row = L + size_t(k) * (bw + 1);
        const int first = std::max(0, k - bw);
        for (int c = first; c <= k; ++c) {
            const double *other = L + size_t(c) * (bw + 1);
            const double s = row[c - k + bw] -
                             dot(row + first - k + bw, other + first - c + bw, c - first);
            if (c < k) {
                row[c - k + bw] = s * other[bw];
            } else {
                if (!(s > 0)) throw std::domain_error("Pressure matrix is not positive definite");
                row[bw] = 1 / std::sqrt(s);
            }
        }
    }
}

// Solve with the factor above. Overwrites x, which holds the right-hand side.
static void band_solve(Array<2> band, Array<1> rhs) {
    const int n = band.shape(0), bw = int(band.shape(1)) - 1;
    require(n > 0 && bw >= 0 && int(rhs.shape(0)) == n, "Inconsistent band dimensions");
    const double *L = band.data();
    double *x = rhs.data();
    for (int k = 0; k < n; ++k) {
        const int first = std::max(0, k - bw);
        const double *row = L + size_t(k) * (bw + 1);
        x[k] = (x[k] - dot(row + first - k + bw, x + first, k - first)) * row[bw];
    }
    for (int k = n - 1; k >= 0; --k) {
        const int first = std::max(0, k - bw);
        const double *row = L + size_t(k) * (bw + 1) + first - k + bw;
        const double v = x[k] *= row[k - first];
        double *y = x + first;
        for (int c = 0; c < k - first; ++c) y[c] -= row[c] * v;
    }
}

NB_MODULE(_sweep, m) {
    using release = nb::call_guard<nb::gil_scoped_release>;
    m.def("assemble", &assemble, nb::arg("volume"), nb::arg("dt"), nb::arg("z"), nb::arg("r"),
          nb::arg("dz").none(), nb::arg("dr").none(), nb::arg("out").noconvert(), release());
    m.def("solve", &solve, nb::arg("a").noconvert(), nb::arg("b").noconvert(),
          nb::arg("x").noconvert(), nb::arg("limit"), nb::arg("tol"), release());
    m.def("band_factor", &band_factor, nb::arg("band").noconvert(), release());
    m.def("band_solve", &band_solve, nb::arg("band").noconvert(), nb::arg("rhs").noconvert(),
          release());
}
