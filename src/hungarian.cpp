#include "atr/hungarian.hpp"

#include <algorithm>
#include <cmath>

namespace atr {

Assignment solve_assignment(const std::vector<double>& cost_in, int rows, int cols, double limit) {
    Assignment out;
    if (rows == 0 || cols == 0) {
        for (int r = 0; r < rows; ++r) out.unmatched_rows.push_back(r);
        for (int c = 0; c < cols; ++c) out.unmatched_cols.push_back(c);
        return out;
    }
    auto allowed = [&](double v) { return std::isfinite(v) && v < limit; };
    double cap = limit;
    if (!std::isfinite(limit)) {
        // No limit: make a forbidden pair dearer than any full matching.
        double sum = 1.0;
        for (double v : cost_in) if (std::isfinite(v)) sum += std::abs(v);
        cap = sum;
    }
    const int n = std::max(rows, cols);
    auto cost = [&](int r, int c) -> double {
        if (r >= rows || c >= cols) return cap;
        const double v = cost_in[static_cast<size_t>(r) * cols + c];
        return allowed(v) ? v : cap;
    };

    // Classic 1-based potentials implementation (rows = "workers").
    std::vector<double> u(n + 1, 0), v(n + 1, 0);
    std::vector<int> p(n + 1, 0), way(n + 1, 0);
    const double INF = std::numeric_limits<double>::infinity();
    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<double> minv(n + 1, INF);
        std::vector<char> used(n + 1, 0);
        do {
            used[j0] = 1;
            const int i0 = p[j0];
            double delta = INF;
            int j1 = 0;
            for (int j = 1; j <= n; ++j) {
                if (used[j]) continue;
                const double cur = cost(i0 - 1, j - 1) - u[i0] - v[j];
                if (cur < minv[j]) {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if (minv[j] < delta) {
                    delta = minv[j];
                    j1 = j;
                }
            }
            for (int j = 0; j <= n; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);
        do {
            const int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    std::vector<char> row_matched(rows, 0), col_matched(cols, 0);
    for (int j = 1; j <= n; ++j) {
        const int r = p[j] - 1;
        const int c = j - 1;
        if (r < rows && c < cols) {
            const double val = cost_in[static_cast<size_t>(r) * cols + c];
            if (allowed(val)) {
                out.matches.emplace_back(r, c);
                row_matched[r] = 1;
                col_matched[c] = 1;
            }
        }
    }
    for (int r = 0; r < rows; ++r) if (!row_matched[r]) out.unmatched_rows.push_back(r);
    for (int c = 0; c < cols; ++c) if (!col_matched[c]) out.unmatched_cols.push_back(c);
    std::sort(out.matches.begin(), out.matches.end());
    return out;
}

}  // namespace atr
