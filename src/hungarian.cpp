#include "atr/hungarian.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace atr {

namespace {

// Matches of one dense problem.
std::vector<std::pair<int, int>> solve_dense(const std::vector<double>& cost_in, int rows, int cols, double limit) {
    std::vector<std::pair<int, int>> matches;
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

    for (int j = 1; j <= n; ++j) {
        const int r = p[j] - 1, c = j - 1;
        if (r < rows && c < cols && allowed(cost_in[static_cast<size_t>(r) * cols + c])) matches.emplace_back(r, c);
    }
    return matches;
}

int root(std::vector<int>& parent, int i) {
    while (parent[i] != i) i = parent[i] = parent[parent[i]];
    return i;
}

}  // namespace

Assignment solve_assignment(const std::vector<double>& cost, int rows, int cols, double limit) {
    // Rows and columns joined by allowed pairs form groups that cannot affect
    // each other. In a picture most groups are one track and one box.
    std::vector<int> parent(rows + cols);
    std::iota(parent.begin(), parent.end(), 0);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const double v = cost[static_cast<size_t>(r) * cols + c];
            if (std::isfinite(v) && v < limit) parent[root(parent, r)] = root(parent, rows + c);
        }
    }
    std::vector<std::vector<int>> group_rows(rows + cols), group_cols(rows + cols);
    for (int r = 0; r < rows; ++r) group_rows[root(parent, r)].push_back(r);
    for (int c = 0; c < cols; ++c) group_cols[root(parent, rows + c)].push_back(c);

    Assignment out;
    std::vector<char> row_matched(rows, 0), col_matched(cols, 0);
    std::vector<double> part;
    for (int g = 0; g < rows + cols; ++g) {
        const auto& gr = group_rows[g];
        const auto& gc = group_cols[g];
        if (gr.empty() || gc.empty()) continue;
        part.clear();
        for (int r : gr) for (int c : gc) part.push_back(cost[static_cast<size_t>(r) * cols + c]);
        for (auto [i, j] : solve_dense(part, static_cast<int>(gr.size()), static_cast<int>(gc.size()), limit)) {
            out.matches.emplace_back(gr[i], gc[j]);
            row_matched[gr[i]] = 1;
            col_matched[gc[j]] = 1;
        }
    }
    for (int r = 0; r < rows; ++r) if (!row_matched[r]) out.unmatched_rows.push_back(r);
    for (int c = 0; c < cols; ++c) if (!col_matched[c]) out.unmatched_cols.push_back(c);
    std::sort(out.matches.begin(), out.matches.end());
    return out;
}

}  // namespace atr
