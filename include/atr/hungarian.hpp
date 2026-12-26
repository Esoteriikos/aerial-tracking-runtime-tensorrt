#pragma once
// Minimum-cost assignment for a rectangular cost matrix (Hungarian algorithm,
// O(n^3)). Pairs costing `limit` or more are never assigned, and leaving a row
// and a column unmatched costs `limit`, as in lapjv(cost_limit=limit).
#include <limits>
#include <utility>
#include <vector>

namespace atr {

struct Assignment {
    std::vector<std::pair<int, int>> matches;  // (row, col)
    std::vector<int> unmatched_rows;
    std::vector<int> unmatched_cols;
};

// cost is rows x cols, row-major. Non-finite entries are forbidden pairs.
Assignment solve_assignment(const std::vector<double>& cost, int rows, int cols,
                            double limit = std::numeric_limits<double>::infinity());

}  // namespace atr
