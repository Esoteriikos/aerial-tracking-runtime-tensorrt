#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <functional>
#include <limits>
#include <random>
#include <utility>

#include "atr/hungarian.hpp"

using namespace atr;

TEST_CASE("hungarian finds the minimum-cost perfect matching") {
    // rows x cols = 3 x 3
    std::vector<double> cost{
        4, 1, 3,
        2, 0, 5,
        3, 2, 2};
    auto a = solve_assignment(cost, 3, 3);
    REQUIRE(a.matches.size() == 3);
    double total = 0;
    for (auto [r, c] : a.matches) total += cost[r * 3 + c];
    REQUIRE(total == 5.0);  // (0,1)=1 + (1,0)=2 + (2,2)=2
    REQUIRE(a.unmatched_rows.empty());
    REQUIRE(a.unmatched_cols.empty());
}

TEST_CASE("rectangular matrix leaves the extra rows unmatched") {
    std::vector<double> cost{
        1, 9,
        9, 1,
        5, 5};
    auto a = solve_assignment(cost, 3, 2);
    REQUIRE(a.matches.size() == 2);
    REQUIRE(a.unmatched_rows == std::vector<int>{2});
    REQUIRE(a.unmatched_cols.empty());
}

TEST_CASE("forbidden entries are never assigned") {
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> cost{
        inf, 0.9,
        0.2, inf};
    auto a = solve_assignment(cost, 2, 2, 0.8);
    REQUIRE(a.matches.size() == 1);
    REQUIRE(a.matches[0] == std::pair<int, int>{1, 0});
    REQUIRE(a.unmatched_rows == std::vector<int>{0});
    REQUIRE(a.unmatched_cols == std::vector<int>{1});
}

TEST_CASE("empty inputs") {
    auto a = solve_assignment({}, 0, 3);
    REQUIRE(a.matches.empty());
    REQUIRE(a.unmatched_cols.size() == 3);
}

TEST_CASE("one good pair beats two pairs just under the limit") {
    // Same optimum as lapjv(cost_limit=0.8): 0.1 + 0.8 < 0.79 + 0.79.
    std::vector<double> cost{
        0.1, 0.79,
        0.79, 5.0};
    auto a = solve_assignment(cost, 2, 2, 0.8);
    REQUIRE(a.matches == std::vector<std::pair<int, int>>{{0, 0}});
}

TEST_CASE("agrees with brute force on random matrices") {
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    for (int trial = 0; trial < 200; ++trial) {
        const int rows = 1 + static_cast<int>(rng() % 5), cols = 1 + static_cast<int>(rng() % 5);
        const double limit = 0.7;
        std::vector<double> cost(rows * cols);
        // Every other trial is sparse, so that it falls apart into groups.
        for (auto& c : cost) c = trial % 2 ? uni(rng) : (uni(rng) < 0.6 ? 2.0 : uni(rng));
        // Objective: matched cost plus `limit` for every pair not made.
        const int pairs = std::min(rows, cols);
        std::function<double(int, unsigned)> best = [&](int r, unsigned used) -> double {
            if (r == rows) return 0.0;
            double b = best(r + 1, used);
            for (int c = 0; c < cols; ++c) {
                if ((used >> c & 1u) || cost[r * cols + c] >= limit) continue;
                b = std::min(b, cost[r * cols + c] - limit + best(r + 1, used | 1u << c));
            }
            return b;
        };
        const auto a = solve_assignment(cost, rows, cols, limit);
        double got = 0;
        for (auto [r, c] : a.matches) got += cost[r * cols + c] - limit;
        REQUIRE(static_cast<int>(a.matches.size()) <= pairs);
        REQUIRE(std::abs(got - best(0, 0)) < 1e-9);
    }
}
