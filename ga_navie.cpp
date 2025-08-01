#include <bits/stdc++.h>
using namespace std;

using Vec = vector<double>;
using Pop = vector<Vec>;

template <typename T>

T clamp(T x, T lo, T hi) {
    return std::min(std::max(x, lo), hi);
}

struct Schwefel {
    static double eval(const Vec& x) {
        const double bias = 418.98291;
        double sum = 0;
        for (double v : x) sum += v * sin(sqrt(abs(v)));
        return bias * x.size() - sum;
    }
};

struct GAParams {
    int N = 10;
    int pop_size = 100;
    int generations = 500;
    double pc = 0.9;
    double pm = -1;
    int tournament_n = 2;
    double lower = -512;
    double upper = 511;
    std::string crossover_type = "whole_arithmetic";
};

class RealGA {
public:
    GAParams param;
    Pop population;
    std::vector<double> fitness;
    std::mt19937 rng;

    RealGA(const GAParams& p) : param(p) {
        rng.seed(std::random_device{}());
        if (param.pm < 0) param.pm = 1.0 / param.N;
    }

    // 初始化族群
    void initialize_population() {
        uniform_real_distribution<double> dist(param.lower, param.upper);
        population.assign(param.pop_size, Vec(param.N));
        for (auto& ind : population)
            for (double& v : ind)
                v = dist(rng);
    }

    // 適應度評估
    void evaluate() {
        fitness.resize(param.pop_size);
        for (int i = 0; i < param.pop_size; ++i)
            fitness[i] = Schwefel::eval(population[i]);
    }

    // 錦標賽選擇
    vector<int> tournament_selection() {
        uniform_int_distribution<int> dist(0, param.pop_size-1);
        vector<int> selected(param.pop_size);
        for (int i = 0; i < param.pop_size; ++i) {
            int best = dist(rng);
            for (int j = 1; j < param.tournament_n; ++j) {
                int challenger = dist(rng);
                if (fitness[challenger] < fitness[best])
                    best = challenger;
            }
            selected[i] = best;
        }
        return selected;
    }

    // crossover
    Pop crossover(const Pop& parents) {
        Pop offspring = parents;
        uniform_real_distribution<double> dist01(0.0, 1.0);
        for (int i = 0; i+1 < param.pop_size; i += 2) {
            if (dist01(rng) < param.pc) {
                if (param.crossover_type == "whole_arithmetic") {
                    double alpha = dist01(rng);
                    for (int k = 0; k < param.N; ++k) {
                        double p1 = offspring[i][k];
                        double p2 = offspring[i+1][k];
                        offspring[i][k] = alpha * p1 + (1 - alpha) * p2;
                        offspring[i+1][k] = alpha * p2 + (1 - alpha) * p1;
                    }
                } else if (param.crossover_type == "uniform") {
                    for (int k = 0; k < param.N; ++k) {
                        if (dist01(rng) < 0.5)
                            swap(offspring[i][k], offspring[i+1][k]);
                    }
                }
            }
        }
        for (auto& ind : offspring)
            for (auto& v : ind)
                v = clamp(v, param.lower, param.upper);
        return offspring;
    }

    // mutation
    void mutation(Pop& offspring) {
        uniform_real_distribution<double> dist01(0.0, 1.0);
        uniform_real_distribution<double> noise(-(param.upper-param.lower)*0.01, (param.upper-param.lower)*0.01);
        for (auto& ind : offspring) {
            for (auto& v : ind) {
                if (dist01(rng) < param.pm) {
                    v += noise(rng);
                    v = clamp(v, param.lower, param.upper);
                }
            }
        }
    }

    // survivor selection: (mu+lambda)
    void survivor_selection(Pop& parents, vector<double>& parent_fit, Pop& offspring, vector<double>& offspring_fit) {
        vector<pair<double, Vec>> combined;
        for (int i = 0; i < parents.size(); ++i)
            combined.push_back({parent_fit[i], parents[i]});
        for (int i = 0; i < offspring.size(); ++i)
            combined.push_back({offspring_fit[i], offspring[i]});
        sort(combined.begin(), combined.end(),
             [](const auto& a, const auto& b){ return a.first < b.first; });
        for (int i = 0; i < param.pop_size; ++i) {
            population[i] = combined[i].second;
            fitness[i] = combined[i].first;
        }
    }

    vector<vector<double>> run(int trials = 30, bool verbose = true) {
        vector<vector<double>> best_per_gen(trials, vector<double>(param.generations));
        for (int trial = 0; trial < trials; ++trial) {
            initialize_population();
            evaluate();
            for (int gen = 0; gen < param.generations; ++gen) {
                auto selected_idx = tournament_selection();
                Pop parents(param.pop_size, Vec(param.N));
                for (int i = 0; i < param.pop_size; ++i)
                    parents[i] = population[selected_idx[i]];
                Pop offspring = crossover(parents);
                mutation(offspring);

                vector<double> offspring_fit(param.pop_size);
                for (int i = 0; i < param.pop_size; ++i)
                    offspring_fit[i] = Schwefel::eval(offspring[i]);

                survivor_selection(population, fitness, offspring, offspring_fit);

                best_per_gen[trial][gen] = *min_element(fitness.begin(), fitness.end());
            }
            if (verbose)
                cout << "Trial " << trial+1 << ", Best fitness: " << *min_element(fitness.begin(), fitness.end()) << endl;
        }
        return best_per_gen;
    }
};

// --- main 測試 ---
int main() {
    GAParams params;
    params.N = 20;
    params.pop_size = 200;
    params.crossover_type = "uniform";
    RealGA ga(params);
    auto result = ga.run(3); // 跑3次 demo
    // 輸出最佳 fitness 每代
    for (int t = 0; t < result.size(); ++t) {
        cout << "Trial " << t+1 << " best fitness per generation: ";
        for (double f : result[t]) cout << f << " ";
        cout << endl;
    }
    return 0;
}