#include "linalg.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include <omp.h>

namespace {

volatile double benchmark_sink = 0.0;

using Clock = std::chrono::steady_clock;

struct Measurement {
    std::string operation;
    int size = 0;
    int threads = 1;
    double sequential_ms = 0.0;
    double parallel_ms = 0.0;
    double speedup = 0.0;
    double efficiency = 0.0;
    bool correct = false;
};

template <typename Function, typename Consume>
double measure_ms(Function&& function, Consume&& consume, int repetitions) {
    const auto start = Clock::now();
    for (int i = 0; i < repetitions; ++i) {
        auto result = function();
        consume(result);
    }
    const auto stop = Clock::now();
    return std::chrono::duration<double, std::milli>(stop - start).count() / repetitions;
}

void consume(const linalg::Matrix& matrix) {
    if (!matrix.data().empty()) benchmark_sink += matrix.data()[0];
}
void consume(const linalg::Vector& vector) {
    if (!vector.empty()) benchmark_sink += vector[0];
}
void consume(const linalg::EigenResult& result) {
    if (!result.values.empty()) benchmark_sink += result.values.front().real();
}

bool close(double a, double b, double tolerance = 1e-8) {
    return std::abs(a - b) <= tolerance * (1.0 + std::max(std::abs(a), std::abs(b)));
}

bool close(const linalg::Matrix& a, const linalg::Matrix& b) {
    if (a.rows() != b.rows() || a.cols() != b.cols()) return false;
    for (std::size_t i = 0; i < a.data().size(); ++i) {
        if (!close(a.data()[i], b.data()[i])) return false;
    }
    return true;
}

bool close(const linalg::Vector& a, const linalg::Vector& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!close(a[i], b[i])) return false;
    }
    return true;
}

bool close_eigenvalues(const linalg::EigenResult& a, const linalg::EigenResult& b) {
    if (a.values.size() != b.values.size() || !a.converged || !b.converged) return false;
    std::vector<bool> used(b.values.size(), false);
    for (const auto& value_a : a.values) {
        bool found = false;
        for (std::size_t j = 0; j < b.values.size(); ++j) {
            if (!used[j] && std::abs(value_a - b.values[j]) <=
                                1e-7 * (1.0 + std::max(std::abs(value_a), std::abs(b.values[j])))) {
                used[j] = true;
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    return true;
}

std::vector<int> thread_counts() {
    const int maximum = std::max(1, omp_get_max_threads());
    std::set<int> unique{1};
    for (int count : {2, 4, 8, maximum}) {
        if (count <= maximum) unique.insert(count);
    }
    return {unique.begin(), unique.end()};
}

void print_header() {
    std::cout << std::left << std::setw(22) << "Operation"
              << std::right << std::setw(8) << "Size"
              << std::setw(10) << "Threads"
              << std::setw(15) << "Serial ms"
              << std::setw(15) << "Parallel ms"
              << std::setw(12) << "Speedup"
              << std::setw(12) << "Efficiency"
              << std::setw(12) << "Correct" << '\n';
    std::cout << std::string(106, '-') << '\n';
}

void print_measurement(const Measurement& m) {
    std::cout << std::left << std::setw(22) << m.operation
              << std::right << std::setw(8) << m.size
              << std::setw(10) << m.threads
              << std::setw(15) << std::fixed << std::setprecision(3) << m.sequential_ms
              << std::setw(15) << m.parallel_ms
              << std::setw(12) << std::setprecision(2) << m.speedup
              << std::setw(11) << std::setprecision(1) << (100.0 * m.efficiency) << '%'
              << std::setw(12) << (m.correct ? "yes" : "NO") << '\n';
}

void save_csv(const std::vector<Measurement>& measurements, const std::string& filename) {
    std::ofstream file(filename);
    if (!file) {
        std::cerr << "Warning: cannot write " << filename << '\n';
        return;
    }
    file << "operation,size,threads,sequential_ms,parallel_ms,speedup,efficiency,correct\n";
    for (const auto& m : measurements) {
        file << m.operation << ',' << m.size << ',' << m.threads << ','
             << std::setprecision(10) << m.sequential_ms << ',' << m.parallel_ms << ','
             << m.speedup << ',' << m.efficiency << ',' << (m.correct ? "true" : "false") << '\n';
    }
}

template <typename Result, typename SerialFunction, typename ParallelFunction, typename Comparator>
void benchmark_operation(const std::string& name,
                         int size,
                         int repetitions,
                         SerialFunction serial_function,
                         ParallelFunction parallel_function,
                         Comparator comparator,
                         std::vector<Measurement>& output) {
    const Result serial_reference = serial_function();
    const double serial_ms = measure_ms(serial_function, [](const Result& r) { consume(r); }, repetitions);

    for (int threads : thread_counts()) {
        omp_set_num_threads(threads);
        const Result parallel_reference = parallel_function();
        const double parallel_ms = measure_ms(parallel_function,
                                              [](const Result& r) { consume(r); },
                                              repetitions);
        const bool correct = comparator(serial_reference, parallel_reference);
        const double speedup = parallel_ms > 0.0 ? serial_ms / parallel_ms : 0.0;

        Measurement m;
        m.operation = name;
        m.size = size;
        m.threads = threads;
        m.sequential_ms = serial_ms;
        m.parallel_ms = parallel_ms;
        m.speedup = speedup;
        m.efficiency = threads > 0 ? speedup / threads : 0.0;
        m.correct = correct;
        output.push_back(m);
        print_measurement(m);
    }
}

linalg::Matrix make_matrix(int n, int seed, bool diagonally_dominant = false) {
    linalg::Matrix matrix(static_cast<std::size_t>(n), static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const double value = std::sin((i + 1.0) * (j + 2.0) + seed) * 0.5;
            matrix(static_cast<std::size_t>(i), static_cast<std::size_t>(j)) = value;
        }
        if (diagonally_dominant) matrix(static_cast<std::size_t>(i), static_cast<std::size_t>(i)) += n + 1.0;
    }
    return matrix;
}

} // namespace

int main(int argc, char** argv) {
    int repetitions = 5;
    int base_size = 180;
    if (argc >= 2) repetitions = std::max(1, std::atoi(argv[1]));
    if (argc >= 3) base_size = std::max(8, std::atoi(argv[2]));

    omp_set_dynamic(0);
    const int maximum_threads = omp_get_max_threads();

    const int multiply_size = base_size;
    const int matvec_size = std::max(300, base_size * 4);
    const int inverse_size = std::max(16, base_size / 3);
    const int eigen_size = std::max(8, base_size / 8);

    std::cout << "OpenMP matrix library benchmark\n"
              << "Repetitions: " << repetitions << "\n"
              << "Maximum OpenMP threads available: " << maximum_threads << "\n"
              << "Matrix multiplication size: " << multiply_size << "\n"
              << "Matrix-vector size: " << matvec_size << "\n"
              << "Inverse size: " << inverse_size << "\n"
              << "General QR eigenvalue size: " << eigen_size << "\n\n";

    std::vector<Measurement> measurements;
    print_header();

    {
        const auto a = make_matrix(multiply_size, 1);
        const auto b = make_matrix(multiply_size, 2);
        benchmark_operation<linalg::Matrix>(
            "Matrix x matrix", multiply_size, repetitions,
            [&]() { return linalg::multiply_serial(a, b); },
            [&]() { return linalg::multiply_omp(a, b); },
            [](const auto& x, const auto& y) { return close(x, y); }, measurements);
    }

    {
        const auto a = make_matrix(matvec_size, 3);
        linalg::Vector x(static_cast<std::size_t>(matvec_size));
        for (int i = 0; i < matvec_size; ++i) x[static_cast<std::size_t>(i)] = std::cos(i * 0.1);
        benchmark_operation<linalg::Vector>(
            "Matrix x vector", matvec_size, repetitions,
            [&]() { return linalg::multiply_serial(a, x); },
            [&]() { return linalg::multiply_omp(a, x); },
            [](const auto& lhs, const auto& rhs) { return close(lhs, rhs); }, measurements);
    }

    {
        const auto a = make_matrix(inverse_size, 4, true);
        benchmark_operation<linalg::Matrix>(
            "Matrix inverse", inverse_size, repetitions,
            [&]() { return linalg::inverse_serial(a); },
            [&]() { return linalg::inverse_omp(a); },
            [](const auto& lhs, const auto& rhs) { return close(lhs, rhs); }, measurements);
    }

    {
        // Dense, non-symmetric matrix; eigenvalues may be real or complex.
        const auto a = make_matrix(eigen_size, 5);
        benchmark_operation<linalg::EigenResult>(
            "General QR eigenvalues", eigen_size, repetitions,
            [&]() { return linalg::eigenvalues_qr_serial(a); },
            [&]() { return linalg::eigenvalues_qr_omp(a); },
            [](const auto& lhs, const auto& rhs) { return close_eigenvalues(lhs, rhs); }, measurements);
    }

    save_csv(measurements, "benchmark_results.csv");
    std::cout << "\nCSV file saved to benchmark_results.csv\n";
    std::cout << "Note: speedup = serial_time / parallel_time; efficiency = speedup / thread_count.\n";
    std::cout << "A speedup below 1 means the parallel version was slower for that test.\n";

    return 0;
}
