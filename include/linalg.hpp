#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace linalg {

class Vector {
public:
    Vector() = default;
    explicit Vector(std::size_t size, double value = 0.0) : data_(size, value) {}
    Vector(std::initializer_list<double> values) : data_(values) {}

    std::size_t size() const noexcept { return data_.size(); }
    bool empty() const noexcept { return data_.empty(); }

    double& operator[](std::size_t i) noexcept { return data_[i]; }
    const double& operator[](std::size_t i) const noexcept { return data_[i]; }

    double* data() noexcept { return data_.data(); }
    const double* data() const noexcept { return data_.data(); }

    friend std::ostream& operator<<(std::ostream& os, const Vector& v) {
        os << '[';
        for (std::size_t i = 0; i < v.size(); ++i) {
            if (i != 0) os << ", ";
            os << v[i];
        }
        return os << ']';
    }

private:
    std::vector<double> data_;
};

class Matrix {
public:
    Matrix() = default;

    Matrix(std::size_t rows, std::size_t cols, double value = 0.0)
        : rows_(rows), cols_(cols) {
        if (cols != 0 && rows > std::numeric_limits<std::size_t>::max() / cols) {
            throw std::length_error("Matrix dimensions are too large");
        }
        data_.assign(rows * cols, value);
    }

    Matrix(std::initializer_list<std::initializer_list<double>> values) {
        rows_ = values.size();
        cols_ = rows_ == 0 ? 0 : values.begin()->size();
        if (cols_ != 0 && rows_ > std::numeric_limits<std::size_t>::max() / cols_) {
            throw std::length_error("Matrix dimensions are too large");
        }
        data_.reserve(rows_ * cols_);
        for (const auto& row : values) {
            if (row.size() != cols_) {
                throw std::invalid_argument("All matrix rows must have the same length");
            }
            data_.insert(data_.end(), row.begin(), row.end());
        }
    }

    std::size_t rows() const noexcept { return rows_; }
    std::size_t cols() const noexcept { return cols_; }
    bool empty() const noexcept { return rows_ == 0 || cols_ == 0; }
    bool is_square() const noexcept { return rows_ == cols_; }

    double& operator()(std::size_t row, std::size_t col) noexcept {
        return data_[row * cols_ + col];
    }
    const double& operator()(std::size_t row, std::size_t col) const noexcept {
        return data_[row * cols_ + col];
    }

    const std::vector<double>& data() const noexcept { return data_; }
    std::vector<double>& data() noexcept { return data_; }

    static Matrix identity(std::size_t n) {
        Matrix result(n, n, 0.0);
        for (std::size_t i = 0; i < n; ++i) result(i, i) = 1.0;
        return result;
    }

    friend std::ostream& operator<<(std::ostream& os, const Matrix& matrix) {
        for (std::size_t i = 0; i < matrix.rows(); ++i) {
            os << "[ ";
            for (std::size_t j = 0; j < matrix.cols(); ++j) {
                if (j != 0) os << "  ";
                os << matrix(i, j);
            }
            os << " ]";
            if (i + 1 < matrix.rows()) os << '\n';
        }
        return os;
    }

private:
    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::vector<double> data_;
};

// ------------------------- Matrix multiplication -------------------------

inline Matrix multiply_serial(const Matrix& a, const Matrix& b) {
    if (a.cols() != b.rows()) {
        throw std::invalid_argument("Matrix multiplication: incompatible dimensions");
    }

    Matrix result(a.rows(), b.cols(), 0.0);
    for (std::size_t i = 0; i < a.rows(); ++i) {
        for (std::size_t k = 0; k < a.cols(); ++k) {
            const double aik = a(i, k);
            for (std::size_t j = 0; j < b.cols(); ++j) {
                result(i, j) += aik * b(k, j);
            }
        }
    }
    return result;
}

inline Matrix multiply_omp(const Matrix& a, const Matrix& b) {
    if (a.cols() != b.rows()) {
        throw std::invalid_argument("Matrix multiplication: incompatible dimensions");
    }

    Matrix result(a.rows(), b.cols(), 0.0);
    const auto row_count = static_cast<long long>(a.rows());
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < row_count; ++i) {
        for (std::size_t k = 0; k < a.cols(); ++k) {
            const double aik = a(static_cast<std::size_t>(i), k);
            for (std::size_t j = 0; j < b.cols(); ++j) {
                result(static_cast<std::size_t>(i), j) += aik * b(k, j);
            }
        }
    }
    return result;
}

// -------------------------- Matrix-vector product -------------------------

inline Vector multiply_serial(const Matrix& a, const Vector& x) {
    if (a.cols() != x.size()) {
        throw std::invalid_argument("Matrix-vector multiplication: incompatible dimensions");
    }

    Vector result(a.rows(), 0.0);
    for (std::size_t i = 0; i < a.rows(); ++i) {
        double sum = 0.0;
        for (std::size_t j = 0; j < a.cols(); ++j) sum += a(i, j) * x[j];
        result[i] = sum;
    }
    return result;
}

inline Vector multiply_omp(const Matrix& a, const Vector& x) {
    if (a.cols() != x.size()) {
        throw std::invalid_argument("Matrix-vector multiplication: incompatible dimensions");
    }

    Vector result(a.rows(), 0.0);
    const auto row_count = static_cast<long long>(a.rows());
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < row_count; ++i) {
        double sum = 0.0;
        for (std::size_t j = 0; j < a.cols(); ++j) {
            sum += a(static_cast<std::size_t>(i), j) * x[j];
        }
        result[static_cast<std::size_t>(i)] = sum;
    }
    return result;
}

// ------------------------------- Inversion --------------------------------

namespace detail {

inline Matrix inverse_impl(const Matrix& input, bool use_openmp, double tolerance) {
    if (!input.is_square() || input.rows() == 0) {
        throw std::invalid_argument("Matrix inversion requires a non-empty square matrix");
    }
    if (tolerance <= 0.0) throw std::invalid_argument("Tolerance must be positive");

    const std::size_t n = input.rows();
    Matrix augmented(n, 2 * n, 0.0);
    double scale = 0.0;

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            augmented(i, j) = input(i, j);
            scale = std::max(scale, std::abs(input(i, j)));
        }
        augmented(i, n + i) = 1.0;
    }

    const double pivot_tolerance = tolerance * std::max(scale, std::numeric_limits<double>::min());

    for (std::size_t pivot_col = 0; pivot_col < n; ++pivot_col) {
        // Partial pivoting: find the largest absolute element in this column.
        std::size_t pivot_row = pivot_col;
        double largest = std::abs(augmented(pivot_col, pivot_col));
        for (std::size_t row = pivot_col + 1; row < n; ++row) {
            const double candidate = std::abs(augmented(row, pivot_col));
            if (candidate > largest) {
                largest = candidate;
                pivot_row = row;
            }
        }

        if (largest <= pivot_tolerance) {
            throw std::runtime_error("Matrix is singular or numerically singular");
        }

        if (pivot_row != pivot_col) {
            for (std::size_t col = 0; col < 2 * n; ++col) {
                std::swap(augmented(pivot_row, col), augmented(pivot_col, col));
            }
        }

        const double pivot = augmented(pivot_col, pivot_col);
        if (use_openmp) {
            const auto width = static_cast<long long>(2 * n);
#pragma omp parallel for schedule(static)
            for (long long col = 0; col < width; ++col) {
                augmented(pivot_col, static_cast<std::size_t>(col)) /= pivot;
            }
        } else {
            for (std::size_t col = 0; col < 2 * n; ++col) augmented(pivot_col, col) /= pivot;
        }

        // Each row can be eliminated independently, so rows are distributed across threads.
        if (use_openmp) {
            const auto row_count = static_cast<long long>(n);
#pragma omp parallel for schedule(static)
            for (long long row_index = 0; row_index < row_count; ++row_index) {
                const std::size_t row = static_cast<std::size_t>(row_index);
                if (row == pivot_col) continue;
                const double factor = augmented(row, pivot_col);
                augmented(row, pivot_col) = 0.0;
                for (std::size_t col = pivot_col + 1; col < 2 * n; ++col) {
                    augmented(row, col) -= factor * augmented(pivot_col, col);
                }
            }
        } else {
            for (std::size_t row = 0; row < n; ++row) {
                if (row == pivot_col) continue;
                const double factor = augmented(row, pivot_col);
                augmented(row, pivot_col) = 0.0;
                for (std::size_t col = pivot_col + 1; col < 2 * n; ++col) {
                    augmented(row, col) -= factor * augmented(pivot_col, col);
                }
            }
        }
    }

    Matrix result(n, n, 0.0);
    if (use_openmp) {
        const auto row_count = static_cast<long long>(n);
#pragma omp parallel for schedule(static)
        for (long long row = 0; row < row_count; ++row) {
            for (std::size_t col = 0; col < n; ++col) {
                result(static_cast<std::size_t>(row), col) =
                    augmented(static_cast<std::size_t>(row), n + col);
            }
        }
    } else {
        for (std::size_t row = 0; row < n; ++row) {
            for (std::size_t col = 0; col < n; ++col) result(row, col) = augmented(row, n + col);
        }
    }
    return result;
}

using Complex = std::complex<double>;

class ComplexMatrix {
public:
    ComplexMatrix() = default;
    explicit ComplexMatrix(std::size_t n, Complex value = Complex{})
        : n_(n), data_(n * n, value) {}

    std::size_t size() const noexcept { return n_; }
    Complex& operator()(std::size_t r, std::size_t c) noexcept { return data_[r * n_ + c]; }
    const Complex& operator()(std::size_t r, std::size_t c) const noexcept { return data_[r * n_ + c]; }

    static ComplexMatrix identity(std::size_t n) {
        ComplexMatrix result(n);
        for (std::size_t i = 0; i < n; ++i) result(i, i) = Complex(1.0, 0.0);
        return result;
    }

private:
    std::size_t n_ = 0;
    std::vector<Complex> data_;
};

inline double vector_norm(const std::vector<Complex>& x) {
    long double sum = 0.0L;
    for (const auto& value : x) sum += static_cast<long double>(std::norm(value));
    return std::sqrt(static_cast<double>(sum));
}

// Reduce A to upper Hessenberg form using unitary Householder similarities.
inline void hessenberg_reduce(ComplexMatrix& a, bool use_openmp) {
    const std::size_t n = a.size();
    for (std::size_t k = 0; k + 2 < n; ++k) {
        std::vector<Complex> v(n - k - 1);
        for (std::size_t i = 0; i < v.size(); ++i) v[i] = a(k + 1 + i, k);

        const double norm_x = vector_norm(v);
        if (norm_x == 0.0) continue;

        const Complex x0 = v[0];
        const Complex phase = std::abs(x0) == 0.0 ? Complex(1.0, 0.0) : x0 / std::abs(x0);
        const Complex alpha = -phase * norm_x;
        v[0] -= alpha;

        long double v_norm_sq = 0.0L;
        for (const auto& value : v) v_norm_sq += static_cast<long double>(std::norm(value));
        if (v_norm_sq == 0.0L) continue;
        const double beta = 2.0 / static_cast<double>(v_norm_sq);

        // Left multiplication: A <- H*A. Columns are independent.
        if (use_openmp) {
            const auto column_count = static_cast<long long>(n - k);
#pragma omp parallel for schedule(static)
            for (long long jj = 0; jj < column_count; ++jj) {
                const std::size_t j = k + static_cast<std::size_t>(jj);
                Complex dot{};
                for (std::size_t r = 0; r < v.size(); ++r) {
                    dot += std::conj(v[r]) * a(k + 1 + r, j);
                }
                for (std::size_t r = 0; r < v.size(); ++r) {
                    a(k + 1 + r, j) -= beta * v[r] * dot;
                }
            }
        } else {
            for (std::size_t j = k; j < n; ++j) {
                Complex dot{};
                for (std::size_t r = 0; r < v.size(); ++r) dot += std::conj(v[r]) * a(k + 1 + r, j);
                for (std::size_t r = 0; r < v.size(); ++r) a(k + 1 + r, j) -= beta * v[r] * dot;
            }
        }

        // Right multiplication: A <- A*H. Rows are independent.
        if (use_openmp) {
            const auto row_count = static_cast<long long>(n);
#pragma omp parallel for schedule(static)
            for (long long ii = 0; ii < row_count; ++ii) {
                const std::size_t i = static_cast<std::size_t>(ii);
                Complex dot{};
                for (std::size_t r = 0; r < v.size(); ++r) dot += a(i, k + 1 + r) * v[r];
                for (std::size_t r = 0; r < v.size(); ++r) {
                    a(i, k + 1 + r) -= beta * dot * std::conj(v[r]);
                }
            }
        } else {
            for (std::size_t i = 0; i < n; ++i) {
                Complex dot{};
                for (std::size_t r = 0; r < v.size(); ++r) dot += a(i, k + 1 + r) * v[r];
                for (std::size_t r = 0; r < v.size(); ++r) a(i, k + 1 + r) -= beta * dot * std::conj(v[r]);
            }
        }

        a(k + 1, k) = alpha;
        for (std::size_t i = k + 2; i < n; ++i) a(i, k) = Complex{};
    }
}

// Householder QR factorization B = Q*R for a dense complex square matrix.
inline void qr_factorization(const ComplexMatrix& b,
                             ComplexMatrix& q,
                             ComplexMatrix& r,
                             bool use_openmp) {
    const std::size_t n = b.size();
    q = ComplexMatrix::identity(n);
    r = b;

    for (std::size_t k = 0; k + 1 < n; ++k) {
        std::vector<Complex> v(n - k);
        for (std::size_t i = 0; i < v.size(); ++i) v[i] = r(k + i, k);

        const double norm_x = vector_norm(v);
        if (norm_x == 0.0) continue;

        const Complex x0 = v[0];
        const Complex phase = std::abs(x0) == 0.0 ? Complex(1.0, 0.0) : x0 / std::abs(x0);
        const Complex alpha = -phase * norm_x;
        v[0] -= alpha;

        long double v_norm_sq = 0.0L;
        for (const auto& value : v) v_norm_sq += static_cast<long double>(std::norm(value));
        if (v_norm_sq == 0.0L) continue;
        const double beta = 2.0 / static_cast<double>(v_norm_sq);

        // R <- H*R. Each column is independent.
        if (use_openmp) {
            const auto column_count = static_cast<long long>(n - k);
#pragma omp parallel for schedule(static)
            for (long long jj = 0; jj < column_count; ++jj) {
                const std::size_t j = k + static_cast<std::size_t>(jj);
                Complex dot{};
                for (std::size_t t = 0; t < v.size(); ++t) dot += std::conj(v[t]) * r(k + t, j);
                for (std::size_t t = 0; t < v.size(); ++t) r(k + t, j) -= beta * v[t] * dot;
            }
        } else {
            for (std::size_t j = k; j < n; ++j) {
                Complex dot{};
                for (std::size_t t = 0; t < v.size(); ++t) dot += std::conj(v[t]) * r(k + t, j);
                for (std::size_t t = 0; t < v.size(); ++t) r(k + t, j) -= beta * v[t] * dot;
            }
        }

        // Q <- Q*H. Each row is independent.
        if (use_openmp) {
            const auto row_count = static_cast<long long>(n);
#pragma omp parallel for schedule(static)
            for (long long ii = 0; ii < row_count; ++ii) {
                const std::size_t i = static_cast<std::size_t>(ii);
                Complex dot{};
                for (std::size_t t = 0; t < v.size(); ++t) dot += q(i, k + t) * v[t];
                for (std::size_t t = 0; t < v.size(); ++t) q(i, k + t) -= beta * dot * std::conj(v[t]);
            }
        } else {
            for (std::size_t i = 0; i < n; ++i) {
                Complex dot{};
                for (std::size_t t = 0; t < v.size(); ++t) dot += q(i, k + t) * v[t];
                for (std::size_t t = 0; t < v.size(); ++t) q(i, k + t) -= beta * dot * std::conj(v[t]);
            }
        }

        r(k, k) = alpha;
        for (std::size_t i = k + 1; i < n; ++i) r(i, k) = Complex{};
    }
}

inline Complex wilkinson_shift(const ComplexMatrix& h, std::size_t active_size) {
    const Complex a = h(active_size - 2, active_size - 2);
    const Complex b = h(active_size - 2, active_size - 1);
    const Complex c = h(active_size - 1, active_size - 2);
    const Complex d = h(active_size - 1, active_size - 1);

    const Complex discriminant = std::sqrt((a - d) * (a - d) + Complex(4.0, 0.0) * b * c);
    const Complex lambda1 = (a + d + discriminant) / Complex(2.0, 0.0);
    const Complex lambda2 = (a + d - discriminant) / Complex(2.0, 0.0);
    return std::abs(lambda1 - d) <= std::abs(lambda2 - d) ? lambda1 : lambda2;
}

inline void shifted_qr_step(ComplexMatrix& h,
                            std::size_t active_size,
                            bool use_openmp) {
    ComplexMatrix shifted(active_size);
    for (std::size_t i = 0; i < active_size; ++i) {
        for (std::size_t j = 0; j < active_size; ++j) {
            shifted(i, j) = h(i, j);
        }
    }

    const Complex shift = wilkinson_shift(h, active_size);
    for (std::size_t i = 0; i < active_size; ++i) shifted(i, i) -= shift;

    ComplexMatrix q, r;
    qr_factorization(shifted, q, r, use_openmp);

    // Similarity step: H_next = R*Q + shift*I. R is upper triangular.
    if (use_openmp) {
        const auto row_count = static_cast<long long>(active_size);
#pragma omp parallel for schedule(static)
        for (long long ii = 0; ii < row_count; ++ii) {
            const std::size_t i = static_cast<std::size_t>(ii);
            for (std::size_t j = 0; j < active_size; ++j) {
                Complex sum{};
                for (std::size_t k = i; k < active_size; ++k) sum += r(i, k) * q(k, j);
                h(i, j) = sum + (i == j ? shift : Complex{});
            }
        }
    } else {
        for (std::size_t i = 0; i < active_size; ++i) {
            for (std::size_t j = 0; j < active_size; ++j) {
                Complex sum{};
                for (std::size_t k = i; k < active_size; ++k) sum += r(i, k) * q(k, j);
                h(i, j) = sum + (i == j ? shift : Complex{});
            }
        }
    }

    // The exact QR similarity preserves Hessenberg form. Remove round-off fill below it.
    for (std::size_t i = 0; i < active_size; ++i) {
        for (std::size_t j = 0; j + 1 < i; ++j) h(i, j) = Complex{};
    }
}

inline bool is_finite(const Matrix& matrix) {
    for (double value : matrix.data()) {
        if (!std::isfinite(value)) return false;
    }
    return true;
}

} // namespace detail

inline Matrix inverse_serial(const Matrix& matrix, double tolerance = 1e-12) {
    return detail::inverse_impl(matrix, false, tolerance);
}

inline Matrix inverse_omp(const Matrix& matrix, double tolerance = 1e-12) {
    return detail::inverse_impl(matrix, true, tolerance);
}

// ------------------------ General eigenvalue problem ----------------------

struct EigenResult {
    std::vector<std::complex<double>> values;
    std::size_t iterations = 0;
    bool converged = false;
};

// Shifted complex QR algorithm. The real input is converted to complex arithmetic,
// so real matrices with complex-conjugate eigenvalue pairs are supported.
// This implementation first reduces the matrix to Hessenberg form, then uses
// Wilkinson shifts and deflation of small subdiagonal entries.
inline EigenResult eigenvalues_qr_impl(const Matrix& matrix,
                                      bool use_openmp,
                                      double tolerance = 1e-12,
                                      std::size_t max_iterations = 0) {
    if (!matrix.is_square() || matrix.rows() == 0) {
        throw std::invalid_argument("Eigenvalues require a non-empty square matrix");
    }
    if (tolerance <= 0.0) throw std::invalid_argument("Tolerance must be positive");
    if (!detail::is_finite(matrix)) throw std::invalid_argument("Matrix entries must be finite");

    const std::size_t n = matrix.rows();
    detail::ComplexMatrix h(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) h(i, j) = {matrix(i, j), 0.0};
    }

    if (max_iterations == 0) max_iterations = std::max<std::size_t>(1000, 1000 * n);

    detail::hessenberg_reduce(h, use_openmp);

    EigenResult result;
    result.values.reserve(n);
    std::size_t active = n;

    while (active > 1 && result.iterations < max_iterations) {
        const double subdiagonal = std::abs(h(active - 1, active - 2));
        const double local_scale = std::abs(h(active - 2, active - 2)) +
                                   std::abs(h(active - 1, active - 1));
        const double threshold = tolerance * std::max(local_scale, std::numeric_limits<double>::min());

        if (subdiagonal <= threshold) {
            h(active - 1, active - 2) = {};
            --active;
            continue;
        }

        detail::shifted_qr_step(h, active, use_openmp);
        ++result.iterations;
    }

    if (active == 1) result.converged = true;

    // Do not expose the diagonal of an unconverged Hessenberg block as eigenvalues:
    // those diagonal entries are not guaranteed to be spectral approximations.
    if (!result.converged) return result;

    // The diagonal of the converged triangular matrix contains all eigenvalues.
    for (std::size_t i = 0; i < n; ++i) result.values.push_back(h(i, i));

    std::sort(result.values.begin(), result.values.end(),
              [](const std::complex<double>& a, const std::complex<double>& b) {
                  if (a.real() != b.real()) return a.real() < b.real();
                  return a.imag() < b.imag();
              });
    return result;
}

inline EigenResult eigenvalues_qr_serial(const Matrix& matrix,
                                         double tolerance = 1e-12,
                                         std::size_t max_iterations = 0) {
    return eigenvalues_qr_impl(matrix, false, tolerance, max_iterations);
}

inline EigenResult eigenvalues_qr_omp(const Matrix& matrix,
                                      double tolerance = 1e-12,
                                      std::size_t max_iterations = 0) {
    return eigenvalues_qr_impl(matrix, true, tolerance, max_iterations);
}

// The overloaded operators use the OpenMP implementations by default.
inline Matrix operator*(const Matrix& a, const Matrix& b) { return multiply_omp(a, b); }
inline Vector operator*(const Matrix& a, const Vector& x) { return multiply_omp(a, x); }
inline Matrix inverse(const Matrix& matrix) { return inverse_omp(matrix); }

} // namespace linalg
