#include "linalg.hpp"

#include <complex>
#include <iomanip>
#include <iostream>

int main() {
    using namespace linalg;

    std::cout << std::fixed << std::setprecision(6);

    Matrix a{{4.0, 1.0, 2.0},
             {0.0, 3.0, -1.0},
             {2.0, 0.0, 1.0}};
    Matrix b{{1.0, 2.0, 0.0},
             {0.0, 1.0, 3.0},
             {2.0, 0.0, 1.0}};

    std::cout << "=== Matrix multiplication ===\n";
    std::cout << "A * B (OpenMP):\n" << (a * b) << "\n\n";

    std::cout << "=== Matrix-vector multiplication ===\n";
    Vector x{1.0, 2.0, -1.0};
    std::cout << "A * x = " << (a * x) << "\n\n";

    std::cout << "=== Matrix inversion ===\n";
    Matrix invertible{{4.0, 7.0},
                      {2.0, 6.0}};
    Matrix inv = inverse_omp(invertible);
    std::cout << "A inverse:\n" << inv << "\n";
    std::cout << "A * A inverse (should be identity):\n"
              << multiply_omp(invertible, inv) << "\n\n";

    std::cout << "=== Eigenvalues of a general real matrix ===\n";
    // This matrix is not symmetric. Its eigenvalues are +i and -i.
    Matrix rotation{{0.0, -1.0},
                    {1.0,  0.0}};
    EigenResult eigen = eigenvalues_qr_omp(rotation);
    std::cout << "Matrix:\n" << rotation << "\n";
    std::cout << "Eigenvalues:\n";
    for (const auto& value : eigen.values) std::cout << "  " << value << '\n';
    std::cout << "Converged: " << (eigen.converged ? "yes" : "no")
              << ", QR iterations: " << eigen.iterations << "\n\n";

    std::cout << "=== Eigenvalues of another non-symmetric matrix ===\n";
    Matrix general{{1.0, 2.0, 3.0},
                   {0.0, 4.0, 5.0},
                   {1.0, 0.0, 6.0}};
    EigenResult general_eigen = eigenvalues_qr_omp(general);
    std::cout << "Matrix:\n" << general << "\n";
    std::cout << "Eigenvalues:\n";
    for (const auto& value : general_eigen.values) std::cout << "  " << value << '\n';
    std::cout << "Converged: " << (general_eigen.converged ? "yes" : "no")
              << ", QR iterations: " << general_eigen.iterations << '\n';

    return eigen.converged && general_eigen.converged ? 0 : 1;
}
