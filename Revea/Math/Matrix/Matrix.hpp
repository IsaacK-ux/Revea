#pragma once
#include <vector>
#include <cstdlib>
#include <stdexcept>
#include <iostream>
#include <cmath>

namespace Revea {

class Matrix {
public:
    Matrix(size_t rows, size_t cols, double initVal = 0.0)
        : rows(rows), cols(cols), data(rows * cols, initVal) {}

    double& at(size_t r, size_t c) {
        return data[r * cols + c];
    }

    double at(size_t r, size_t c) const {
        return data[r * cols + c];
    }

    size_t numRows() const { return rows; }
    size_t numCols() const { return cols; }

    void randomize(double lo = -1.0, double hi = 1.0) {
        for (auto& v : data)
            v = lo + ((double)rand() / RAND_MAX) * (hi - lo);
    }

    void zero() {
        for (auto& v : data) v = 0.0;
    }

    void addInPlace(const Matrix& other) {
        for (size_t i = 0; i < data.size(); ++i)
            data[i] += other.data[i];
    }

    // Matrix multiply: this * other
    Matrix multiply(const Matrix& other) const {
        if (cols != other.rows)
            throw std::runtime_error("Matrix dimension mismatch in multiply");

        Matrix result(rows, other.cols);
        for (size_t i = 0; i < rows; ++i)
            for (size_t j = 0; j < other.cols; ++j) {
                double sum = 0.0;
                for (size_t k = 0; k < cols; ++k)
                    sum += at(i, k) * other.at(k, j);
                result.at(i, j) = sum;
            }
        return result;
    }

    Matrix add(const Matrix& other) const {
        if (rows != other.rows || cols != other.cols)
            throw std::runtime_error("Matrix dimension mismatch in add");

        Matrix result(rows, cols);
        for (size_t i = 0; i < data.size(); ++i)
            result.data[i] = data[i] + other.data[i];
        return result;
    }

    Matrix transpose() const {
        Matrix result(cols, rows);
        for (size_t i = 0; i < rows; ++i)
            for (size_t j = 0; j < cols; ++j)
                result.at(j, i) = at(i, j);
        return result;
    }

    // Apply a function elementwise (e.g. sigmoid, ReLU)
    Matrix apply(double (*func)(double)) const {
        Matrix result(rows, cols);
        for (size_t i = 0; i < data.size(); ++i)
            result.data[i] = func(data[i]);
        return result;
    }

    Matrix softmax() const {
        Matrix result(rows, cols);
        double maxVal = data[0];
        for (double v : data) if (v > maxVal) maxVal = v; // numerical stability

        double sum = 0.0;
        for (size_t i = 0; i < data.size(); ++i) {
            result.data[i] = std::exp(data[i] - maxVal);
            sum += result.data[i];
        }
        for (auto& v : result.data)
            v /= sum;

        return result;
    }

    void print() const {
        for (size_t i = 0; i < rows; ++i) {
            for (size_t j = 0; j < cols; ++j)
                std::cout << at(i, j) << " ";
            std::cout << "\n";
        }
    }

private:
    size_t rows, cols;
    std::vector<double> data;
};

} // namespace Revea