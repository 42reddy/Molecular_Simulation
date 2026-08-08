#ifndef VECTOR3_H
#define VECTOR3_H

#include <cmath>
#include <iostream>

struct Vector3 {
    double x, y, z;

    Vector3(double x = 0, double y = 0, double z = 0) : x(x), y(y), z(z) {}

    Vector3 operator+(const Vector3& v) const {
        return Vector3(x + v.x, y + v.y, z + v.z);
    }

    Vector3 operator-(const Vector3& v) const {
        return Vector3(x - v.x, y - v.y, z - v.z);
    }

    Vector3 operator-() const {
        return Vector3(-x, -y, -z);
    }

    Vector3 operator*(double s) const {
        return Vector3(x * s, y * s, z * s);
    }

    Vector3 operator/(double s) const {
        double inv_s = 1.0 / s;
        return Vector3(x * inv_s, y * inv_s, z * inv_s);
    }

    Vector3& operator+=(const Vector3& v) {
        x += v.x; y += v.y; z += v.z;
        return *this;
    }

    Vector3& operator-=(const Vector3& v) {
        x -= v.x; y -= v.y; z -= v.z;
        return *this;
    }

    Vector3& operator*=(double s) {
        x *= s; y *= s; z *= s;
        return *this;
    }

    double dot(const Vector3& v) const {
        return x * v.x + y * v.y + z * v.z;
    }

    Vector3 cross(const Vector3& v) const {
        return Vector3(y * v.z - z * v.y, z * v.x - x * v.z, x * v.y - y * v.x);
    }

    double norm() const {
        return std::sqrt(x * x + y * y + z * z);
    }

    double norm2() const {
        return x * x + y * y + z * z;
    }

    Vector3& normalize() {
        double n = norm();
        if (n > 0) *this *= (1.0 / n);
        return *this;
    }

    void print() const {
        std::cout << "(" << x << ", " << y << ", " << z << ")";
    }
};

#endif
