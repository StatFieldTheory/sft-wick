"""Independent covariance references for the two v0.8.0 default changes."""

from math import exp, expm1

from scipy.integrate import quad


def integrate(function, upper, points=()):
    return quad(function, 0.0, upper, points=points, epsabs=1e-17, epsrel=1e-13)[0]


def demo1_covariance(s, t):
    """Unit-rate OU response convolved with the exponential noise covariance."""
    s, t = sorted((s, t))
    inverse_width = 1.0 / 0.3

    def integral_exp(rate):
        return expm1(rate * s) / rate

    positive = 1.0 + inverse_width
    negative = 1.0 - inverse_width
    early = (integral_exp(2.0) - integral_exp(negative)) / positive
    late = (exp(negative * t) * integral_exp(positive) - integral_exp(2.0)) / negative
    return 0.05 * exp(-s - t) * (early + late)


def demo1_reference():
    time = 0.35
    spatial_factor = exp(-0.5)

    def first_first(s, t):
        covariance = demo1_covariance(s, t)
        return exp(s + t - 2.0 * time) * (
            demo1_covariance(s, s) * demo1_covariance(t, t)
            + 2.0 * (spatial_factor * covariance) ** 2
        )

    def second_zero(s, t):
        return exp(t - time) * demo1_covariance(s, t) * spatial_factor * demo1_covariance(t, time)

    # Picard (1,1) contribution on the square and (2,0)+(0,2) on the triangle.
    first = integrate(lambda s: integrate(lambda t: first_first(s, t), time, [s]), time)
    second = 4.0 * integrate(lambda s: integrate(lambda t: second_zero(s, t), s), time)
    return spatial_factor * demo1_covariance(time, time), first + second


def gaussian_reference():
    time, gamma, amplitude, width = 1.3, 0.7, 0.8, 0.45

    def lag_integrand(lag):
        return (amplitude / gamma) * exp(-gamma * lag - 0.5 * (lag / width) ** 2) * (
            -expm1(-2.0 * gamma * (time - lag))
        )

    # Split the two-time square and integrate the earlier noise time at fixed lag.
    return integrate(lag_integrand, time)


if __name__ == "__main__":
    print("Demo 1 reference, orders 0 and 2:", demo1_reference())
    print("Gaussian reference, order 0:", gaussian_reference())
