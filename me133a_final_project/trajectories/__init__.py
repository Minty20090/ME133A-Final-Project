import numpy as np

from me133a_final_project.types import Real, Vec3


def linear_pos_spline(t: Real, duration: Real, p0: Vec3, pf: Vec3) -> Vec3:
    s = t / duration
    p = p0 + s * (pf - p0)
    v = (pf - p0) / duration
    return p, v


def quadratic_pos_spline(t: Real, duration: Real, p0: Vec3, v0: Vec3, pf: Vec3) -> Vec3:
    s = t / duration
    p = p0 + v0 * t * (1 - s) + s ** 2 * (pf - p0)
    v = v0 * (1 - 2 * s) + 2 / duration * s * (pf - p0)
    return p, v


def damped_quadratic_pos_spline(t, duration: Real, p0: Vec3, v0: Vec3, pf: Vec3,
                                damping: Real) -> Vec3:
    s = np.exp(-damping * t)
    p_quad, v_quad = quadratic_pos_spline(t, duration, p0, v0, pf)
    p_lin, v_lin = linear_pos_spline(t, duration, p0, pf)
    p = p_quad * s + p_lin * (1 - s)
    v = v_quad * s + v_lin * (1 - s) - damping * s * p_quad - damping * s * p_lin
    return p, v
