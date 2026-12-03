from me133a_final_project.types import Real, Vec3


def quadratic_pos_spline(t: Real, duration: Real, p0: Vec3, v0: Vec3, pf: Vec3):
    s = t / duration
    p = p0 + v0 * t * (1 - s) + s ** 2 * (pf - p0)
    v = v0 * (1 - 2 * s) + 2 / duration * s * (pf - p0)
    return p, v
