import aerosandbox.numpy as np


def calculate_induced_velocity_line_source(
    x_field: float | np.ndarray,
    y_field: float | np.ndarray,
    z_field: float | np.ndarray,
    x_a: float | np.ndarray,
    y_a: float | np.ndarray,
    z_a: float | np.ndarray,
    x_b: float | np.ndarray,
    y_b: float | np.ndarray,
    z_b: float | np.ndarray,
    sigma: float | np.ndarray = 1,
    viscous_radius: float = 0,
) -> tuple[float | np.ndarray, float | np.ndarray, float | np.ndarray]:
    """
    Calculates the induced velocity at a field point due to a uniform-strength line source
    distributed along the segment from point A to point B.

    The velocity induced by a uniform line source segment is given by the closed-form
    Hess-Smith panel method result. For a line source of strength sigma per unit length
    between points A and B, the velocity at field point P is:

        V(P) = (sigma / 4pi) * integral_A^B  (P - r(t)) / |P - r(t)|^3  dt

    This has the closed-form solution:

        V(P) = (sigma / 4pi) * (r_PA / |r_PA| - r_PB / |r_PB|) / (|r_PA| * |r_PB| + r_PA . r_PB)
             * (|r_PB| + |r_PA|)  ... projected along the perpendicular direction

    More precisely, the induced velocity decomposes into:

        * An axial component (along the source line) proportional to ln(r_A / r_B)
        * A radial component proportional to (theta_B - theta_A)

    where r_A, r_B are distances from the field point to endpoints A, B, and theta_A, theta_B
    are the angles subtended.

    This function uses elementwise NumPy ufunc operations for CasADi compatibility.

    Args:
        x_field, y_field, z_field: Coordinates of the field point(s).
        x_a, y_a, z_a: Coordinates of the start of the line source segment.
        x_b, y_b, z_b: Coordinates of the end of the line source segment.
        sigma: Source strength per unit length [m^2/s]. If the source represents a
            fuselage section, sigma = V_inf * dA/dx where A is the cross-sectional area.
        viscous_radius: Regularization radius to prevent singularity at the source line.

    Returns:
        u, v, w: The x-, y-, and z-components of the induced velocity at the field point(s).
    """
    # Vectors from source endpoints to field point
    r_a_x = np.add(x_field, -x_a)
    r_a_y = np.add(y_field, -y_a)
    r_a_z = np.add(z_field, -z_a)

    r_b_x = np.add(x_field, -x_b)
    r_b_y = np.add(y_field, -y_b)
    r_b_z = np.add(z_field, -z_b)

    # Source segment direction vector (A -> B)
    d_x = np.add(x_b, -x_a)
    d_y = np.add(y_b, -y_a)
    d_z = np.add(z_b, -z_a)

    # Length of the segment
    segment_length_sq = d_x ** 2 + d_y ** 2 + d_z ** 2
    segment_length = segment_length_sq ** 0.5

    # Unit direction along the segment
    e_x = d_x / (segment_length + 1e-100)
    e_y = d_y / (segment_length + 1e-100)
    e_z = d_z / (segment_length + 1e-100)

    # Projections of r_a and r_b onto the segment direction
    r_a_dot_e = r_a_x * e_x + r_a_y * e_y + r_a_z * e_z
    r_b_dot_e = r_b_x * e_x + r_b_y * e_y + r_b_z * e_z

    # Distances from field point to endpoints
    norm_r_a_sq = r_a_x ** 2 + r_a_y ** 2 + r_a_z ** 2
    norm_r_b_sq = r_b_x ** 2 + r_b_y ** 2 + r_b_z ** 2

    norm_r_a = (norm_r_a_sq + viscous_radius ** 2) ** 0.5
    norm_r_b = (norm_r_b_sq + viscous_radius ** 2) ** 0.5

    # Perpendicular distance squared from the field point to the infinite line
    h_sq = norm_r_a_sq - r_a_dot_e ** 2
    h_sq = np.where(h_sq < 0, 0, h_sq)  # Clamp for numerical safety

    # Regularized perpendicular distance
    h = (h_sq + viscous_radius ** 2) ** 0.5

    # Perpendicular direction from the line to the field point
    # This is r_a minus its projection onto the segment direction
    perp_x = r_a_x - r_a_dot_e * e_x
    perp_y = r_a_y - r_a_dot_e * e_y
    perp_z = r_a_z - r_a_dot_e * e_z

    # Unit perpendicular direction (with regularization)
    perp_norm = (perp_x ** 2 + perp_y ** 2 + perp_z ** 2 + viscous_radius ** 2) ** 0.5
    n_x = perp_x / (perp_norm + 1e-100)
    n_y = perp_y / (perp_norm + 1e-100)
    n_z = perp_z / (perp_norm + 1e-100)

    # Radial velocity component: proportional to angle subtended
    # V_radial = sigma / (4 * pi * h) * (theta_B - theta_A)
    # where theta = atan2(h, projection_along_line)
    # For a finite segment: theta_B - theta_A = atan2(h, t_B) - atan2(h, t_A)
    # This can be computed more stably as:
    #   V_radial = sigma / (4*pi) * (r_a_dot_e / (norm_r_a * h) - r_b_dot_e / (norm_r_b * h))
    # But better use the direct difference of cos(theta) terms for stability:

    # Using the formula: V_perp = (sigma / 4pi) * (cos(theta_a) - cos(theta_b)) / h
    # where cos(theta_a) = r_a_dot_e / norm_r_a, cos(theta_b) = r_b_dot_e / norm_r_b
    cos_theta_a = r_a_dot_e / (norm_r_a + 1e-100)
    cos_theta_b = r_b_dot_e / (norm_r_b + 1e-100)

    def smoothed_inv(x):
        """Regularized inverse to prevent singularity when h -> 0."""
        if not np.all(viscous_radius == 0):
            return x / (x ** 2 + viscous_radius ** 2)
        else:
            return 1 / (x + 1e-100)

    radial_factor = np.multiply(sigma, (cos_theta_a - cos_theta_b)) * smoothed_inv(h) / (4 * np.pi)

    # Axial velocity component: proportional to ln(r_a / r_b)
    # V_axial = sigma / (4 * pi) * ln(norm_r_a / norm_r_b)
    ln_ratio = np.log((norm_r_a + 1e-100) / (norm_r_b + 1e-100))
    axial_factor = np.multiply(sigma, ln_ratio) / (4 * np.pi)

    # Total velocity = radial (along perpendicular) + axial (along segment)
    u = radial_factor * n_x + axial_factor * e_x
    v = radial_factor * n_y + axial_factor * e_y
    w = radial_factor * n_z + axial_factor * e_z

    return u, v, w


if __name__ == "__main__":
    # Quick validation: a line source along x-axis from x=0 to x=1
    # Field point at (0.5, 1, 0) — should have zero axial velocity by symmetry
    # and positive radial velocity pointing away from the line
    u, v, w = calculate_induced_velocity_line_source(
        x_field=0.5,
        y_field=1.0,
        z_field=0.0,
        x_a=0.0, y_a=0.0, z_a=0.0,
        x_b=1.0, y_b=0.0, z_b=0.0,
        sigma=1.0,
        viscous_radius=1e-8,
    )
    print(f"Line source test at (0.5, 1, 0):")
    print(f"  u = {u:.6f} (expect ~0 by symmetry)")
    print(f"  v = {v:.6f} (expect positive, radial outward)")
    print(f"  w = {w:.6f} (expect ~0)")

    # Compare with point source approximation at midpoint
    from aerosandbox.aerodynamics.aero_3D.singularities.point_source import (
        calculate_induced_velocity_point_source,
    )

    u_ps, v_ps, w_ps = calculate_induced_velocity_point_source(
        x_field=0.5,
        y_field=1.0,
        z_field=0.0,
        x_source=0.5,
        y_source=0.0,
        z_source=0.0,
        sigma=1.0,  # Total strength = sigma * length = 1.0 * 1.0 = 1.0
        viscous_radius=1e-8,
    )
    print(f"\nPoint source comparison at (0.5, 1, 0):")
    print(f"  u = {u_ps:.6f}")
    print(f"  v = {v_ps:.6f}")
    print(f"  w = {w_ps:.6f}")
