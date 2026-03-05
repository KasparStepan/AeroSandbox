import aerosandbox.numpy as np


def calculate_induced_velocity_line_doublet(
    x_field: float | np.ndarray,
    y_field: float | np.ndarray,
    z_field: float | np.ndarray,
    x_a: float | np.ndarray,
    y_a: float | np.ndarray,
    z_a: float | np.ndarray,
    x_b: float | np.ndarray,
    y_b: float | np.ndarray,
    z_b: float | np.ndarray,
    mu_y: float | np.ndarray = 0,
    mu_z: float | np.ndarray = 0,
    viscous_radius: float = 1e-8,
) -> tuple[float | np.ndarray, float | np.ndarray, float | np.ndarray]:
    """
    Calculates the induced velocity at a field point due to a uniform-strength line doublet
    distributed along the segment from point A to point B.

    A line doublet models the crossflow effect of a body at angle of attack. When a slender body
    (fuselage) is at an angle of attack, the flow around it can be modeled as a uniform doublet
    distribution along the body axis. The doublet strength is related to the cross-sectional area
    and the crossflow velocity component.

    For a slender body of revolution with cross-sectional area A(x) in a crossflow with
    velocity V_crossflow, the doublet strength per unit length is:

        mu = V_crossflow * A(x) / pi

    The doublet can be oriented in any direction perpendicular to the body axis. We decompose
    it into y and z components (mu_y and mu_z).

    The velocity induced by a doublet line segment is computed by differentiating the point-source
    potential in the doublet direction, then integrating along the segment. For a uniform-strength
    doublet along segment A->B, the induced velocity at point P is the derivative of the line-source
    potential with respect to the doublet direction.

    This is equivalent to a pair of closely-spaced line sources of opposite sign, displaced in
    the doublet direction. We use this interpretation for numerical computation.

    This function uses elementwise NumPy ufunc operations for CasADi compatibility.

    Args:
        x_field, y_field, z_field: Coordinates of the field point(s).
        x_a, y_a, z_a: Coordinates of the start of the line doublet segment.
        x_b, y_b, z_b: Coordinates of the end of the line doublet segment.
        mu_y: Doublet strength component in the y-direction [m^3/s].
            For a fuselage at angle of attack: mu_y = 0 (no sideslip component)
        mu_z: Doublet strength component in the z-direction [m^3/s].
            For a fuselage at angle of attack: mu_z = V_crossflow_z * A(x) / pi
        viscous_radius: Regularization radius to prevent singularity.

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

    # Distances from field point to endpoints
    norm_r_a_sq = r_a_x ** 2 + r_a_y ** 2 + r_a_z ** 2 + viscous_radius ** 2
    norm_r_b_sq = r_b_x ** 2 + r_b_y ** 2 + r_b_z ** 2 + viscous_radius ** 2

    norm_r_a = norm_r_a_sq ** 0.5
    norm_r_b = norm_r_b_sq ** 0.5

    # The velocity induced by a doublet is the gradient of the doublet potential.
    # For a point doublet at the origin with moment mu_vec:
    #   phi = (mu_vec . r) / (4 * pi * |r|^3)
    #   v = grad(phi) = (1 / 4pi) * [ (3 * (mu . r) * r / |r|^5) - (mu / |r|^3) ]
    #
    # For a line doublet (uniform strength from A to B), we integrate the point doublet
    # formula. Instead of full analytic integration (complex), we use a multi-point
    # Gauss-Legendre quadrature along the segment for accuracy with CasADi compatibility.
    #
    # Using 4-point Gauss-Legendre quadrature (exact for polynomials up to degree 7)

    # Gauss-Legendre nodes and weights on [-1, 1]
    gl_nodes = np.array([
        -0.8611363115940526,
        -0.3399810435848563,
         0.3399810435848563,
         0.8611363115940526,
    ])
    gl_weights = np.array([
        0.3478548451374538,
        0.6521451548625461,
        0.6521451548625461,
        0.3478548451374538,
    ])

    # Segment midpoint and half-length
    mid_x = (np.add(x_a, x_b)) * 0.5
    mid_y = (np.add(y_a, y_b)) * 0.5
    mid_z = (np.add(z_a, z_b)) * 0.5

    half_d_x = (np.add(x_b, -x_a)) * 0.5
    half_d_y = (np.add(y_b, -y_a)) * 0.5
    half_d_z = (np.add(z_b, -z_a)) * 0.5

    # Segment length
    segment_length = (
        (np.add(x_b, -x_a)) ** 2 +
        (np.add(y_b, -y_a)) ** 2 +
        (np.add(z_b, -z_a)) ** 2
    ) ** 0.5

    # Initialize velocity accumulator
    u = np.zeros_like(np.add(x_field, np.multiply(0, x_a)))
    v = np.zeros_like(u)
    w = np.zeros_like(u)

    for i in range(4):
        t = gl_nodes[i]
        wt = gl_weights[i]

        # Quadrature point along the segment
        q_x = mid_x + t * half_d_x
        q_y = mid_y + t * half_d_y
        q_z = mid_z + t * half_d_z

        # Vector from quadrature point to field point
        rx = np.add(x_field, -q_x)
        ry = np.add(y_field, -q_y)
        rz = np.add(z_field, -q_z)

        r_sq = rx ** 2 + ry ** 2 + rz ** 2 + viscous_radius ** 2
        r_norm = r_sq ** 0.5
        r_5_inv = r_sq ** (-2.5)
        r_3_inv = r_sq ** (-1.5)

        # mu dot r
        mu_dot_r = np.multiply(mu_y, ry) + np.multiply(mu_z, rz)

        # Point doublet velocity: v = (1/4pi) * [3*(mu.r)*r/|r|^5 - mu/|r|^3]
        factor_1 = 3 * mu_dot_r * r_5_inv / (4 * np.pi)
        factor_2 = r_3_inv / (4 * np.pi)

        du = factor_1 * rx
        dv = factor_1 * ry - np.multiply(mu_y, factor_2)
        dw = factor_1 * rz - np.multiply(mu_z, factor_2)

        # Weight by Gauss-Legendre weight and half-segment-length (Jacobian)
        scale = wt * segment_length * 0.5
        u = u + du * scale
        v = v + dv * scale
        w = w + dw * scale

    return u, v, w


if __name__ == "__main__":
    # Test: A doublet along x-axis from x=0 to x=1, with mu_z = 1
    # At point (0.5, 0, 1), should induce upwash (positive w) above the doublet
    u, v, w = calculate_induced_velocity_line_doublet(
        x_field=0.5,
        y_field=0.0,
        z_field=1.0,
        x_a=0.0, y_a=0.0, z_a=0.0,
        x_b=1.0, y_b=0.0, z_b=0.0,
        mu_y=0.0,
        mu_z=1.0,
        viscous_radius=1e-8,
    )
    print(f"Line doublet test at (0.5, 0, 1):")
    print(f"  u = {u:.6f}")
    print(f"  v = {v:.6f}")
    print(f"  w = {w:.6f}")

    # At point (0.5, 1, 0), the z-doublet should induce no w but negative v
    u2, v2, w2 = calculate_induced_velocity_line_doublet(
        x_field=0.5,
        y_field=1.0,
        z_field=0.0,
        x_a=0.0, y_a=0.0, z_a=0.0,
        x_b=1.0, y_b=0.0, z_b=0.0,
        mu_y=0.0,
        mu_z=1.0,
        viscous_radius=1e-8,
    )
    print(f"\nLine doublet test at (0.5, 1, 0):")
    print(f"  u = {u2:.6f}")
    print(f"  v = {v2:.6f}")
    print(f"  w = {w2:.6f}")
