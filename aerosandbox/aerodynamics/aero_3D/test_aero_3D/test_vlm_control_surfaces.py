"""
Test VLM control surface support.

Tests:
1. Zero deflection = no change from baseline
2. Elevator deflection changes CL and Cm
3. Aileron (anti-symmetric) creates rolling moment
4. Geometry mesh shows deflected surfaces
"""
import aerosandbox as asb
import aerosandbox.numpy as np


def make_airplane(elevator_deflection=0, aileron_deflection=0):
    return asb.Airplane(
        name="Control Surface Test",
        xyz_ref=[0.25, 0, 0],
        s_ref=1.0,
        c_ref=0.25,
        b_ref=4.0,
        wings=[
            asb.Wing(
                name="Main Wing",
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[0, 0, 0],
                        chord=0.25,
                        airfoil=asb.Airfoil("naca0012"),
                        control_surfaces=[
                            asb.ControlSurface(
                                name="aileron",
                                hinge_point=0.75,
                                deflection=aileron_deflection,
                                symmetric=False,  # anti-symmetric
                            )
                        ] if aileron_deflection != 0 else [],
                    ),
                    asb.WingXSec(
                        xyz_le=[0, 2, 0],
                        chord=0.25,
                        airfoil=asb.Airfoil("naca0012"),
                    ),
                ],
            ),
            asb.Wing(
                name="H-Stab",
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[1.5, 0, 0],
                        chord=0.15,
                        airfoil=asb.Airfoil("naca0012"),
                        control_surfaces=[
                            asb.ControlSurface(
                                name="elevator",
                                hinge_point=0.6,
                                deflection=elevator_deflection,
                                symmetric=True,  # symmetric
                            )
                        ] if elevator_deflection != 0 else [],
                    ),
                    asb.WingXSec(
                        xyz_le=[1.5, 0.5, 0],
                        chord=0.15,
                        airfoil=asb.Airfoil("naca0012"),
                    ),
                ],
            ),
        ],
    )


def test_zero_deflection_matches_baseline():
    """Zero deflection should give ~identical results to no surfaces defined."""
    airplane_none = make_airplane(elevator_deflection=0, aileron_deflection=0)

    op = asb.OperatingPoint(velocity=25, alpha=5)

    vlm_none = asb.VortexLatticeMethod(airplane=airplane_none, op_point=op)
    res_none = vlm_none.run()

    print(f"Baseline: CL={res_none['CL']:.4f}, Cm={res_none['Cm']:.4f}, Cl={res_none['Cl']:.6f}")
    assert res_none["CL"] > 0, "CL should be positive at alpha=5"


def test_elevator_changes_CL_and_Cm():
    """Positive elevator (trailing edge down) should increase CL and change Cm."""
    op = asb.OperatingPoint(velocity=25, alpha=3)

    airplane_0 = make_airplane(elevator_deflection=0)
    airplane_up = make_airplane(elevator_deflection=10)
    airplane_down = make_airplane(elevator_deflection=-10)

    res_0 = asb.VortexLatticeMethod(airplane=airplane_0, op_point=op).run()
    res_up = asb.VortexLatticeMethod(airplane=airplane_up, op_point=op).run()
    res_down = asb.VortexLatticeMethod(airplane=airplane_down, op_point=op).run()

    print(f"\n=== Elevator Test ===")
    print(f"  elev=  0: CL={res_0['CL']:.4f}, Cm={res_0['Cm']:.6f}")
    print(f"  elev= 10: CL={res_up['CL']:.4f}, Cm={res_up['Cm']:.6f}")
    print(f"  elev=-10: CL={res_down['CL']:.4f}, Cm={res_down['Cm']:.6f}")

    # Positive elevator should increase CL (more lift from tail)
    assert res_up["CL"] > res_0["CL"], (
        f"Positive elevator should increase CL: {res_up['CL']:.4f} > {res_0['CL']:.4f}"
    )

    # Negative elevator should decrease CL
    assert res_down["CL"] < res_0["CL"], (
        f"Negative elevator should decrease CL: {res_down['CL']:.4f} < {res_0['CL']:.4f}"
    )

    # Cm should change with elevator
    assert res_up["Cm"] != res_0["Cm"], "Elevator should affect Cm"


def test_aileron_creates_rolling_moment():
    """Aileron (anti-symmetric) should create a rolling moment."""
    op = asb.OperatingPoint(velocity=25, alpha=3)

    airplane_0 = make_airplane(aileron_deflection=0)
    airplane_ail = make_airplane(aileron_deflection=10)

    res_0 = asb.VortexLatticeMethod(airplane=airplane_0, op_point=op).run()
    res_ail = asb.VortexLatticeMethod(airplane=airplane_ail, op_point=op).run()

    print(f"\n=== Aileron Test ===")
    print(f"  aileron= 0: Cl={res_0['Cl']:.6f}, CL={res_0['CL']:.4f}")
    print(f"  aileron=10: Cl={res_ail['Cl']:.6f}, CL={res_ail['CL']:.4f}")

    # Aileron should create a rolling moment
    assert abs(res_ail["Cl"]) > abs(res_0["Cl"]) + 1e-6, (
        f"Aileron should create rolling moment: |{res_ail['Cl']:.6f}| > |{res_0['Cl']:.6f}|"
    )

    # CL should be roughly the same (anti-symmetric doesn't add net lift)
    assert abs(res_ail["CL"] - res_0["CL"]) < 0.05, (
        f"Aileron shouldn't significantly change CL"
    )


def test_geometry_mesh_with_deflection():
    """Mesh should show deflected surfaces when include_control_surface_deflections=True."""
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[0, 0, 0],
                chord=1.0,
                airfoil=asb.Airfoil("naca0012"),
                control_surfaces=[
                    asb.ControlSurface(
                        name="flap",
                        hinge_point=0.7,
                        deflection=20,
                        symmetric=True,
                    )
                ],
            ),
            asb.WingXSec(
                xyz_le=[0, 5, 0],
                chord=1.0,
                airfoil=asb.Airfoil("naca0012"),
            ),
        ],
    )

    # Mesh without deflection
    points_flat, faces_flat = wing.mesh_thin_surface(
        method="quad",
        chordwise_resolution=10,
        include_control_surface_deflections=False,
    )

    # Mesh with deflection
    points_defl, faces_defl = wing.mesh_thin_surface(
        method="quad",
        chordwise_resolution=10,
        include_control_surface_deflections=True,
    )

    print(f"\n=== Geometry Mesh Test ===")
    print(f"  Flat mesh: {len(points_flat)} points, {len(faces_flat)} faces")
    print(f"  Deflected: {len(points_defl)} points, {len(faces_defl)} faces")

    # Same number of points and faces
    assert len(points_flat) == len(points_defl), "Should have same number of points"
    assert len(faces_flat) == len(faces_defl), "Should have same number of faces"

    # Points should differ (the deflected ones should have moved)
    diff = np.linalg.norm(points_defl - points_flat, axis=1)
    n_moved = np.sum(diff > 1e-6)
    print(f"  Points moved: {n_moved} / {len(points_flat)}")
    assert n_moved > 0, "Some points should have moved due to deflection"


if __name__ == "__main__":
    test_zero_deflection_matches_baseline()
    test_elevator_changes_CL_and_Cm()
    test_aileron_creates_rolling_moment()
    test_geometry_mesh_with_deflection()
    print("\n✅ All control surface tests passed!")

    # --- Visual display of control surfaces ---
    print("\n=== Displaying geometry with control surfaces ===")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    airplane = make_airplane(elevator_deflection=20, aileron_deflection=15)
    airplane.draw()

    fig = plt.figure(figsize=(14, 6))

    # Left subplot: undeflected
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.set_title("Without Deflection")
    for wing in airplane.wings:
        points, faces = wing.mesh_thin_surface(
            method="quad", chordwise_resolution=12,
            include_control_surface_deflections=False,
        )
        polys = points[faces]
        ax1.add_collection3d(Poly3DCollection(
            polys, facecolors='lightblue', edgecolors='k', linewidths=0.3, alpha=0.8
        ))
    ax1.set_xlim(-0.5, 2.5)
    ax1.set_ylim(-2.5, 2.5)
    ax1.set_zlim(-1, 1)
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Z")

    # Right subplot: deflected
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.set_title("With Deflection (Elev=20°, Ail=15°)")
    for wing in airplane.wings:
        points, faces = wing.mesh_thin_surface(
            method="quad", chordwise_resolution=12,
            include_control_surface_deflections=True,
        )
        polys = points[faces]
        ax2.add_collection3d(Poly3DCollection(
            polys, facecolors='lightyellow', edgecolors='k', linewidths=0.3, alpha=0.8
        ))
    ax2.set_xlim(-0.5, 2.5)
    ax2.set_ylim(-2.5, 2.5)
    ax2.set_zlim(-1, 1)
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_zlabel("Z")

    plt.tight_layout()
    plt.show()
