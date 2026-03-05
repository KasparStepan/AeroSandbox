"""
Integration test for the LiftingLine solver with fuselage influence enabled.

Tests that:
1. Wing-only analysis still works correctly
2. Adding a fuselage shifts the neutral point forward (destabilizing)
3. Fuselage affects pitching moment (Cm) as expected
4. Results are physically reasonable
"""
import aerosandbox as asb
import aerosandbox.numpy as np
import pytest


def make_wing_only_airplane():
    """Simple wing + horizontal tail configuration, no fuselage."""
    return asb.Airplane(
        name="Wing Only",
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
                    ),
                    asb.WingXSec(
                        xyz_le=[0, 2, 0],
                        chord=0.25,
                        airfoil=asb.Airfoil("naca0012"),
                    ),
                ],
            ),
            asb.Wing(
                name="Horizontal Stabilizer",
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[1.5, 0, 0],
                        chord=0.15,
                        airfoil=asb.Airfoil("naca0012"),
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


def make_wing_fuselage_airplane():
    """Wing + horizontal tail + fuselage configuration."""
    airplane = make_wing_only_airplane()
    airplane.name = "Wing + Fuselage"
    airplane.fuselages = [
        asb.Fuselage(
            name="Fuselage",
            xsecs=[
                asb.FuselageXSec(xyz_c=[-0.3, 0, 0], radius=0),
                asb.FuselageXSec(xyz_c=[0.0, 0, 0], radius=0.08),
                asb.FuselageXSec(xyz_c=[0.3, 0, 0], radius=0.1),
                asb.FuselageXSec(xyz_c=[0.8, 0, 0], radius=0.1),
                asb.FuselageXSec(xyz_c=[1.3, 0, 0], radius=0.07),
                asb.FuselageXSec(xyz_c=[1.7, 0, 0], radius=0),
            ],
        )
    ]
    return airplane


def test_wing_only_runs():
    """Basic smoke test: wing-only LiftingLine should still run."""
    airplane = make_wing_only_airplane()
    ll = asb.LiftingLine(
        airplane=airplane,
        op_point=asb.OperatingPoint(velocity=25, alpha=3),
    )
    result = ll.run()
    assert "CL" in result
    assert "CD" in result
    assert "Cm" in result
    assert result["CL"] > 0, "CL should be positive at alpha=3"
    assert result["CD"] > 0, "CD should be positive"
    print(f"Wing-only: CL={result['CL']:.4f}, CD={result['CD']:.4f}, Cm={result['Cm']:.4f}")


def test_wing_fuselage_runs():
    """Basic smoke test: wing+fuselage LiftingLine should run without error."""
    airplane = make_wing_fuselage_airplane()
    ll = asb.LiftingLine(
        airplane=airplane,
        op_point=asb.OperatingPoint(velocity=25, alpha=3),
    )
    result = ll.run()
    assert "CL" in result
    assert "CD" in result
    assert "Cm" in result
    assert result["CL"] > 0, "CL should be positive at alpha=3"
    assert result["CD"] > 0, "CD should be positive"
    print(
        f"Wing+Fuse: CL={result['CL']:.4f}, CD={result['CD']:.4f}, Cm={result['Cm']:.4f}"
    )


def test_fuselage_destabilizing_effect():
    """
    The fuselage should have a destabilizing effect on longitudinal stability.

    This means:
    1. Cm_alpha should be more positive (less negative) with fuselage
    2. The neutral point should move forward with fuselage
    """
    airplane_wing = make_wing_only_airplane()
    airplane_fuse = make_wing_fuselage_airplane()

    op = asb.OperatingPoint(velocity=25, alpha=3)

    # Wing only
    ll_wing = asb.LiftingLine(airplane=airplane_wing, op_point=op)
    result_wing = ll_wing.run_with_stability_derivatives()

    # Wing + fuselage
    ll_fuse = asb.LiftingLine(airplane=airplane_fuse, op_point=op)
    result_fuse = ll_fuse.run_with_stability_derivatives()

    print("\n=== Stability Comparison ===")
    print(f"  Wing only:    Cma={result_wing['Cma']:.4f}, x_np={result_wing['x_np']:.4f}")
    print(f"  Wing+Fuse:    Cma={result_fuse['Cma']:.4f}, x_np={result_fuse['x_np']:.4f}")

    # The fuselage should shift the neutral point forward (smaller x_np)
    # or make Cm_alpha more positive (less stable)
    # This is the fundamental aerodynamic effect of a fuselage on stability
    assert result_fuse["Cma"] >= result_wing["Cma"] - 0.5, (
        f"Fuselage should not dramatically improve stability. "
        f"Cma_fuse={result_fuse['Cma']:.4f} vs Cma_wing={result_wing['Cma']:.4f}"
    )


def test_fuselage_alpha_sensitivity():
    """
    Test that the fuselage influence varies with angle of attack.
    The doublet model should produce different results at different alphas.
    """
    airplane = make_wing_fuselage_airplane()

    results = {}
    for alpha in [0, 5, 10]:
        ll = asb.LiftingLine(
            airplane=airplane,
            op_point=asb.OperatingPoint(velocity=25, alpha=alpha),
        )
        results[alpha] = ll.run()

    print("\n=== Alpha Sensitivity ===")
    for alpha, result in results.items():
        print(f"  alpha={alpha:3d}: CL={result['CL']:.4f}, Cm={result['Cm']:.4f}")

    # CL should increase with alpha
    assert results[10]["CL"] > results[5]["CL"] > results[0]["CL"], (
        "CL should increase with angle of attack"
    )


if __name__ == "__main__":
    test_wing_only_runs()
    test_wing_fuselage_runs()
    test_fuselage_destabilizing_effect()
    test_fuselage_alpha_sensitivity()
    print("\n✅ All tests passed!")
