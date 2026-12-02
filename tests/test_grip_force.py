"""Tests for the grip force model (tampanda.controllers.grip_force)."""

import pytest

from tampanda.controllers.grip_force import G, allowed_accel, plan_grip, required_force


def test_required_force_static_is_coulomb():
    """No acceleration, no lever arm: two friction contacts carry the weight."""
    assert required_force(0.5, 0.5, 0.0, 0.0) == pytest.approx(0.5 * G / (2 * 0.5))


def test_allowed_accel_inverts_required_force():
    m, mu, h, S = 0.6, 0.4, 0.07, 2.0
    a = allowed_accel(20.0, m, mu, h, S)
    assert S * required_force(m, mu, h, a) == pytest.approx(20.0, rel=1e-3)


def test_plan_grip_reduces_accel_when_force_is_short():
    """Heavy, slippery, long lever arm: 40 N cannot afford 0.5 m/s^2 (needs 43 N)."""
    p = plan_grip(1.0, 0.25, 0.1, f_max=40.0, safety=2.0, a_design=0.5)
    assert p.accel < 0.5 and p.force <= 40.0 and p.feasible


def test_plan_grip_floor_and_infeasible():
    assert plan_grip(0.01, 0.5, 0.0, f_max=40.0).force == pytest.approx(3.0)    # F_MIN floor
    assert not plan_grip(5.0, 0.2, 0.1, f_max=10.0).feasible
