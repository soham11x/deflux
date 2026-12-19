import torch

from deflux.schedules import RecoverySchedule, recovery_prob, schedule_grid, tau_path


def test_recovery_prob_endpoints_and_monotonicity():
    vocab = 6
    t = torch.linspace(0.0, 1.0 - 1e-6, 200)
    p = recovery_prob(t, vocab)
    assert abs(float(p[0]) - 1.0 / vocab) < 1e-4
    assert float(p[-1]) > 0.999
    assert torch.all(p[1:] >= p[:-1] - 1e-6)


def test_recovery_schedule_inverse():
    schedule = RecoverySchedule(6)
    t = torch.tensor([0.1, 0.3, 0.5, 0.7])
    p = recovery_prob(t, 6)
    recovered = schedule.t_from_p(p)
    assert torch.allclose(recovered, t, atol=2e-2)


def test_tau_paths_endpoints_and_order():
    for order in ["sync", "left_to_right", "right_to_left", "block"]:
        at_zero = tau_path(order, 0.0, 8, block_size=2)
        at_one = tau_path(order, 1.0, 8, block_size=2)
        assert torch.allclose(at_zero, torch.zeros(8))
        assert torch.allclose(at_one, torch.ones(8))
        mid = tau_path(order, 0.5, 8, block_size=2)
        assert mid.shape == (8,)
        assert torch.all(mid >= 0) and torch.all(mid <= 1)


def test_left_to_right_order():
    path = tau_path("left_to_right", 0.5, 8)
    assert torch.all(path[:4] == 1.0)
    assert torch.all(path[4:] == 0.0)


def test_schedule_grid_is_increasing():
    grid = schedule_grid("cliff", 4, 6, 1.0, torch.device("cpu"))
    assert grid.shape == (5,)
    assert float(grid[0]) == 0.0
    assert float(grid[-1]) < 1.0
    assert torch.all(grid[1:] > grid[:-1])
