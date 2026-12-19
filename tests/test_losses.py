import torch
import torch.nn.functional as F

from deflux.losses import masked_mean


def test_ce_and_mse_logit_gradients_have_expected_ratio():
    vocab = 6
    logits = torch.zeros(1, 1, vocab, requires_grad=True)
    target = torch.tensor([[0]])

    ce = F.cross_entropy(logits.reshape(-1, vocab), target.reshape(-1))
    grad_ce = torch.autograd.grad(ce, logits, retain_graph=True)[0]

    probs = torch.softmax(logits, dim=-1)
    one_hot = F.one_hot(target, vocab).float()
    mse = ((probs - one_hot) ** 2).sum()
    grad_mse = torch.autograd.grad(mse, logits)[0]

    # At uniform initialization, grad_MSE = (2 / V) grad_CE exactly.
    assert torch.allclose(grad_mse, (2.0 / vocab) * grad_ce, atol=1e-7)


def test_x1_and_velocity_heads_train():
    from deflux.config import Config, ModelConfig
    from deflux.model import ContinuousLM
    from deflux.train import compute_train_loss

    for head, loss_name in [("x1", "x1"), ("velocity", "velocity")]:
        cfg = Config()
        cfg.model = ModelConfig(
            d_model=16,
            n_layers=1,
            n_heads=2,
            d_ff=32,
            max_len=8,
            head=head,
        )
        cfg.train.loss = loss_name
        cfg.train.prompt_prob = 0.0
        model = ContinuousLM(6, cfg.representation, cfg.model)
        tokens = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]])
        loss, output, x_t, *_ = compute_train_loss(model, tokens, cfg.train)
        assert torch.isfinite(loss)
        assert output.x_hat.shape == x_t.shape
        loss.backward()


def test_masked_mean_ignores_masked_entries():
    loss = torch.tensor([[1.0, 100.0], [3.0, 100.0]])
    mask = torch.tensor([[True, False], [True, False]])
    assert torch.allclose(masked_mean(loss, mask), torch.tensor(2.0))
