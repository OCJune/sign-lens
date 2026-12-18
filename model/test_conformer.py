"""conformer 테스트. 난수 입력만 쓴다."""
import pytest
import torch

from model.conformer import EMB_DIM, STATES, ConformerLite


def make(d=32, blocks=2):
    torch.manual_seed(0)
    return ConformerLite(input_dim=20, num_classes=5, d=d, blocks=blocks, heads=4, kernel=5, drop_path=0.0).eval()


def test_output_shapes_with_different_lengths_in_one_batch():
    m = make()
    x = torch.randn(3, 12, 20)
    mask = torch.zeros(3, 12, dtype=torch.bool)
    mask[0, :12] = True
    mask[1, :7] = True
    mask[2, :3] = True
    logits, emb, state = m(x, mask)
    assert logits.shape == (3, 5)
    assert emb.shape == (3, EMB_DIM)
    assert state.shape == (3, 12, len(STATES))
    assert torch.allclose(emb.norm(dim=-1), torch.ones(3), atol=1e-5)


def test_padding_does_not_change_real_frame_outputs():
    m = make()
    torch.manual_seed(1)
    x = torch.randn(1, 9, 20)
    mask = torch.ones(1, 9, dtype=torch.bool)
    logits_a, emb_a, state_a = m(x, mask)

    pad = torch.randn(1, 5, 20) * 100  # 패딩 자리에 큰 값을 넣어도 결과가 같아야 한다
    x2 = torch.cat([x, pad], dim=1)
    mask2 = torch.cat([mask, torch.zeros(1, 5, dtype=torch.bool)], dim=1)
    logits_b, emb_b, state_b = m(x2, mask2)

    assert torch.allclose(logits_a, logits_b, atol=1e-4)
    assert torch.allclose(emb_a, emb_b, atol=1e-4)
    assert torch.allclose(state_a, state_b[:, :9], atol=1e-4)


def test_state_head_is_per_frame():
    m = make()
    x = torch.randn(2, 6, 20)
    mask = torch.ones(2, 6, dtype=torch.bool)
    _, _, state = m(x, mask)
    assert state.shape == (2, 6, 3)


def test_training_mode_runs_with_drop_path():
    torch.manual_seed(2)
    m = ConformerLite(input_dim=20, num_classes=5, d=32, blocks=3, heads=4, kernel=5, drop_path=0.2)
    m.train()
    x = torch.randn(4, 10, 20)
    mask = torch.ones(4, 10, dtype=torch.bool)
    logits, emb, state = m(x, mask)
    (logits.sum() + state.sum()).backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)


@pytest.mark.parametrize("d,blocks", [(32, 1), (48, 3)])
def test_size_options(d, blocks):
    m = make(d=d, blocks=blocks)
    logits, _, _ = m(torch.randn(1, 4, 20), torch.ones(1, 4, dtype=torch.bool))
    assert logits.shape == (1, 5)
