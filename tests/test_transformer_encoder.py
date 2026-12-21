#!/usr/bin/env python3
"""Unit tests for SOTA Entity Transformer & Cross-Attention Opponent Encoder."""

import pytest
import torch
import config
from Models.MuZero_torch_model import EntityTransformerRepNetwork, MuZeroNetwork


def test_entity_transformer_forward_shapes():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = EntityTransformerRepNetwork(d_model=128, nhead=4, hidden=config.HIDDEN_STATE_SIZE).to(device)

    batch_size = 4
    dummy_obs = torch.randn(batch_size, config.OBSERVATION_SIZE, device=device)

    out = net(dummy_obs)
    assert out.shape == (batch_size, config.HIDDEN_STATE_SIZE)
    assert not torch.isnan(out).any()


def test_transformer_gradient_flow():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = EntityTransformerRepNetwork(d_model=128, nhead=4, hidden=config.HIDDEN_STATE_SIZE).to(device)

    dummy_obs = torch.randn(2, config.OBSERVATION_SIZE, device=device)
    out = net(dummy_obs)
    loss = out.sum()
    loss.backward()

    # Verify gradients exist on key transformer and cross-attention parameters
    assert net.slot_proj.weight.grad is not None
    assert net.own_pos_emb.grad is not None
    assert net.cross_attention.in_proj_weight.grad is not None
    assert net.fused_proj.weight.grad is not None


def test_muzero_network_integration_with_transformer():
    old_toggle = getattr(config, "USE_TRANSFORMER_ENCODER", False)
    try:
        config.USE_TRANSFORMER_ENCODER = True
        net = MuZeroNetwork()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net.to(device)

        assert isinstance(net.representation_network, EntityTransformerRepNetwork)

        batch_size = 2
        obs = torch.randn(batch_size, config.OBSERVATION_SIZE, device=device)
        initial_out = net.initial_inference(obs)

        assert initial_out["hidden_state"].shape == (batch_size, config.HIDDEN_STATE_SIZE)
        assert initial_out["policy_logits"].shape == (batch_size, sum(config.ACTION_DIM))
        assert initial_out["value"].shape == (batch_size, 1)

        act = torch.zeros(batch_size, 1, sum(config.ACTION_DIM), device=device)
        act[:, :, 0] = 1.0
        rec_out = net.recurrent_inference(initial_out["hidden_state"], act)

        assert rec_out["hidden_state"].shape == (batch_size, config.HIDDEN_STATE_SIZE)
        assert rec_out["policy_logits"].shape == (batch_size, sum(config.ACTION_DIM))
        assert rec_out["value"].shape == (batch_size, 1)
    finally:
        config.USE_TRANSFORMER_ENCODER = old_toggle
