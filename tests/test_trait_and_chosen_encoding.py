#!/usr/bin/env python3
"""Test suite validating unified 26-trait encoding, chosen trait identity, and checkpoint adaptation."""

import pytest
import torch
import numpy as np
import config
from TFTSet4Gym.tft_set4_gym.champion import champion
from TFTSet4Gym.tft_set4_gym.stats import COST
from TFTSet4Gym.tft_set4_gym.observation_builder import (
    ObservationBuilder, SET4_TRAIT_LIST, SET4_TRAIT_INDEX
)
from Models.MuZero_torch_model import MuZeroNetwork, RepNetwork, EntityTransformerRepNetwork
from Models.MuZero_torch_agent import MuZeroAgent


def test_all_58_champions_trait_encoding():
    """Verify that all 58 Set 4 champions have their real traits encoded without falling back to Cultist/Shade."""
    builder = ObservationBuilder()
    non_champion_names = (
        ' ', 'galio', 'construct', 'aphelios_turret', 'sandguard',
        'meleeminion', 'rangedminion', 'krug', 'wolf', 'lesserwolf',
        'crimsonraptor', 'raptor', 'nexusminion', 'riftherald'
    )

    for name in COST.keys():
        if name in non_champion_names:
            continue
        c = champion(name, team='blue')
        slot = builder._build_per_champion_slot(c)
        t0_idx = int(slot[104])
        t1_idx = int(slot[112])

        encoded_t0 = SET4_TRAIT_LIST[t0_idx] if t0_idx < len(SET4_TRAIT_LIST) else 'unknown'
        encoded_t1 = SET4_TRAIT_LIST[t1_idx] if len(c.origin) > 1 and t1_idx < len(SET4_TRAIT_LIST) else None

        real_t0 = c.origin[0] if len(c.origin) > 0 else None
        real_t1 = c.origin[1] if len(c.origin) > 1 else None

        assert encoded_t0 == real_t0, f"{name}: expected trait0 {real_t0}, got {encoded_t0}"
        if real_t1:
            assert encoded_t1 == real_t1, f"{name}: expected trait1 {real_t1}, got {encoded_t1}"


def test_chosen_trait_differentiation_in_observation():
    """Verify that slot[121] encodes the exact chosen trait index and differentiates chosen variants."""
    builder = ObservationBuilder()
    c_vanguard = champion('garen', chosen='vanguard', team='blue')
    c_warlord = champion('garen', chosen='warlord', team='blue')
    c_normal = champion('garen', team='blue')

    slot_van = builder._build_per_champion_slot(c_vanguard)
    slot_war = builder._build_per_champion_slot(c_warlord)
    slot_norm = builder._build_per_champion_slot(c_normal)

    # Normal should have 0.0
    assert slot_norm[121] == 0.0

    # Chosen vanguard should have SET4_TRAIT_INDEX['vanguard'] + 1
    expected_van = float(SET4_TRAIT_INDEX['vanguard'] + 1)
    expected_war = float(SET4_TRAIT_INDEX['warlord'] + 1)

    assert slot_van[121] == expected_van
    assert slot_war[121] == expected_war
    assert slot_van[121] != slot_war[121]


def test_shop_chosen_encoding_and_reversibility():
    """Verify that shop_chosen encodes both slot index and chosen trait code reversibly."""
    builder = ObservationBuilder()

    class DummyPlayer:
        def __init__(self):
            self.shop = ['garen', 'garen_vanguard_c', 'diana', 'vayne', 'lissandra']

    shop_matrix, chosen_idx = builder._build_shop(DummyPlayer())

    # Slot 2 (1-based index = 2) should be chosen for vanguard (trait index 24, code = 25)
    assert chosen_idx > 0.0
    rec_slot = int(chosen_idx)
    rec_trait_num = round((chosen_idx - rec_slot) * 100)

    assert rec_slot == 2
    assert rec_trait_num == SET4_TRAIT_INDEX['vanguard'] + 1


def test_checkpoint_embedding_table_adaptation():
    """Verify that MuZeroAgent adapts legacy 20-trait/10-origin checkpoints into 27-trait tables."""
    agent = MuZeroAgent(training=False)

    # Mock legacy checkpoint with 20 traits and 10 origins
    legacy_state_dict = agent.model.state_dict()
    legacy_state_dict['representation_network.trait_embedding.weight'] = torch.randn(20, 8)
    legacy_state_dict['representation_network.origin_embedding.weight'] = torch.randn(10, 8)

    # Should not raise RuntimeError: size mismatch
    agent.load_weights_from_state_dict(legacy_state_dict, strict=False)

    assert agent.model.representation_network.trait_embedding.weight.shape == (27, 8)
    assert agent.model.representation_network.origin_embedding.weight.shape == (27, 8)
