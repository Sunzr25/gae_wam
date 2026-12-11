import math
import os
from pathlib import Path
import shlex
import subprocess

import pytest

from scripts.analysis.prepare_robotwin_full50_pair_20260907 import (
    configs, check_pair, check_16gpu_transfer,
)

REPO = Path(__file__).resolve().parents[1]
LAUNCHER = REPO / 'scripts/flux2/run_robotwin_full50_pair_16gpu_20260907.sh'


def test_16gpu_preserves_recipe_and_initialization():
    pair = configs(16)
    check_pair(pair, 16)
    certificate = check_16gpu_transfer(pair)
    assert certificate['common_parameter_tensors'] == 517
    for c in pair.values():
        assert c['batch_size'] == 8 and c['gradient_accumulation_steps'] == 3
        assert 16 * c['batch_size'] * c['gradient_accumulation_steps'] == 384
        assert math.ceil(math.ceil(545062 / (16 * 8)) / 3) * 5 == c['max_steps'] == 7100

    with pytest.raises(AssertionError):
        check_pair(pair, 8)


def run_plan(nodes, rank, address='192.0.2.10', arm='imagewam'):
    env = dict(os.environ, NNODES=str(nodes), NODE_RANK=str(rank), MASTER_ADDR=address,
               MASTER_PORT='29581', CUDA_VISIBLE_DEVICES='')
    return subprocess.run(['bash', str(LAUNCHER), arm, 'plan'], env=env,
        text=True, capture_output=True, timeout=10)


@pytest.mark.parametrize('nodes,rank', [(2, 0), (2, 1), (1, 0)])
@pytest.mark.parametrize('arm', ['imagewam', 'geoeffect'])
def test_launch_is_one_16gpu_world(nodes, rank, arm):
    r = run_plan(nodes, rank, arm=arm)
    assert r.returncode == 0, r.stderr
    args = shlex.split(r.stdout)
    def value(key): return args[args.index(key) + 1]
    assert value('--num_processes') == '16'
    assert value('--num_machines') == str(nodes)
    assert value('--machine_rank') == str(rank)
    assert value('--deepspeed_multinode_launcher') == 'standard'
    assert value('--main_process_ip') == '192.0.2.10'


@pytest.mark.parametrize('nodes,rank', [(2, 0), (2, 1), (1, 0)])
def test_installed_accelerate_constructs_expected_local_world(nodes, rank, monkeypatch):

    from accelerate.commands.launch import launch_command_parser
    import accelerate.utils.launch as launch
    args = shlex.split(run_plan(nodes, rank).stdout)
    args = launch_command_parser().parse_args(args[3:] + ['scripts/train.py'])
    args.same_network = True
    args.mixed_precision = 'bf16'
    args.deepspeed_fields_from_accelerate_config = []
    monkeypatch.setattr(launch, 'is_port_in_use', lambda port: False)
    cmd, env = launch.prepare_deepspeed_cmd_env(args)
    assert cmd is None
    assert args.nproc_per_node == str(16 // nodes)
    if nodes == 2:
        assert args.nnodes == '2' and args.node_rank == rank
        assert args.master_addr == '192.0.2.10'
    assert env['ACCELERATE_USE_DEEPSPEED'] == 'true'


@pytest.mark.parametrize('nodes,rank,address', [(2, 2, '192.0.2.10'), (1, 1, '192.0.2.10'),
    (4, 0, '192.0.2.10'), (2, 0, '127.0.0.1'), (2, 0, 'localhost'), (2, 0, '')])
def test_reject_invalid_topology(nodes, rank, address):
    assert run_plan(nodes, rank, address).returncode != 0
