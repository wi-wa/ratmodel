"""Exercise launch argument handling offline, intercepting every subprocess and code sync."""
import runpy
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / 'scripts'))
import places


class Submitted(Exception):
    pass


def intercept(command, **kwargs):
    assert command[0] == 'ssh'
    if 'sbatch ' in command[-1]:
        raise Submitted(command[-1])
    assert 'test -f' in command[-1]
    return SimpleNamespace(returncode=0, stdout='', stderr='')


def test(folder, shard, fast=False):
    args = ['launch.py', 'gpus=4']
    if shard is not None:
        args += ['on=olivia', f'shard={shard}', 'n_layer=20', 'kv_ratio=5', 'mtp=1', 'kda_segments=-1']
        corpus = 'mix_v3_t8192' if shard == 2 else 'cool_v1_t32768'
        args.append(f'data={corpus}')
        if shard == 2:
            args += ['ctx=8192', 'batch_seqs=128' if fast else 'batch_seqs=64', 'micro_seqs=4']
            if fast:
                args += ['fast20=1', 'lr=0.002639', 'weight_decay=0.3', 'bias_rate=0.003', 'steps=29400']
        else:
            args += ['ctx=32768', 'batch_seqs=16', 'micro_seqs=2', 'recompute_qkv=1',
                     'recompute_moe=14', 'doc_mask=1', 'rope_base=1000000']
    with patch.object(places, 'sync'), patch('subprocess.run', intercept), patch.object(sys, 'argv', args):
        try:
            runpy.run_path(str(folder / 'scripts/launch.py'))
        except Submitted as exc:
            line = str(exc)
            assert '--gpus 4' in line
            if fast:
                for key in ('fast20=1', 'batch_seqs=128', 'micro_seqs=4', 'ctx=8192', 'mtp=1', 'total_steps=29400'):
                    assert key in line and line.index(key) < line.index('--gpus 4')
            else:
                assert 'fast20=' not in line
            if shard is None:
                assert '--shard' not in line and 'PYTORCH_ALLOC_CONF' not in line
            else:
                assert f'--shard {shard}' in line
                assert '--data ' in line and f'/data/{corpus}' in line
                if shard == 3:
                    assert 'recompute_moe=14' in line and 'recompute_qkv=1' in line
                assert line.index('kda_segments=-1') < line.index('--shard')
                assert 'env PYTORCH_ALLOC_CONF=expandable_segments:True python3 scripts/train.py' in line
            return
    raise AssertionError('missing command')


with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    for sub in ('configs','results','scripts'):
        (folder/sub).mkdir()
    for file in ('configs/main.json','scripts/launch.py'):
        shutil.copyfile(root/file, folder/file)
    for shard in (None, 2, 3):
        test(folder, shard)
    test(folder, 2, fast=True)
print('Launcher argument checks passed offline')
