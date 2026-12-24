"""Start or resume the configured Birget article run from the agent's VPS tmux session."""
import argparse
import json
from pathlib import Path
import re
import os
import sys
import shlex
import subprocess

ROOT = os.environ.get('RATMODEL_REMOTE_ARTICLES', str(Path(__file__).resolve().parents[1]))
ENGINE = ROOT+'/engines'
PYTHON = os.environ.get('RATMODEL_REMOTE_PYTHON', sys.executable)
RUN = 'qwen4-articles-947620'


def run(*args, **kwargs):
    return subprocess.run(list(args), check=True, text=True, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stop-at',type=int,help='Absolute saved count for the separately named live smoke')
    parser.add_argument('--workers-only', action='store_true', help='Start missing services while a client is draining')
    args = parser.parse_args()
    run('ssh','-O','check','birget')
    listing = run('arun','ls',capture_output=True).stdout
    states = dict(re.findall(r'^birget\s+(\S+)\s+(running|exited)\b', listing, flags=re.M))

    def start(name, directory, command):
        if states.get(name) == 'running':
            print(name,'already running',flush=True)
            return
        if states.get(name) == 'exited':
            run('arun','kill',name)
        run('arun','start',name,'-d',directory,'--',shlex.join(command))

    config = json.loads((Path(__file__).resolve().parents[1]/'configs/config.json').read_bytes())
    if config['run'].get('exhaust_article_rotation') and not args.workers_only and args.stop_at is None:
        start('qwen4-articles-exhaust', ROOT, [PYTHON, 'scripts/qwen_cap_run.py', 'run'])
        return
    opts = config['local_articles']
    streams, prefill = opts['max_num_seqs'], opts['max_num_batched_tokens']
    widths = [str(n) for n in (224,288,320,352,400,432,448,464,480,496,544,560,576,608) if n<=streams]
    for gpu in (1,2,3,4):
        # The tested launcher verifies the physical UUID and that the GPU is empty before allocation.
        start(f'qwen4-articles-g{gpu}', ENGINE,
              [PYTHON,'serve-20k/serve_fp8.py','--gpu',str(gpu),'--port',str(19240+gpu),
               '--context-length','65536','--streams',str(streams),'--moe-backend','humming','--host-ple',
               '--recurrent-state','bfloat16','--memory-fraction','0.97','--prefill-tokens',str(prefill),
               '--stream-interval','8','--capture-widths',*widths])
    start('qwen4-api',ENGINE,[PYTHON,'serve-20k/router.py'])
    if args.workers_only:
        return
    command = [PYTHON, 'scripts/generate_articles.py', '--replica-gpus', '1', '2', '3', '4']
    name = RUN
    if args.stop_at is not None:
        name = f'qwen4-smoke-{args.stop_at}'
        command += ['--stop-at',str(args.stop_at)]
    start(name,ROOT,command)


if __name__=='__main__':
    main()
