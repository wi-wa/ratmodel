"""Private values (account name, cluster paths) are kept out of tracked files. get(NAME) reads the environment variable
NAME, else the key NAME in local_config.json at the root of this folder (git-ignored), and stops with a clear message
when neither has it. Keys: BIRGET_ROOT (birget's ratmodel folder), CLUSTER_USER (the cluster account name)."""
import json, os

FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "local_config.json")


def get(name):
    v = os.environ.get(name)
    if not v and os.path.exists(FILE):
        v = json.load(open(FILE)).get(name)
    if not v:
        raise SystemExit(f"{name} is not set: export {name}=... or add \"{name}\" to {FILE}")
    return v
