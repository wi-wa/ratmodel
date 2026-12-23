"""modal_fetch.py <run id>[:<call id>] ...: the step log and the status of runs on Modal, as a tar stream on standard output.

Runs on birget (where the Modal login is); scripts/track.py on the VPS calls it through ssh. Per run it reads
<run id>/<run id>.jsonl and <run id>/status.json from the volume moe-pretrain-runs; a file that is not there yet is
left out. With a call id it adds <run id>.call.json: {"going": true} while Modal still has the call (running, or
waiting for a container: before its first start, and again after Modal took its container away), false once it has
returned or failed. If Modal cannot be asked, that file is left out.

modal_fetch.py --file <path in the volume>: that file's bytes on standard output (a checkpoint, to continue a run
elsewhere: ssh birget "... modal_fetch.py --file <run id>/ckpt/step_<n>.pt" | ssh olivia "cat > ...").
"""
import io, json, sys, tarfile, time
import modal

vol = modal.Volume.from_name("moe-pretrain-runs")
if sys.argv[1:2] == ["--file"]:
    for chunk in vol.read_file(sys.argv[2]):
        sys.stdout.buffer.write(chunk)
    sys.exit(0)
out = tarfile.open(fileobj=sys.stdout.buffer, mode="w|")


def add(name, blob):
    info = tarfile.TarInfo(name)
    info.size, info.mtime = len(blob), int(time.time())
    out.addfile(info, io.BytesIO(blob))


for arg in sys.argv[1:]:
    run, _, call = arg.partition(":")
    if call:
        try:
            modal.FunctionCall.from_id(call).get(timeout=0)
            going = False
        except TimeoutError:
            going = True
        except (modal.exception.ConnectionError, OSError):
            going = None
        except Exception:                                    # noqa: BLE001 (the call ended with an error)
            going = False
        if going is not None:
            add(f"{run}.call.json", json.dumps(dict(going=going)).encode())
    for remote, name in ((f"{run}/{run}.jsonl", f"{run}.jsonl"), (f"{run}/status.json", f"{run}.status.json")):
        try:
            blob = b"".join(vol.read_file(remote))
        except Exception:                                    # noqa: BLE001 (not written yet)
            continue
        add(name, blob)
out.close()
