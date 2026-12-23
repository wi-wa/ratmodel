import json, sys

for file in sys.argv[1:]:
    d = json.load(open(file))
    for name, res in d["results"].items():
        e = {k: max(x[0] for x in v) for k, v in res["grad"].items()}
        print(
            "%12s" % name,
            "loss %.3g, mtp %.3g, cnt %d, gate %.3g, grad rel:"
            % (res["loss_delta"], res["mtp_delta"], res["count_l1"], res["kda_track_max"]),
            ", ".join("%s %.3g" % (k, e[k]) for k in sorted(e, key=e.get, reverse=True)[:6]),
        )
