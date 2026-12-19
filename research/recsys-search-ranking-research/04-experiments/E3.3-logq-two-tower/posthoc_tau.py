"""POST HOC (after seeing results): grouped arms picked tau=0.5, the edge of the grid. Check tau=1.0 and 2.0
on the TEST split for the two H2 arms, only to see whether the H2 verdict is an artefact of the grid edge."""
import numpy as np
from run import train_eval
from synth_data import make_data
for corr in ["global", "cond"]:
    for tau in [1.0, 2.0]:
        r = []
        for s in range(5):
            d = make_data(s); n = len(d["ev_u"])
            r.append(train_eval(d, np.arange(int(.8*n)), np.arange(int(.8*n), n), corr, "grouped", tau, s))
        print(corr, tau, " ".join("%s=%.4f" % (m, np.mean([x[m] for x in r])) for m in ["recall", "incity_recall", "tail_recall", "coverage"]), flush=True)
