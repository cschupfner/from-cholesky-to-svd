import nbformat, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ipywidgets
calls = []
def fake_interact(f, **kw):
    # call with default, min and max of every slider / every dropdown option
    defaults = {k: (v.value if hasattr(v, "value") else v) for k, v in kw.items()}
    variants = [defaults]
    for k, v in kw.items():
        if hasattr(v, "options"):
            for o in v.options: variants.append({**defaults, k: o})
        elif hasattr(v, "min"):
            variants.append({**defaults, k: v.min}); variants.append({**defaults, k: v.max})
    for args in variants:
        try:
            f(**args); plt.close("all"); calls.append((f.__name__, "ok"))
        except Exception as e:
            calls.append((f.__name__, f"ERROR {args}: {type(e).__name__}: {e}"))
    return None
nb = nbformat.read("from_cholesky_to_svd_companion.ipynb", 4)
ns = {}
import io, contextlib
for c in nb.cells:
    if c.cell_type != "code": continue
    src = c.source
    if "from ipywidgets import" in src:
        exec(src, ns); ns["interact"] = fake_interact; plt.show = lambda *a, **k: None; continue
    with contextlib.redirect_stdout(io.StringIO()):
        exec(src, ns)
errs = [c for c in calls if c[1] != "ok"]
print(len(calls), "widget calls,", len(errs), "errors")
for e in errs: print(e)
import collections; print(collections.Counter(n for n,_ in calls))
