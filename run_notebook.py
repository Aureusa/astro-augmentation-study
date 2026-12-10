"""Execute a notebook top to bottom on a fresh kernel and save its outputs in place (nbconvert is not installed
in the astro_augment env).

    python run_notebook.py notebooks/augmentation_results.ipynb

Stops at the first failing cell and exits; the notebook is still written with the outputs so far.
"""
import json
import sys
from pathlib import Path
from queue import Empty

from jupyter_client.manager import start_new_kernel

path = Path(sys.argv[1])
nb = json.loads(path.read_text())
km, kc = start_new_kernel(kernel_name="python3", cwd=str(path.parent), startup_timeout=600)
kc.execute_interactive("%matplotlib inline", timeout=300)
n_err = count = 0
try:
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        count += 1
        outputs = []
        msg_id = kc.execute("".join(cell["source"]))
        while True:
            try:
                msg = kc.get_iopub_msg(timeout=1800)
            except Empty:
                print(f"cell {i}: timeout", flush=True)
                break
            if msg["parent_header"].get("msg_id") != msg_id:
                continue
            t, c = msg["msg_type"], msg["content"]
            if t == "status" and c["execution_state"] == "idle":
                break
            if t == "stream":
                if outputs and outputs[-1]["output_type"] == "stream" and outputs[-1]["name"] == c["name"]:
                    outputs[-1]["text"] += c["text"]
                else:
                    outputs.append({"output_type": "stream", "name": c["name"], "text": c["text"]})
            elif t in ("display_data", "execute_result"):
                o = {"output_type": t, "data": c["data"], "metadata": c.get("metadata", {})}
                if t == "execute_result":
                    o["execution_count"] = count
                outputs.append(o)
            elif t == "error":
                n_err += 1
                outputs.append({"output_type": "error", "ename": c["ename"], "evalue": c["evalue"],
                                "traceback": c["traceback"]})
                print(f"cell {i} ERROR {c['ename']}: {c['evalue']}", flush=True)
        for o in outputs:
            if o["output_type"] == "stream":
                print("".join(o["text"])[-3000:], flush=True)
                o["text"] = o["text"].splitlines(keepends=True)
        cell["outputs"] = outputs
        cell["execution_count"] = count
        if n_err:
            break
finally:
    kc.stop_channels()
    km.shutdown_kernel(now=True)
path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print(f"done: {count} code cells, {n_err} errors", flush=True)
sys.exit(1 if n_err else 0)
