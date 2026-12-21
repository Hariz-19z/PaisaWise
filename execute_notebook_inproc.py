"""
Executes a Jupyter notebook (.ipynb) cleanly in-process (no ZMQ TCP socket required),
capturing stdout, IPython display() outputs (HTML + plain text), and matplotlib PNG plots
into standard nbformat v4 cell outputs.
"""

import base64
import contextlib
import io
import os
import sys
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import pandas as pd


def execute_notebook(nb_path: Path) -> None:
    nb = nbformat.read(nb_path, as_version=4)

    namespace = {}
    exec_count = 0

    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue

        exec_count += 1
        cell.execution_count = exec_count
        cell.outputs = []

        stdout_buf = io.StringIO()
        collected_outputs = []

        def _display(*objs):
            for obj in objs:
                data = {}
                if isinstance(obj, (pd.DataFrame, pd.Series)):
                    if isinstance(obj, pd.Series):
                        df_obj = obj.to_frame()
                    else:
                        df_obj = obj
                    data["text/plain"] = df_obj.to_string()
                    data["text/html"] = df_obj.to_html(border=0, classes="dataframe")
                else:
                    data["text/plain"] = repr(obj)
                collected_outputs.append(
                    nbformat.v4.new_output("display_data", data=data)
                )

        def _patched_show(*args, **kwargs):
            for fig_num in plt.get_fignums():
                fig = plt.figure(fig_num)
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
                buf.seek(0)
                b64 = base64.b64encode(buf.read()).decode("ascii")
                collected_outputs.append(
                    nbformat.v4.new_output(
                        "display_data",
                        data={
                            "image/png": b64,
                            "text/plain": "<Figure>",
                        },
                    )
                )
            plt.close("all")

        # Provide patched display & plt.show
        import IPython.display as ipd
        ipd.display = _display
        plt.show = _patched_show
        namespace["display"] = _display

        try:
            with contextlib.redirect_stdout(stdout_buf):
                exec(compile(cell.source, f"<cell-{exec_count}>", "exec"), namespace)
        except Exception as exc:
            out_text = stdout_buf.getvalue()
            if out_text:
                cell.outputs.append(
                    nbformat.v4.new_output("stream", name="stdout", text=out_text)
                )
            tb = traceback.format_exc()
            cell.outputs.append(
                nbformat.v4.new_output(
                    "error",
                    ename=type(exc).__name__,
                    evalue=str(exc),
                    traceback=tb.splitlines(),
                )
            )
            nbformat.write(nb, nb_path)
            print(f"ERROR in cell {idx} (exec {exec_count}):\n{tb}", file=sys.stderr)
            sys.exit(1)

        # Flush stdout first, then display outputs/figures
        out_text = stdout_buf.getvalue()
        if out_text:
            cell.outputs.append(
                nbformat.v4.new_output("stream", name="stdout", text=out_text)
            )
        cell.outputs.extend(collected_outputs)
        print(f"[Cell {exec_count:02d}] OK ({len(cell.outputs)} output(s))")

    nbformat.write(nb, nb_path)
    print(f"\nALL {exec_count} CODE CELLS EXECUTED AND SAVED TO {nb_path}!")


if __name__ == "__main__":
    os.chdir("/Users/faizaankhan/.gemini/antigravity/scratch/paisawise")
    execute_notebook(Path("PaisaWise_End_to_End_ML_Notebook.ipynb"))
