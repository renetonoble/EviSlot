"""Build the standalone Colab comparison from the repo root after fitting."""

import base64
import hashlib
import io
import textwrap
import zipfile
from pathlib import Path

import nbformat as nb


def build():
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        for pattern in (
            "relation/*.py",
            "relation/manifest.json",
            "slots/*.py",
            "results/real/[AB].pt",
            "results/real/train.json",
        ):
            files = sorted(Path(".").glob(pattern))
            assert files
            for p in files:
                if not p.name.startswith("test_"):
                    z.write(p)
    payload = mem.getvalue()
    code = nb.v4.new_code_cell
    cells = [
        nb.v4.new_markdown_cell("""# EviSlot • Frozen 40-image pilot
Use a **free T4** only. Run all. Downloads 16 public test photos and the pinned LLaVA 1.5 7B checkpoint. No Drive mount. We reuse two small readers trained on 24 disjoint photos. This is evaluation only. Save the output zip before disconnecting and deleting this runtime.

Each image contributes horse and bicycle presence plus one riding question. Full, text only, untrained slots, two selection-only and two trained slot variants answer the same prompts. This compares the logits of Yes and No. The verdict policy replaces the initial response or abstains. The filter only withholds a yes. A and B are training seeds sharing the same encoder. There is no independent truth oracle at inference. The noun oracle is a diagnostic that always says yes on the relation subset. See docs/RESEARCH_LOG.md in the companion kit for licenses, training and caveats."""),
        code("""import torch, sys, shutil, subprocess
assert torch.cuda.is_available(), 'Select a free T4 under Runtime > Change runtime type'
print(torch.cuda.get_device_name(), torch.__version__)
assert shutil.disk_usage('.').free > 17 * 2**30, 'Insufficient disk space'
subprocess.run([sys.executable,'-m','pip','install','-q','transformers==4.57.6','accelerate>=1,<2','Pillow>=11','bitsandbytes>=0.46,<0.50'],check=True)"""),
        code(
            """#@title Restore source and CPU-trained checkpoints into a fresh directory
import base64, hashlib, zipfile, tempfile, io, json
from pathlib import Path
root=Path(tempfile.mkdtemp(dir=Path.cwd()))
payload=base64.b64decode('''
"""
            + "\n".join(textwrap.wrap(base64.b64encode(payload).decode(), 4096))
            + """
''')
assert hashlib.sha256(payload).hexdigest()=="""
            + repr(hashlib.sha256(payload).hexdigest())
            + """
with zipfile.ZipFile(io.BytesIO(payload)) as z:
    z.extractall(root)
print(root)""",
            metadata={"cellView": "form"},
        ),
        code("""import os
cmd=[sys.executable,'-u','-m','relation.generate','--model','llava']
p=subprocess.Popen(cmd,cwd=root,env=dict(os.environ,HF_HUB_DISABLE_PROGRESS_BARS='1'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
log=[]
for line in p.stdout:
    log.append(line)
    if 'photos verified' in line or line.startswith('Completed '): print(line.strip(),flush=True)
if p.wait():
    print(''.join(log)[-3000:])
    raise RuntimeError('Comparison interrupted. See log above.')"""),
        code("""from IPython.display import HTML,display
folder=root/'results/gpu'
rows=json.loads((folder/'gpu_rows.json').read_text())
s=json.loads((folder/'gpu_summary.json').read_text())
assert len(rows)==48 and all(len(r['answers'])==7 for r in rows)
print('EVISLOT COMPLETE',s['model'],s['device'],s['torch'],s['transformers'],s['vision_calls'])
print('vision / 3 reads + 5 checks ms',s['median_vision_input_ms'],s['median_three_reads_five_checks_ms'])
print('peak bytes',max(a['peak_bytes'] or 0 for r in rows for a in r['answers'].values()))
print('Ordered by manifest, then horse, bicycle, riding. Y=yes N=no -=abstain')
for k,v in s['median_decoder_ms'].items():
    print(k,''.join('Y' if r['answers'][k]['yes'] else 'N' for r in rows),round(v,4),sorted({r['answers'][k]['visual'] for r in rows}))
for k in rows[0]['pairs']:
    print(k,''.join(dict(accept='Y',reject='N',abstain='-')[r['pairs'][k]['decision']] for r in rows))
for kind in ('riding','object'):
    print(kind,'correct false_yes abstain wrong_no pairs fixed regressed lost_to_abstain')
    for k,v in s[kind].items():
        print(k,*[v.get(m,'_') for m in 'correct false_yes abstain wrong_no complete_pairs fixed regressed lost_to_abstain'.split()])
# Keep the Colab output small. Dense evidence is still in gpu_rows.json in the runtime.
for r in rows:
    for check in r['pairs'].values(): check.pop('evidence')
m=io.BytesIO()
with zipfile.ZipFile(m,'w',zipfile.ZIP_DEFLATED) as z:
    z.write(folder/'gpu_summary.json','gpu_summary.json')
    z.writestr('gpu_compact.json',json.dumps(rows))
raw=m.getvalue()
print('Compact archive',len(raw),hashlib.sha256(raw).hexdigest())
display(HTML('<a download="EviSlot-T4-heldout.zip" href="data:application/zip;base64,'+base64.b64encode(raw).decode()+'">Download T4 comparison and compact traces</a>'))"""),
    ]
    n = nb.v4.new_notebook(
        cells=cells,
        metadata={
            "accelerator": "GPU",
            "colab": {"gpuType": "T4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
        },
    )
    nb.validate(n)
    nb.write(n, "EviSlot-Relations-T4.ipynb")


if __name__ == "__main__":
    build()
