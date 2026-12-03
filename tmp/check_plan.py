"""End-to-end check of the resolver, without running the export itself.

Exercises: Hub config read, bounds probe inside a throwaway export environment,
spec derivation, and the command that would be executed.
"""

from pathlib import Path

from k_openvino.export_env import build_plan

CASES = [
    # (hf_id, task, weight_format)
    ("Qwen/Qwen3-VL-2B-Instruct", "image-text-to-text", "int4"),
    ("Qwen/Qwen2.5-VL-3B-Instruct-AWQ", "image-text-to-text", "int4"),
    ("Qwen/Qwen3-1.7B", "text-generation-with-past", "int8"),
]

for hf_id, task, wf in CASES:
    print("=" * 72)
    plan = build_plan(
        hf_id=hf_id,
        local_name=hf_id.split("/")[-1].lower(),
        dest=Path("/tmp/ovq/ir-does-not-matter"),
        task=task,
        weight_format=wf,
    )
    for line in plan.summary():
        print("  " + line)
    print("  uv command    :", " ".join(plan.uv_command[:8]), "...")
    print("  tool command  :", " ".join(plan.tool_command[:6]), "...")
