import ast
import os

PAPER_V1 = "paper-v1"
LEGACY = "anon-2611"


def code_version(official_dir):
    with open(os.path.join(official_dir, "utils.py"), encoding="utf-8") as f:
        src = f.read()
    return PAPER_V1 if '"prompt_version": "paper-v1"' in src else LEGACY


def official_image_prompt(official_dir):
    with open(os.path.join(official_dir, "main.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == "image_prompt" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError(f"args.image_prompt not found in {official_dir}/main.py")


def check_table_versions(versions, expected, where):
    found = sorted({str(v) for v in versions})
    want = expected if expected == PAPER_V1 else "None"
    if found != [want]:
        raise RuntimeError(f"{where}: item table prompt_version {found}, code {expected} expects [{want}] "
                           "-> table was made by the other code version; regenerate it under a new tag")
    return want
