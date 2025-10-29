import os
from pathlib import Path

MARKER_START = "# === MODULE:"
MARKER_DIVIDER = "# --- START ---"
MARKER_END = "# --- END ---"

def collapse_module(base_path, includes, output_path, parts=None):
    """
    Combine multiple Python files and submodules into a single file.

    Args:
        base_path (str | Path): The base module directory.
        includes (list[str]): List of relative paths (from base_path) to include.
        output_path (str | Path): Path to save the combined file.
        parts (dict[str, list[str]] | None): Optional map of file->list of function/class names to include.
    """
    base_path = Path(base_path)
    output_path = Path(output_path)
    output_lines = []

    for rel in includes:
        file_path = base_path / rel
        if not file_path.exists():
            print(f"⚠️ Skipping missing file: {file_path}")
            continue
        if file_path.is_dir():
            py_files = list(file_path.rglob("*.py"))
        else:
            py_files = [file_path]

        for py_file in py_files:
            rel_name = py_file.relative_to(base_path)
            output_lines.append(f"{MARKER_START} {rel_name} ===")
            output_lines.append(MARKER_DIVIDER)
            
            with open(py_file, "r", encoding="utf-8") as f:
                code = f.read()

            if parts and str(rel_name) in parts:
                # optional: extract only certain definitions
                import ast
                tree = ast.parse(code)
                lines = code.splitlines()
                selected = []
                for node in tree.body:
                    if hasattr(node, "name") and node.name in parts[str(rel_name)]:
                        start, end = node.lineno - 1, node.end_lineno
                        selected.extend(lines[start:end])
                code = "\n".join(selected)
            
            output_lines.append(code.rstrip())
            output_lines.append(MARKER_END)
            output_lines.append("")  # spacing
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(output_lines))

    print(f"✅ Collapsed into: {output_path}")


def expand_module(collapsed_path, output_dir, overwrite=False):
    """
    Expand a collapsed Python file back into modules and submodules.

    Args:
        collapsed_path (str | Path): The collapsed file.
        output_dir (str | Path): Where to reconstruct the files.
        overwrite (bool): Whether to overwrite existing files (default False).
    """
    collapsed_path = Path(collapsed_path)
    output_dir = Path(output_dir)
    current_file = None
    buffer = []

    with open(collapsed_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(MARKER_START):
                if current_file and buffer:
                    _write_expanded(current_file, buffer, output_dir, overwrite)
                    buffer = []
                current_file = line.split(MARKER_START, 1)[1].split("===")[0].strip()
            elif line == MARKER_END:
                if current_file and buffer:
                    _write_expanded(current_file, buffer, output_dir, overwrite)
                    current_file, buffer = None, []
            elif line == MARKER_DIVIDER:
                continue
            else:
                buffer.append(line)
    
    # Handle any trailing file
    if current_file and buffer:
        _write_expanded(current_file, buffer, output_dir, overwrite)

    print(f"✅ Expanded all modules into: {output_dir}")


def _write_expanded(rel_name, lines, base_out, overwrite):
    """Helper: write one reconstructed module safely."""
    file_path = base_out / rel_name
    file_path.parent.mkdir(parents=True, exist_ok=True)

    if not overwrite:
        # Avoid overwriting existing files
        orig = file_path
        counter = 1
        while file_path.exists():
            file_path = orig.with_stem(f"{orig.stem}_{counter}")
            counter += 1

    with open(file_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")

    print(f"📝 Wrote {file_path}")
