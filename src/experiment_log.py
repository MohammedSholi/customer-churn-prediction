"""Update one notebook's log section without changing subsequent task history."""

import re
from pathlib import Path


def update_experiment_log(path, task, section):
    """Replace only the named second-level section, retaining adjacent markers."""
    if not re.fullmatch(r"T\d{2}", task):
        raise ValueError("Expected a task identifier such as T01.")
    heading = re.compile(rf"^## {task}\b", re.MULTILINE)
    generated_heading = heading.search(section)
    if generated_heading is None:
        raise ValueError("Generated section does not contain the requested task heading.")
    path = Path(path)
    if path.exists():
        with path.open(encoding="utf-8", newline="") as stream:
            existing = stream.read()
    else:
        existing = "# Experiment log\n\n"
    newline = "\r\n" if "\r\n" in existing else "\n"
    replacement = section[generated_heading.start():].replace("\r\n", "\n").strip() + "\n\n"
    replacement = replacement.replace("\n", newline)
    current = heading.search(existing)
    if current:
        # A later task's opening HTML marker belongs to that later task.
        boundary = re.search(r"^## |^<!-- T\d{2}-SECTION-START -->",
                             existing[current.end():], re.MULTILINE)
        end = current.end() + boundary.start() if boundary else len(existing)
        updated = existing[:current.start()] + replacement + existing[end:]
    else:
        separator = "" if existing.endswith(newline * 2) else newline * 2
        updated = existing + separator + replacement
    with path.open("w", encoding="utf-8", newline="") as stream:
        stream.write(updated)
