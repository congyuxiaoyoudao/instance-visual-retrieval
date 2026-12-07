"""Browser-based review of existing failure cases; no model inference required."""
import argparse
import csv
import hashlib
import os
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path

from .analysis import CATEGORIES, failure_summary

KEYS = ("dataset", "protocol", "query_index", "method", "image_index")
REASONS = {
    "viewpoint": "Viewpoint / scale — perspective or size changes hide correspondence.",
    "lighting": "Lighting — illumination, exposure, or day/night differences.",
    "occlusion": "Occlusion — the target is partly hidden.",
    "similar_building": "Similar building — a different building has similar architecture.",
    "instance_detail": "Instance detail — small identity-specific details are missed.",
    "semantic_motif": "Semantic motif — shared objects, patterns, or decoration confuse identity.",
    "annotation": "Annotation — a possible ground-truth issue; describe the evidence.",
    "other": "Other / uncertain — explain the observation or uncertainty.",
}


def case_id(row):
    return hashlib.sha256("\0".join(row[k] for k in KEYS).encode()).hexdigest()[:20]


def reviewed(row):
    return row["category"] in CATEGORIES and bool(row["explanation"].strip())


class AnnotationStore:
    """Merge one reviewed row at a time, rejecting stale edits from other tabs."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.path = self.root / "results/coursework/failure_annotations.csv"
        self.lock = threading.RLock()
        self.read()

    @contextmanager
    def locked(self):
        with self.lock:
            with self.path.with_suffix(".lock").open("a") as handle:
                if os.name == "posix":
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    if os.name == "posix":
                        fcntl.flock(handle, fcntl.LOCK_UN)

    def read(self):
        with self.path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames or []
            rows = list(reader)
        if not set((*KEYS, "query_name", "image_name", "category", "explanation")).issubset(fields):
            raise ValueError("Failure CSV is missing required columns.")
        if len({case_id(r) for r in rows}) != len(rows):
            raise ValueError("Failure CSV contains duplicate case identities.")
        return fields, rows

    def save(self, identity, expected, category, explanation):
        explanation = (explanation or "").strip()
        if category not in CATEGORIES or not explanation:
            raise ValueError("Choose a reason and write a short explanation before saving.")
        with self.locked():
            fields, rows = self.read()
            row = next((r for r in rows if case_id(r) == identity), None)
            if row is None:
                raise ValueError("This case no longer exists. Reload the page.")
            if [row["category"], row["explanation"]] != list(expected):
                raise ValueError("This case was edited in another tab. Reload before saving.")
            row.update(category=category, explanation=explanation)
            fd, temporary = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
            try:
                with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, self.path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
            failure_summary(self.root)


def build_app(root):
    import gradio as gr
    import numpy as np
    from PIL import ImageOps
    from .data import RevisitedDataset
    from .evaluation import protocol_ground_truth

    store = AnnotationStore(root)
    _, initial = store.read()
    datasets = {name: RevisitedDataset(store.root / "data", name)
                for name in sorted({r["dataset"] for r in initial})}
    rankings = {}
    for row in initial:
        key = (row["dataset"], row["method"])
        if key not in rankings:
            with np.load(store.root / "results/coursework" / f"{key[0]}__{key[1]}.npz") as z:
                rankings[key] = (z["ranks"], z["scores"] if "scores" in z else None)

    def select(rows, dataset, method, status):
        return [r for r in rows if (dataset == "All" or r["dataset"] == dataset)
                and (method == "All" or r["method"] == method)
                and (status == "All" or reviewed(r) == (status == "Reviewed"))]

    def render(identity=None, dataset="All", method="All", status="All"):
        _, rows = store.read()
        filtered = select(rows, dataset, method, status)
        choices = [(f"{'Done' if reviewed(r) else 'To do'} · {r['dataset']} · Q{r['query_index']} · "
                    f"{r['method']} · {r['image_name']}", case_id(r)) for r in filtered]
        row = next((r for r in filtered if case_id(r) == identity), filtered[0] if filtered else None)
        counts = [[m, c, sum(r["method"] == m and r["category"] == c and reviewed(r) for r in rows)]
                  for m in sorted({r["method"] for r in rows}) for c in CATEGORIES]
        progress = (f"**{sum(reviewed(r) for r in rows)} / {len(rows)} reviewed** · "
                    f"{len(filtered)} cases in this filter. One annotation = one query–result–model pair.")
        if row is None:
            return (None, ["", ""], gr.update(choices=choices, value=None), progress,
                    "No cases match this filter.", None, None, None, [], None, "", counts, str(store.path))
        ds = datasets[row["dataset"]]
        q, index = int(row["query_index"]), int(row["image_index"])
        if ds.qimlist[q] != row["query_name"] or ds.imlist[index] != row["image_name"]:
            raise gr.Error("Image names no longer match dataset indices. Regenerate failure cases.")
        truth = protocol_ground_truth(ds.gnd, row["protocol"])[q]
        positive, ignored = set(truth["ok"]), set(truth["junk"])
        if index in positive or index in ignored:
            raise gr.Error("This row is not a negative under its recorded protocol.")
        ranks, scores = rankings[(row["dataset"], row["method"])]
        positions = np.flatnonzero(ranks[:, q] == index)
        rank = int(positions[0]) + 1 if len(positions) else "?"
        gallery = []
        for n, i in enumerate(ranks[:10, q], 1):
            i = int(i)
            label, color = ("Positive", "#1a9850") if i in positive else (("Ignored", "#888888") if i in ignored else ("Negative", "#d73027"))
            im = ds.image(i)
            im.thumbnail((600, 450))
            image = ImageOps.expand(im, border=6, fill=color)
            score = f" · {scores[i, q]:.3f}" if scores is not None else ""
            gallery.append((image, f"#{n} {label}{' · SELECTED' if i == index else ''}{score} · {ds.imlist[i]}"))
        reference = ds.image(int(truth["ok"][0])) if len(truth["ok"]) else None
        metadata = (f"**{row['dataset']} · {row['protocol'].upper()} · {row['method']} · rank #{rank}**  \n"
                    f"Query: `{row['query_name']}` → negative: `{row['image_name']}`")
        return (case_id(row), [row["category"], row["explanation"]],
                gr.update(choices=choices, value=case_id(row)), progress, metadata,
                ds.image(q, query=True), ds.image(index), reference, gallery,
                row["category"] or None, row["explanation"], counts, str(store.path))

    def require_saved(identity, expected, category, explanation):
        if identity and [(category or ""), (explanation or "").strip()] != [expected[0], expected[1].strip()]:
            raise gr.Error("Unsaved changes: use Save or Save & next before navigating.")

    def navigate(target, delta, identity, expected, category, explanation, dataset, method, status):
        require_saved(identity, expected, category, explanation)
        _, rows = store.read()
        ids = [case_id(r) for r in select(rows, dataset, method, status)]
        if delta and identity in ids:
            target = ids[(ids.index(identity) + delta) % len(ids)]
        return render(target, dataset, method, status)

    def save(next_case, identity, expected, category, explanation, dataset, method, status):
        if not identity:
            raise gr.Error("Select a case first.")
        _, rows = store.read()
        ids = [case_id(r) for r in select(rows, dataset, method, status)]
        target = ids[(ids.index(identity) + 1) % len(ids)] if next_case and identity in ids else identity
        try:
            store.save(identity, expected, category, explanation)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        gr.Info("Annotation saved; E3 category counts updated.")
        return render(target, dataset, method, status)

    with gr.Blocks(title="Retrieval failure review", theme=gr.themes.Soft()) as app:
        gr.Markdown("# Retrieval failure review\nCompare the target with each wrong retrieval. Choose one primary reason and record visible evidence; use **Other / uncertain** when unsure.")
        progress = gr.Markdown()
        with gr.Row():
            dataset = gr.Dropdown(["All", *datasets], value="All", label="Dataset")
            method = gr.Dropdown(["All", *sorted({r["method"] for r in initial})], value="All", label="Model")
            status = gr.Dropdown(["All", "Unreviewed", "Reviewed"], value="All", label="Review status")
        picker = gr.Dropdown(label="Failure case", choices=[], interactive=True)
        metadata = gr.Markdown()
        with gr.Row():
            query_image = gr.Image(label="Query — official crop", height=280, interactive=False)
            result_image = gr.Image(label="Selected negative", height=280, interactive=False)
            positive_image = gr.Image(label="Reference positive — first annotated positive", height=280, interactive=False)
        with gr.Row():
            category = gr.Dropdown([(REASONS[c], c) for c in CATEGORIES], label="Primary reason", interactive=True)
            explanation = gr.Textbox(label="Evidence / explanation", placeholder="Describe the visible mismatch; distinguish observations from hypotheses.", lines=3)
        with gr.Row():
            previous = gr.Button("Previous")
            save_button = gr.Button("Save")
            save_next = gr.Button("Save & next", variant="primary")
            next_button = gr.Button("Next")
        gr.Markdown("Changes are saved only with **Save** or **Save & next**. Save before changing filters or cases. Green = positive · red = negative · gray = ignored.")
        gallery = gr.Gallery(label="Top-10 context — selected model", columns=5, rows=2, height=430, object_fit="contain", interactive=False)
        with gr.Accordion("Category counts and export", open=False):
            counts = gr.Dataframe(headers=["Model", "Reason", "Reviewed pairs"], datatype=["str", "str", "number"], interactive=False)
            download = gr.File(label="Download annotations CSV", interactive=False)
            gr.Markdown("Counts describe the selected failure queries, not an unbiased dataset-wide sample. Categories record human hypotheses, not proven causes. Ignored results are excluded from the failure list.")
        identity = gr.State(None)
        expected = gr.State(["", ""])
        outputs = [identity, expected, picker, progress, metadata, query_image, result_image,
                   positive_image, gallery, category, explanation, counts, download]
        inputs = [identity, expected, category, explanation, dataset, method, status]
        event_options = dict(outputs=outputs, concurrency_id="annotation", concurrency_limit=1)
        app.load(render, outputs=outputs)
        for control in (dataset, method, status):
            control.input(lambda *args: navigate(None, 0, *args), inputs=inputs, **event_options)
        picker.input(lambda target, *args: navigate(target, 0, *args), inputs=[picker, *inputs], **event_options)
        previous.click(lambda *args: navigate(None, -1, *args), inputs=inputs, **event_options)
        next_button.click(lambda *args: navigate(None, 1, *args), inputs=inputs, **event_options)
        save_button.click(lambda *args: save(False, *args), inputs=inputs, **event_options)
        save_next.click(lambda *args: save(True, *args), inputs=inputs, **event_options)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=17862)
    args = parser.parse_args()
    build_app(args.root).queue().launch(server_name=args.host, server_port=args.port,
                                        inbrowser=False, share=False)


if __name__ == "__main__":
    main()
